import os, time, json, shutil
# https://blogs.nvidia.com/blog/gaugan-photorealistic-landscapes-nvidia-research/
# GauGAN runs on Keras 3 with the JAX backend. Its data pipeline (CityscapesDataGenerator) yields NumPy batches.
# The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
# Share of GPU memory JAX reserves up front (utils.GPU.InitializeGPU's default is 0.75). An exported value wins.
# On a 4 GiB GPU, 0.85 reserves 3.4 GiB and leaves room for the driver and the CUDA/cuDNN workspaces outside JAX's pool.
# JAX reads this when it first uses the GPU, so it must be set before any model is built.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
import numpy, keras, jax
if keras.config.backend() != "jax":
    raise RuntimeError(f"GauGAN needs the JAX Keras backend, but keras was already imported with '{keras.config.backend()}'. "
                       "Import GAN.GauGAN before anything else that imports keras, or export KERAS_BACKEND=jax.")
from datetime import datetime
from tensorboard.summary import Writer
from tqdm import tqdm
from keras import ops
from keras.models import Sequential, Model
from keras.layers import Conv2D, ReLU, Flatten, Dense, Reshape, BatchNormalization, GroupNormalization, AveragePooling2D, Layer, SpectralNormalization, UpSampling2D, LeakyReLU, ZeroPadding2D
from keras.optimizers import Adam
from pathlib import Path
from PIL import Image as PILImage
from .CityscapesDataGenerator import GauGANCityscapeDataGenerator, ColouriseLabels
from utils.Image import show_tensor_images
from utils.GPU import InitializeGPU, UseCPU
from utils.VGG19 import VGG19Features, vgg_loss, TORCHVISION_VGG19
from utils.FID import FrechetInceptionDistance, InceptionFeatures
from utils.TrainingMetricsPlot import PlotGANPanels # importing it also sets the shared ggplot style
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

DEFAULT_CHECKPOINT = os.path.join("checkpoints", "GauGAN_checkpoint.npz")
BEST_CHECKPOINT = os.path.join("checkpoints", "GauGAN_checkpoint_best.npz")   # lowest FID on the validation scenes so far
# The generator loss is the sum of these weighted terms (see Loss.__call__)
G_LOSS_TERMS = ("adversarial", "feature_matching", "vgg", "kl")
VAL_DIRS = ["data/CityScapes/leftImg8bit/val", "data/CityScapes/gtFine/val"]

def PlotCheckpointHistory(checkpoint_path: str = DEFAULT_CHECKPOINT, to_file: str = None):
    '''
    Plots the per-epoch generator and discriminator losses stored in a training checkpoint.
    Reads only the checkpoint's small metadata entry, so it needs neither the model nor the GPU.
    '''
    with numpy.load(checkpoint_path) as data:
        meta = json.loads(str(data["meta"]))
    print(f"{checkpoint_path}: {meta['epochs_done']} epochs done, step {meta['cur_step']}")
    PlotGANPanels("GauGAN", meta["g_losses"], meta["d_losses"], meta.get("g_terms"), to_file=to_file, vgg_history=meta.get("vgg_history"))
    return meta

class SpectralNorm(SpectralNormalization):
    '''
    Keras SpectralNormalization that also normalizes the kernel at inference.
    Keras normalizes only when training=True, and then writes the normalized kernel back into the kernel variable, so at
    inference the stored kernel is already normalized. GauGAN's JAX training step keeps the optimizer's raw weights instead,
    as PyTorch's spectral_norm (and the official SPADE code) does, and normalizes them on the fly in every training forward pass.
    So at inference the stored kernel is the raw one, and must be normalized here too. As in PyTorch's eval mode this uses
    the stored power-iteration vector and changes no variable.
    '''
    def call(self, inputs, training=False):
        if training:
            return super().call(inputs, training=True)
        _, kernel = self.normalized_weights()
        # Run the wrapped layer with the normalized kernel in place of the stored one; its other variables keep their values
        mapping = [(v, kernel if v is self.kernel else v.value) for v in self.layer.variables]
        with keras.StatelessScope(state_mapping=mapping):
            output = self.layer(inputs)
        return ops.cast(output, inputs.dtype)

# All tensors are channels-last (NHWC):
#   images (B, H, W, 3) in [-1, 1], one-hot semantic label maps (B, H, W, n_classes)
class SPADE(Layer):
    '''
    SPADE Class - The SPADE layers are GauGAN's main new idea. In Pix2PixHD, the normalization layers wipe out part of the label map's information on its way through the network. GauGAN gives it back at every block.

    With vanilla batch norm, these denormalization parameters are spatially invariant - that is, the same values are applied to every position in the input activation.
    As you may imagine, this could be limiting for the model. Oftentimes it's conducive for the model to learn denormalization parameters for each position.
    The authors address this with **SPatially Adaptive DEnormalization (SPADE)**. They compute denormalization parameters gamma and beta by convolving the input segmentation masks and apply these elementwise.
    
    Note: the authors use spectral norm in all convolutional layers in the generator and discriminator of GauGAN, but the official code omits spectral norm for SPADE layers.

    Each SPADE layer's hidden convolution currently has as many channels as its input, up to 1024, so the model has 95M parameters. 
    The official SPADE code uses 128, which would cut the weight memory a lot and change the architecture.    
    
    SPADE was invented because, when the label map only goes in at the start, the normalization layers after it tend to wash some of it out. Feeding it in again at every block avoids that.

    Values:
        channels: the number of channels in the input, a scalar
        hidden_channels: the number of channels in the hidden convolution, a scalar (128 in the official code)
    '''
    def __init__(self, channels, hidden_channels=128, **kwargs):
        super().__init__(**kwargs)
        # Parameter-free batch norm (PyTorch BatchNorm2d(affine=False)): gamma and beta come from the segmentation map
        self.batchnorm = BatchNormalization(center=False, scale=False)
        self.spade = Sequential([
            # These are the layers that turn the label map into gamma and beta.
            Conv2D(hidden_channels, kernel_size=3, padding="same"),
            ReLU(),
            Conv2D(2 * channels, kernel_size=3, padding="same"),
        ])
    def call(self, x, seg, training=None):
        # Apply normalization
        x = self.batchnorm(x, training=training)

        # Compute denormalization: resize the label map to this layer's (height, width)
        seg = ops.image.resize(seg, size=ops.shape(x)[1:3], interpolation="nearest")
        gamma, beta = ops.split(self.spade(seg), 2, axis=-1)

        # Apply denormalization
        x = x * (1 + gamma) + beta
        return x

class ResidualBlock(Layer):
    '''
    ResidualBlock Class
    Residual Blocks with SPADE normalization. This implementation will be a bit different to accomodate for the extra semantic label map input. 
    For a refresher on residual blocks, please take a look [here](https://paperswithcode.com/method/residual-block).
    Values:
        in_channels: the number of input channels, a scalar
        out_channels: the number of output channels, a scalar

    What spectral normalization does: it rescales a layer's weights after every update so the layer can't amplify its input by more than a fixed amount. 
    GANs often become unstable when the discriminator or generator grows too sharp, and this keeps training smoother.

    The disagreement:
    - The paper says spectral norm is applied to every convolutional layer in both the generator and the discriminator. 
      The paper is "Semantic Image Synthesis with Spatially-Adaptive Normalization" (Park et al., 2019), where GauGAN was introduced.
    - NVIDIA's official code (the NVlabs/SPADE repository) applies it to the residual blocks' main convolutions, but not to the small convolutions inside each SPADE layer.
    '''
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__(**kwargs)
        hid_channels = min(in_channels, out_channels)
        self.proj = in_channels != out_channels
        if self.proj:
            self.norm0 = SPADE(in_channels)
            self.conv0 = SpectralNorm(
                Conv2D(out_channels, kernel_size=1, use_bias=False)
            )
        self.activation = LeakyReLU(0.2)
        self.norm1 = SPADE(in_channels)
        self.norm2 = SPADE(hid_channels)
        self.conv1 = SpectralNorm(
            Conv2D(hid_channels, kernel_size=3, padding="same")
        )
        self.conv2 = SpectralNorm(
            Conv2D(out_channels, kernel_size=3, padding="same")
        )
    def call(self, x, seg, training=None):
        dx = self.norm1(x, seg, training=training)
        dx = self.activation(dx)
        dx = self.conv1(dx, training=training)
        dx = self.norm2(dx, seg, training=training)
        dx = self.activation(dx)
        dx = self.conv2(dx, training=training)
        # Learn skip connection if in_channels != out_channels
        if self.proj:
            x = self.norm0(x, seg, training=training)
            x = self.conv0(x, training=training)
        return x + dx
# How GauGAN uses the photos in training:
# 1. The encoder turns the photo into mu and logvar, from which z is drawn.
# 2. The photo is the target: vgg and feature matching compare the generated image with it.
# 3. The discriminator sees it as the "real" example.
# The generator never sees the photo directly, only z and the label map with the boundary map. That's why, after training, it can make an image from noise and a label map, without any photo.
# The photos are 2048 × 1024, and your data generator shrinks both them and the label maps to 256 × 128 as it loads them.
class Encoder(Layer):
    '''
    Encoder Class
    GauGAN's encoder serves a different purpose than Pix2PixHD's. Instead of learning feature maps to be fed as input to the generator, GauGAN's encoder encodes the original image into a mean and standard deviation from which to sample noise, which is given to the generator. 
    This same technique of encoding to a mean and standard devation is used in variational autoencoders (VAEs)
    The encoder looks at a photo and sums up its overall look in 256 numbers: mostly the lighting, colours and weather. The generator uses them to give its image a similar look. The label map says what goes where, and the encoder says how it should look.

    In training, for every photo:
    1. The encoder reads the photo and outputs mu and logvar, 256 numbers each.
    2. z is drawn at random around mu; logvar sets how far from mu it may land.
    3. The generator makes an image from z and the label map with the boundary map.
    4. The losses compare that image with the same photo.

    Why it's needed: a label map says "car here", but not whether the car is red or white, or whether it's sunny. Without the encoder, the generator would be blamed for not guessing that, and would learn to paint an average of everything. 
    With it, that information arrives through z.

    The encoder has no loss of its own for this. It's trained together with the generator, and two forces shape it:
    - vgg, feature matching and adversarial push it to put useful information about the photo into z.
    - kl pushes mu and logvar towards plain random noise (average 0, spread 1). That's what lets you replace the encoder with random numbers after training.
    
    In validation, nothing is learned here. The encoder is used in some places and not in others:
	                            Where z comes from	    Encoder used?
    Validation image, column 3	mu of the scene's photo	Yes
    Validation vgg in the plot	mu of the scene's photo	Yes
    Validation image, columns 4 and 5	Random numbers	No
    CompareGANs	                Random numbers	        No

    In training, the encoder doesn't output z directly. For each of the 256 numbers in z, it outputs two values, and z is drawn from them:
        z = mu + standard deviation × random number        (the random number has average 0, standard deviation 1)
    - mu is the average: the centre around which z lands.
    - The standard deviation says how far from mu it typically lands. About 68% of the draws are within one standard deviation of mu.

    logvar is that standard deviation in another form, the logarithm of its square:
        standard deviation = exp(logvar / 2)

    So logvar = 0 means a standard deviation of exp(0) = 1. Some examples with mu = 2:
    logvar	Standard deviation	z lands mostly between	What it says about the encoder
    -4.6	0.1	                1.9 and 2.1	            Very sure: "this photo needs a value of about 2"
    0	    1	                1 and 3	                Much less sure

    Why 1 is the target: the random numbers for columns 4 and 5 are drawn with average 0 and standard deviation 1. 
    If the encoder outputs mu = 0 and logvar = 0, its z is drawn in exactly the same way:
        z = 0 + 1 × random number = random number

    Then z says nothing about the photo, and kld_loss is 0. To pass on information about the photo, the encoder has to move away from that, with a mu other than 0 or a smaller standard deviation.
    kld_loss is the price it pays for doing so. The result is a compromise: enough information to be useful, but z values that stay close to the random ones.
    
    Values:
        z_dim: number of dimensions of latent noise vector (z), a scalar
        n_downsample: number of downsampling blocks in the encoder, a scalar
    '''
    def __init__(self, z_dim=256, n_downsample=6, **kwargs):
        super().__init__(**kwargs)
        blocks = []
        for i in range(n_downsample):
            out_channels = 2 * z_dim
            blocks += [
                SpectralNorm(
                    Conv2D(out_channels, strides=2, kernel_size=3, padding="same")
                ),
                GroupNormalization(groups=out_channels), # one group per channel == InstanceNorm
                LeakyReLU(0.2)
            ]
        blocks += [
            Flatten(),
            Dense(2 * z_dim) # It returns two sets of 256 numbers per photo: mu, the mean, and logvar, the spread.
        ]
        self.net = Sequential(blocks)

    def call(self, x, training=None):
        mu, logvar = ops.split(self.net(x, training=training), 2, axis=-1)
        return mu, logvar

class Generator(Layer):
    '''
    Generator Class
    GauGAN generator is built from SPADE layers.

    The GauGAN generator is actually very different from previous image-to-image translation generators.
    It starts from a small grid (4 x 8 at the default settings), and doubles its size after every residual block until it has the target image size.
    The grid is made from two things: the label map shrunk to that size, and z, which is added equally to every position of the grid.
    So z sets the look of the whole scene, and only the label map says what goes where. If z had separate weights for each position, the generator
    could memorise details at fixed positions, such as the same road markings in every scene.
    The label map also goes in at every residual block, through the SPADE layers.

    Values:
        spatial_size: tuple containing (height, width) of full-size image, a tuple
        base_channels: the number of channels in last hidden layer, a scalar
        n_upsample: the number of upsampling operations to apply, a scalar
    '''
    max_channels = 1024
    def __init__(self, spatial_size, base_channels=64, n_upsample=6, **kwargs):
        super().__init__(**kwargs)
        h, w = spatial_size[0] // 2 ** n_upsample, spatial_size[1] // 2 ** n_upsample
        if h * 2 ** n_upsample != spatial_size[0] or w * 2 ** n_upsample != spatial_size[1]:
            raise ValueError(f'spatial_size {spatial_size} must be divisible by 2 ** n_upsample = {2 ** n_upsample}')
        self.grid_size = (h, w)
        first_channels = min(self.max_channels, base_channels * 2 ** n_upsample)
        self.proj_seg = Conv2D(first_channels, kernel_size=3, padding="same")
        self.proj_z = Dense(first_channels)
        self.reshape = Reshape((1, 1, first_channels))
        self.upsample = UpSampling2D(size=2)
        self.res_blocks = []
        for i in reversed(range(n_upsample)):
            in_channels = min(self.max_channels, base_channels * 2 ** (i+1))
            out_channels = min(self.max_channels, base_channels * 2 ** i)
            self.res_blocks.append(ResidualBlock(in_channels, out_channels))

        self.proj_o = Conv2D(3, kernel_size=3, padding="same", activation="tanh")

    def call(self, z, seg, training=None):
        h = self.proj_seg(ops.image.resize(seg, size=self.grid_size, interpolation="nearest"))
        h = h + self.reshape(self.proj_z(z))   # the same values at every position
        for res_block in self.res_blocks:
            h = res_block(h, seg, training=training)
            h = self.upsample(h)
        h = self.proj_o(h)
        return h

class PatchGANDiscriminator(Layer):
    """
    PatchGANDiscriminator Class
    Implements the discriminator class for a subdiscriminator, which can be used for all the different scales, just with different argument values.
    The architecture of the discriminator follows the one used in Pix2PixHD, which uses a multi-scale design with the InstanceNorm.
    The only difference here is that they apply spectral normalization to all convolutional layers.
    GauGAN's discriminator also takes as input the image concatenated with the semantic label map and the instance boundary map, as in Pix2PixHD.

    Values:
        base_channels: the number of channels in first convolutional layer, a scalar
        n_layers: the number of convolutional layers, a scalar
    """
    def __init__(self, base_channels=64, n_layers=3, **kwargs):
        super().__init__(**kwargs)

        # Keep the blocks in a list so we can output intermediate values for the feature matching loss.
        self.blocks = []

        # Initial convolutional layer
        self.blocks.append(
            Sequential([
                ZeroPadding2D(padding=2), # Adds 2 units of padding on all sides
                SpectralNorm(
                    Conv2D(base_channels, kernel_size=4, strides=2, padding="valid")
                ),
                LeakyReLU(0.2)
            ])
        )

        # Downsampling convolutional layers
        channels = base_channels
        for _ in range(1, n_layers):
            channels = min(2 * channels, 512)
            self.blocks.append(
                Sequential([
                    ZeroPadding2D(padding=2),
                    SpectralNorm(
                        Conv2D(channels, kernel_size=4, strides=2, padding="valid")
                    ),
                    GroupNormalization(groups=channels),
                    LeakyReLU(0.2)
                ])
            )

        # Output convolutional layers
        channels = min(2 * channels, 512)
        self.blocks.append(
            Sequential([
                ZeroPadding2D(padding=2),
                SpectralNorm(
                    Conv2D(channels, kernel_size=4, strides=1, padding="valid")
                ),
                GroupNormalization(groups=channels),
                LeakyReLU(0.2),
            ])
        )
        self.blocks.append(
            Sequential([
                ZeroPadding2D(padding=2),
                SpectralNorm(
                    Conv2D(1, kernel_size=4, strides=1, padding="valid")
                ),
            ])
        )
    def call(self, x, training=None):
        outputs = [] # for feature matching loss
        for block in self.blocks:
            x = block(x, training=training)
            outputs.append(x)
        return outputs

class Discriminator(Layer):
    """
    Discriminator Class
    The multiscale discriminator in full which puts together the different subdiscriminator scales.
    How it works. Each discriminator is a separate network with its own weights, and each sees something different. 
    The generator has to satisfy all of them.

    Layer	Where it comes from	                    Output of discriminator 1
    1	    n_disc_layers (halves the size)	        65 × 129, 32 channels
    2	    n_disc_layers (halves the size)	        33 × 65, 64 channels
    3	    always added (PatchGANDiscriminator)	34 × 66, 128 channels
    4	    always added (PatchGANDiscriminator)	35 × 67, 1 channel: the scores

    image → [layer 1] → [layer 2] → [layer 3] → [layer 4] = scores

                                What each discriminator sees	What it's good at catching
    GauGAN, first	            the photo at full size	        wrong fine detail
    GauGAN, second and third	the photo shrunk 2× and 4×	    wrong overall layout    

    The generator learns to look realistic from the discriminator's feedback. If the discriminator is guessing, that feedback is close to random, so the generator gets little push to fix unrealistic details.
    The VGG and feature matching losses still guide it, but they aren't enough on their own to make images look sharp and real.

    Values:
        base_channels: number of channels in last hidden layer, a scalar
        n_layers: number of downsampling layers in each discriminator, a scalar
        n_discriminators: number of discriminators at different scales, a scalar
    """
    def __init__(self, base_channels=64, n_layers=3, n_discriminators=3, **kwargs):
        super().__init__(**kwargs)

        # Initialize all discriminators
        self.discriminators = []
        for _ in range(n_discriminators):
            self.discriminators.append(
                PatchGANDiscriminator(base_channels=base_channels, n_layers=n_layers)
            )

        # Downsampling layer to pass inputs between discriminators at different scales
        self.downsample = AveragePooling2D(3, strides=2, padding="same")

    def call(self, x, training=None):
        outputs = []

        for i, discriminator in enumerate(self.discriminators):
            # Downsample input for subsequent discriminators
            if i != 0:
                x = self.downsample(x)

            outputs.append(discriminator(x, training=training))

        # Return list of multiscale discriminator outputs
        return outputs

    @property
    def n_discriminators(self):
        return len(self.discriminators)

class GauGAN(Model):
    """
    GauGAN Class
    Since the encoder outputs mean and log-variance values to sample random noise from, this implementation will use the 'reparameterization trick' to allow gradient flow to the encoder.
    This trick samples from N(0,I) and applies shift and scale (miu, gamma) as opposed to sampling directly from N(miu, gamma^2 * I).

    Values:
        spatial_size: tuple containing (height, width) of full-size image, a tuple
        base_channels: number of channels in last generator & first discriminator layers, a scalar
        z_dim: number of dimensions in noise vector (z), a scalar
        n_upsample: number of downsampling (encoder) and upsampling (generator) operations, a scalar
        n_disc_layer:: number of discriminator layers, a scalar
        n_disc: number of discriminators (at different scales), a scalar

    photo → [ENCODER] → mu, logvar → sample z → [GENERATOR] → image
                                                    ↑
                                                label map
    1. The encoder takes the photo and predicts mu and logvar.
    2. z is computed from mu, logvar and random numbers. No network is involved in this step.
    3. The generator takes z and the label map, and outputs the image.

    Idea from Pix2PixHD                                                Where in GauGAN.py                     The same as Pix2PixHD?
    Several discriminators that look at the image at different sizes   Discriminator, PatchGANDiscriminator   Same idea, but GauGAN adds spectral normalization
    Feature matching loss                                              Loss.fm_loss()                         Yes
    VGG loss                                                           vgg_loss() from utils/VGG19.py         Yes, both files import it
    Weights 1 : 10 : 10 for adversarial, feature matching and VGG      Loss.__init__()                        Yes
    Label map and boundary map as input for the discriminator          PatchGANDiscriminator                  Yes

    What's different in GauGAN:
                       Pix2PixHD                                       GauGAN
    Label map          Goes in once, at the start of the generator     Goes into every residual block, through the SPADE layers
    Generator          Shrinks the label map, then enlarges it again   Starts from random noise and only enlarges
    Encoder            3 numbers per object                            One style for the whole image
    Adversarial loss   LSGAN                                           Hinge loss

                                    Pix2PixHD                       Pix2PixHD++ (from the paper)        GauGAN
    Adversarial loss                LSGAN                           Hinge loss                          Hinge loss
    Normalization, activations      Instance normalization          Batch normalization, synchronized   Generator: batch normalization inside SPADE
                                                                    across all GPUs                     Encoder, discriminators: instance normalization
    Normalization, weights          None                            Spectral normalization              Spectral normalization
    Learning rates                  0.0002 for both networks        TTUR: one rate per network          TTUR: generator, encoder 0.0001, discriminators 0.0004
    Batch size                      1                               Large                               8
    Starting weights                Random, standard deviation 0.02 Glorot                              Glorot (Keras' default)
    SPADE layers                    No                              No                                  Yes

    This GauGAN implementation has all the techniques of Pix2PixHD++ except two that depend on the hardware:
    - Synchronized batch normalization: it combines the statistics of several GPUs. You have only one, so ordinary batch normalization does the same.
    - The large batch size: the authors used 32, but only 8 fit into your 4 GB.
    """
    def __init__(
        self,
        spatial_size,
        base_channels=64,
        z_dim=256,
        n_upsample=6,
        n_disc_layers=3,
        n_disc=3,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.z_dim = z_dim
        self.encoder = Encoder(
            z_dim=z_dim, n_downsample=n_upsample,
        )
        self.generator = Generator(
            spatial_size, base_channels=base_channels, n_upsample=n_upsample,
        )
        self.discriminator = Discriminator(
            base_channels=base_channels, n_layers=n_disc_layers, n_discriminators=n_disc,
        )
        # Random state for sampling z: a model variable, so JAX's stateless training step carries it between steps
        self.seed_generator = keras.random.SeedGenerator(int(rng.integers(2 ** 31)))

    def call(self, x, seg, training=None):
        ''' Performs a full forward pass. '''
        mu, logvar = self.encode(x, training=training)
        z = self.sample_z(mu, logvar)
        x_fake = self.generate(z, seg, training=training)
        pred = self.discriminate(x_fake, seg, training=training)
        return x_fake, pred

    def encode(self, x, training=None):
        return self.encoder(x, training=training)

    def generate(self, z, seg, training=None):
        ''' Generates fake image from noise vector and segmentation. '''
        return self.generator(z, seg, training=training)

    def discriminate(self, x, seg, training=None):
        ''' Predicts whether input image is real. '''
        return self.discriminator(ops.concatenate((x, seg), axis=-1), training=training)

    def sample_z(self, mu, logvar):
        ''' Samples noise vector with reparameterization trick. '''
        eps = keras.random.normal(ops.shape(mu), dtype=mu.dtype, seed=self.seed_generator)
        return ops.exp(logvar / 2) * eps + mu

    def sample_prior(self, batch_size):
        ''' Samples z from N(0, I), for generating without a style image. '''
        return keras.random.normal((batch_size, self.z_dim), seed=self.seed_generator)

    @property
    def n_disc(self):
        return self.discriminator.n_discriminators

    @property
    def g_variables(self):
        ''' Variables updated by the generator loss: generator and encoder. '''
        return self.generator.trainable_variables + self.encoder.trainable_variables

    @property
    def d_variables(self):
        return self.discriminator.trainable_variables

class Loss():
    """
    Loss Class
    Implements composite loss for GauGAN.
    GauGAN reuses the composite loss functions that Pix2PixHD does, except it replaces the LSGAN loss with [Hinge loss](https://paperswithcode.com/method/gan-hinge-loss).
    It also imposes a soft (0.05 weight) Kullbach-Leibler divergence (KLD) loss term on the Gaussian statistics generated by the encoder.
    # A debrief on KLD
    KLD measures how different two probability distributions are. In the case of N(miu, gamma^2 * I) learned by the encoder, KLD loss encourages the learned distribution to be close to a standard Gaussian.
    For more information on implementation, check out Pytorch's [KLDivLoss](https://pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) documentation.

    Values:
        lambda1: weight for feature matching loss, a float
        lambda2: weight for vgg perceptual loss, a float
        lambda3: weight for KLD loss, a float
        norm_weight_to_one: whether to normalize weights to (0, 1], a bool
        vgg_weights: weights for the VGG19 perceptual-loss network: TORCHVISION_VGG19 (default, as in the official code), 'imagenet' or None (random, for testing only); see utils/VGG19.py
    """
    def __init__(self, lambda1=10., lambda2=10., lambda3=0.05, norm_weight_to_one=True, vgg_weights=TORCHVISION_VGG19):
        """
        All four weights are divided by the largest one, so the biggest becomes 1:
        Loss	            Weight as set	Weight used
        adversarial	        1	            0.1
        feature_matching	10	            1
        vgg	                10	            1
        kl	                0.01	        0.001
        VGG19 is a network trained to recognise objects in photos, and GauGAN uses it as a fixed judge of how similar two images look.
        What GauGAN uses:
        Your vgg_loss reads the features at 5 layers. For your 128 × 256 images:

        Layer	        Features (height × width × filters)	One number "sees"	Typically responds to	            Weight
        block1_conv1	128 × 256 × 64	                    3 × 3 pixels	    edges, colours	                    1/32
        block2_conv1	64 × 128 × 128	                    10 × 10	            corners, simple textures	        1/16
        block3_conv1	32 × 64 × 256	                    24 × 24	            textures, patterns	                1/8
        block4_conv1	16 × 32 × 512	                    68 × 68	            parts, such as a wheel or window	1/4
        block5_conv1	8 × 16 × 512	                    156 × 156	        larger parts and whole objects	    1

        The photo and the generated image both go through VGG19. At each layer, the loss takes the average difference between their features, multiplies it by the weight, and adds up the five results. That sum is your vgg.
        """
        self.vgg = VGG19Features(weights=vgg_weights)

        lambda0 = 1.0 # adversarial weight
        # Keep ratio of composite loss, but scale down max to 1.0
        scale = max(lambda0, lambda1, lambda2, lambda3) if norm_weight_to_one else 1.0 # max(1, 10, 10, 0.01) = 10

        self.lambda0 = lambda0 / scale # 1 / 10 = 0.1
        self.lambda1 = lambda1 / scale
        self.lambda2 = lambda2 / scale
        self.lambda3 = lambda3 / scale

    def kld_loss(self, mu, logvar):
        """
        NVIDIA's official SPADE loss file (copyright 2019 NVIDIA)
        The plain result, added up over the 8 photos of a batch.
        Measures how far the encoder's output is from ordinary random numbers. It's 0 when every mu is 0 and every logvar is 0 (a spread of 1), and grows the further they move away.
        """
        return -0.5 * ops.sum(1 + logvar - mu ** 2 - ops.exp(logvar))

    def g_adv_loss(self, discriminator_preds):
        """
        NVIDIA's official SPADE loss file (copyright 2019 NVIDIA)
        Adversarial loss: low when the discriminator scores the fakes as real.
        vgg and feature_matching both compare the fake with one particular photo. The adversarial loss doesn't. It only asks "does this look like a real street photo?", 
        so it pushes for realistic, sharp detail, even where that differs from the original photo.

        score(fake) is in both, with opposite signs. If it goes up, the adversarial loss goes down and the discriminator loss goes up. One network's gain is the other's loss.
        What each one trains:
        Loss	                                        Updates	                Leaves alone
        Adversarial, with vgg, feature_matching and kl	generator and encoder	discriminators
        """
        adv_loss = 0.0
        for preds in discriminator_preds:
            pred = preds[-1]
            adv_loss += -ops.mean(pred) # adversarial = -score(fake)
        return adv_loss

    def d_adv_loss(self, discriminator_preds, is_real):
        """
        Discriminator loss: low when the discriminator scores real photos as real and fakes as fake.
        The discriminator loss is useful for checking that neither network is overpowering the other.
        vgg and feature_matching both compare the fake with one particular photo. The adversarial loss doesn't. It only asks "does this look like a real street photo?", 
        so it pushes for realistic, sharp detail, even where that differs from the original photo.

        score(fake) is in both, with opposite signs. If it goes up, the adversarial loss goes down and the discriminator loss goes up. One network's gain is the other's loss.
        The discriminator loss also includes the real photo. The adversarial loss never looks at the real photo.
        relu stops the discriminator loss at 0. Once a patch of a fake scores below -1, or a patch of a real photo scores above +1, it adds nothing more. The adversarial loss has no such limit.
        What each one trains:
        Loss	        Updates	        Leaves alone
        Discriminator	discriminators	generator and encoder
        """
        # Hinge loss: mean(relu(1 - D(real))) or mean(relu(1 + D(fake)))
        adv_loss = 0.0
        for preds in discriminator_preds:
            pred = preds[-1]
            adv_loss += ops.mean(ops.relu(1.0 - pred if is_real else 1.0 + pred))
        return adv_loss

    def fm_loss(self, real_preds, fake_preds):
        """
        NVIDIA's official SPADE loss file (copyright 2019 NVIDIA)
        Feature matching trains the generator to make fakes that look the same as the real photo to the discriminator's inner layers, not just fakes that get a good final score.
        The discriminator doesn't go from image to score in one step. It has several layers, and each outputs a grid of numbers called features. 
        Early layers respond to simple things like edges, and later ones to larger patterns.

        real photo → [layer 1] → [layer 2] → [layer 3] → [layer 4] → score
                        ↕           ↕           ↕           ↕         compare each pair
        fake       → [layer 1] → [layer 2] → [layer 3] → [layer 4] → score
        
        The loss is the average difference between the two sets of numbers, added up over all the layers.
        The total is divided by 3, which gives the feature_matching number in the loss line of the training history plot. 
        0 would mean the discriminators see no difference at all between the fake and the photo.

        Why it's useful: the adversarial loss only tells the generator "this looks fake". Feature matching gives it more to work with: what is different, such as the edges or textures, at every layer. That makes training steadier.
        How it differs from vgg: it's the same idea, comparing features of the fake and the real photo. The difference is which network supplies the features:

                            Features come from	                                Does that network change?
        vgg	                VGG19, trained on everyday photos	                no
        feature_matching	your discriminators, trained on your street scenes	yes, every step

        So feature matching picks up the differences that matter for your street scenes, but its number can't be compared fairly across epochs. 
        That's why it's rising in your plot while vgg falls.
        Only the generator and encoder are trained by this loss. The discriminators aren't.
        """
        fm_loss = 0.0
        for real_features, fake_features in zip(real_preds, fake_preds):
            for real_feature, fake_feature in zip(real_features, fake_features):
                fm_loss += ops.mean(ops.abs(ops.stop_gradient(real_feature) - fake_feature))
        return fm_loss

    def __call__(self, x_real, label_map, gaugan, training=True, kl_scale=1.0):
        '''
        Function that computes the forward pass and total loss for GauGAN.
        kl_scale: multiplies the KL weight lambda3; training raises it from near 0 to 1 (see GauGANApp._kl_scale)

        The generator's four losses:
        Loss	            What it asks
        adversarial	        Does it look like a real photo?
        feature_matching	Does it match this photo, according to the discriminators?
        vgg	                Does it match this photo, according to VGG19?
        kl	                Are mu and logvar close enough to N(0, 1) for random noise to work as z?

        Why the 3 discriminators share one weight: each looks at the image at a different size, so each catches different mistakes:
        Discriminator	Sees the image at	Good at catching
        1	            full size	        wrong fine detail
        2	            half size	        wrong medium-sized shapes
        3	            quarter size	    wrong overall layout

        All three matter, and their scores are on the same scale, so there's no obvious reason to favour one. The official SPADE code does the same: no discriminator gets a weight of its own. 
        You could give them different weights, for example more to the first to push for finer detail, but that's an experiment, not a standard setting.
        '''
        mu, logvar = gaugan.encode(x_real, training=training)
        z = gaugan.sample_z(mu, logvar) # mu + standard deviation × random number
        x_fake = gaugan.generate(z, label_map, training=training)

        # Get necessary outputs for loss/backprop for both generator and discriminator
        fake_preds_for_g = gaugan.discriminate(x_fake, label_map, training=training)
        fake_preds_for_d = gaugan.discriminate(ops.stop_gradient(x_fake), label_map, training=training)
        real_preds_for_d = gaugan.discriminate(x_real, label_map, training=training)

        # Weighted generator loss terms: they add up to g_loss, and are logged separately to see which part improves
        g_terms = {
            "adversarial": self.lambda0 * self.g_adv_loss(fake_preds_for_g), # Official code: / gaugan.n_disc
            "feature_matching": self.lambda1 * self.fm_loss(real_preds_for_d, fake_preds_for_g) / gaugan.n_disc,
            "vgg": self.lambda2 * vgg_loss(self.vgg, x_real, x_fake),
            "kl": kl_scale * self.lambda3 * self.kld_loss(mu, logvar),
        }
        g_loss = sum(g_terms[name] for name in G_LOSS_TERMS)
        # The discriminator's own loss is also added up without dividing. That matters much less, because it's trained separately: there are no other losses for it to outweigh, and the Adam optimizer mostly cancels out a constant factor.
        d_loss = 0.5 * (
            self.d_adv_loss(real_preds_for_d, True) + \
            self.d_adv_loss(fake_preds_for_d, False)
        )
        return g_loss, d_loss, ops.stop_gradient(x_fake), g_terms

class GauGANApp():
    """
    https://www.tensorflow.org/datasets/catalog/cityscapes
    https://www.cityscapes-dataset.com/

    lambda_kl: raise it linearly from near 0 (0.01) over the first 25 epochs (kl_warmup).
    """
    _path = None
    _epochs = 200                    # total number of train epochs
    _decay_after = 100               # number of epochs with constant lr
    _betas = [0.0, 0.999]
    _learning_rate:float = 0.0001    # generator and encoder
    _d_learning_rate:float = 0.0004  # discriminator
    _batch_size:int = None
    _gaugan_config = None
    _loss: Loss = None
    _gaugan: GauGAN = None
    _dataset = None
    _g_optimizer:Adam = None
    _d_optimizer:Adam = None
    _train_step = None
    def __init__(self, path, output_dir, classes:int, spatial_size, base_channels:int, z_dim: int, n_upsample:int, n_disc_layers:int, n_disc:int, batch_size:int, betas, decay_after, learning_rate, vgg_weights=TORCHVISION_VGG19, checkpoint_path=None, best_checkpoint_path=None, val_path=VAL_DIRS, n_val_samples:int = 8,
                 d_learning_rate=None, lambda_kl:float = 0.01, kl_warmup:int = 25, n_vgg_scenes:int = 500):
        self._path = path                # a folder, or a list of folders, of Cityscapes images + gtFine label maps
        self._classes = classes
        self._betas = betas
        self._batch_size = batch_size
        self._decay_after = decay_after
        # Use SPADE's separate learning rates: 0.0001 for the generator and encoder, 0.0004 for the discriminator
        self._learning_rate = learning_rate                          # generator and encoder
        self._d_learning_rate = d_learning_rate or learning_rate     # discriminator: SPADE trains it 4x faster
        self._kl_warmup = kl_warmup      # number of epochs over which the KL weight rises linearly to lambda_kl
        self._output_dir = output_dir
        # Everything needed to resume training: weights, optimizer and other model state, epoch and loss history.
        # models/ is git-ignored by default (see .gitignore): at (128, 256) the checkpoint is ~560 MiB, mostly Adam optimizer state.
        self._checkpoint_path = checkpoint_path or DEFAULT_CHECKPOINT
        self._best_checkpoint_path = best_checkpoint_path or BEST_CHECKPOINT
        self._history_plot = os.path.join(output_dir, "GauGAN_history.png")
        # Validation scenes drawn at every checkpoint (None to skip): the same scenes and noise each time, so they compare
        self._val_path = val_path
        self._n_val_samples = n_val_samples
        self._n_vgg_scenes = n_vgg_scenes    # number of training and of validation scenes that MeasureVGGAndFID uses (0 to skip)
        self._vgg_history = {"epochs": [], "train": [], "val": []}   # MeasureVGGAndFID's results, one per checkpoint
        self._fid_history = {"epochs": [], "val": []}               # the same. Separate epochs: older checkpoints have no FID
        self._vgg_step = None
        self._inception = None
        self._real_features = None           # InceptionV3's features of the validation photos
        self._gaugan_config = {
            'spatial_size': spatial_size, # Default (256, 512): halve size for memory
            'base_channels': base_channels,        # Default 64: halve channels for memory
            'z_dim': z_dim,
            'n_upsample': n_upsample,            # Default 6: decrease layers for memory
            'n_disc_layers': n_disc_layers,
            'n_disc': n_disc,
        }
        self._gaugan = GauGAN(**self._gaugan_config)
        self._PrepareData()
        self._loss = Loss(lambda3=lambda_kl, vgg_weights=vgg_weights)

    def BuildModel(self):
        self._g_optimizer = Adam(learning_rate=self._learning_rate, beta_1 = self._betas[0], beta_2 = self._betas[1])
        self._d_optimizer = Adam(learning_rate=self._d_learning_rate, beta_1 = self._betas[0], beta_2 = self._betas[1])
        # Build all variables with one forward pass, then the optimizers' slots for them
        x, labels = self._dataset[0]
        self._gaugan(x[:1], labels[:1], training=False)
        self._loss.vgg(x[:1])
        self._g_optimizer.build(self._gaugan.g_variables)
        self._d_optimizer.build(self._gaugan.d_variables)
        self._train_step = self._make_train_step()

    def _make_train_step(self):
        '''
        Builds a jitted, stateless JAX training step.
        The encoder and generator make self._batch_size (8) images, the losses are calculated, and the weights are changed slightly: encoder and generator together, the discriminator separately.
        State is a tuple of arrays: (generator+encoder weights, discriminator weights, other model state
        (batch-norm statistics, spectral-norm vectors, random seed), generator optimizer state, discriminator optimizer state).
        '''
        gaugan, loss = self._gaugan, self._loss
        g_vars, d_vars = gaugan.g_variables, gaugan.d_variables
        trainable = {id(v) for v in g_vars + d_vars}
        state_vars = [v for v in gaugan.variables if id(v) not in trainable]
        vgg_vars = loss.vgg.variables  # frozen: passed in, never updated

        def losses(g_vals, d_vals, state_vals, vgg_vals, x_real, labels, kl_scale):
            mapping = list(zip(g_vars, g_vals)) + list(zip(d_vars, d_vals)) + list(zip(state_vars, state_vals)) + list(zip(vgg_vars, vgg_vals))
            with keras.StatelessScope(state_mapping=mapping) as scope:
                g_loss, d_loss, x_fake, g_terms = loss(x_real, labels, gaugan, training=True, kl_scale=kl_scale)
            new_state_vals = [scope.get_current_value(v) for v in state_vars]
            return (g_loss, d_loss), (x_fake, new_state_vals, g_terms)

        def step(state, vgg_vals, x_real, labels, kl_scale):
            g_vals, d_vals, state_vals, g_opt_vals, d_opt_vals = state
            # One forward pass; then the generator loss is differentiated w.r.t. generator+encoder weights,
            # and the discriminator loss w.r.t. discriminator weights
            (g_loss, d_loss), vjp, (x_fake, state_vals, g_terms) = jax.vjp(
                lambda g, d: losses(g, d, state_vals, vgg_vals, x_real, labels, kl_scale), g_vals, d_vals, has_aux=True)
            g_grads, _ = vjp((ops.ones_like(g_loss), ops.zeros_like(d_loss)))
            _, d_grads = vjp((ops.zeros_like(g_loss), ops.ones_like(d_loss)))
            g_vals, g_opt_vals = self._g_optimizer.stateless_apply(g_opt_vals, g_grads, g_vals)
            d_vals, d_opt_vals = self._d_optimizer.stateless_apply(d_opt_vals, d_grads, d_vals)
            return (g_vals, d_vals, state_vals, g_opt_vals, d_opt_vals), g_loss, d_loss, x_fake, g_terms

        self._state_vars = (g_vars, d_vars, state_vars, self._g_optimizer.variables, self._d_optimizer.variables)
        self._vgg_vars = vgg_vars
        return jax.jit(step, donate_argnums=0)

    def _get_state(self):
        return tuple([v.value for v in group] for group in self._state_vars)

    def _set_state(self, state):
        ''' Writes the training state back into the Keras variables (models and optimizers). '''
        if any(getattr(value, "is_deleted", lambda: False)() for values in state for value in values):
            # A training step failed after its inputs were donated: keep the variables as they were at the epoch start
            print("Training step failed: the model keeps its weights from the start of this epoch")
            return
        for group, values in zip(self._state_vars, state):
            for v, value in zip(group, values):
                v.assign(value)

    _state_groups = ("generator", "discriminator", "model_state", "g_optimizer", "d_optimizer")

    def SaveCheckpoint(self, epochs_done:int, cur_step:int, g_losses, d_losses, g_terms=None):
        '''
        Saves the full training state to self._checkpoint_path: weights, both optimizers' state, batch-norm statistics,
        spectral-norm vectors, the random seed, the number of finished epochs and the per-epoch loss history.
        The file is written next to the old one and then renamed, so a crash while saving never corrupts the last checkpoint.
        '''
        arrays = {}
        for name, group in zip(self._state_groups, self._state_vars):
            for i, v in enumerate(group):
                arrays[f"{name}/{i:04d}"] = numpy.asarray(v.value)
        meta = {
            "epochs_done": epochs_done, "cur_step": cur_step,
            "g_losses": list(g_losses), "d_losses": list(d_losses),
            "g_terms": {name: list(values) for name, values in (g_terms or {}).items()},
            "vgg_history": self._vgg_history,
            "fid_history": self._fid_history,
            "config": self._gaugan_config, "batch_size": self._batch_size,
            "paths": {name: [v.path for v in group] for name, group in zip(self._state_groups, self._state_vars)},
        }
        arrays["meta"] = numpy.array(json.dumps(meta))
        os.makedirs(os.path.dirname(self._checkpoint_path) or ".", exist_ok=True)
        tmp = self._checkpoint_path + ".tmp.npz"
        numpy.savez(tmp, **arrays)
        os.replace(tmp, self._checkpoint_path)
        print(f"Saved checkpoint after {epochs_done} epochs to {self._checkpoint_path}")
        if g_losses:
            # Keep the loss plot as current as the checkpoint, so it exists also when training is stopped early
            PlotGANPanels("GauGAN", g_losses, d_losses, g_terms, to_file=self._history_plot, vgg_history=self._vgg_history)
        if self._val_path:
            self.SampleValidation(to_file=os.path.join(self._output_dir, f"GauGAN_val_epoch{epochs_done:03d}.png"))

    def LoadCheckpoint(self):
        '''
        Restores the training state saved by SaveCheckpoint. Call after BuildModel().
        Returns (epochs_done, cur_step, g_losses, d_losses, g_terms).
        g_terms holds None for epochs saved before the terms were logged.
        '''
        with numpy.load(self._checkpoint_path) as data:
            meta = json.loads(str(data["meta"]))
            if json.loads(json.dumps(self._gaugan_config)) != meta["config"]:
                raise ValueError(f"{self._checkpoint_path} was saved with a different model configuration:\n"
                                 f"  checkpoint: {meta['config']}\n  current:    {json.loads(json.dumps(self._gaugan_config))}\n"
                                 "Delete or move the checkpoint to start training from scratch.")
            for name, group in zip(self._state_groups, self._state_vars):
                if len(meta["paths"][name]) != len(group):
                    raise ValueError(f"{self._checkpoint_path}: {name} has {len(meta['paths'][name])} variables, the model has {len(group)}. "
                                     "Delete or move the checkpoint to start training from scratch.")
                for i, v in enumerate(group):
                    value = data[f"{name}/{i:04d}"]
                    if tuple(value.shape) != tuple(v.shape):
                        raise ValueError(f"{self._checkpoint_path}: {v.path} has shape {value.shape}, the model expects {tuple(v.shape)}")
                    v.assign(value)
        print(f"Resumed from {self._checkpoint_path}: {meta['epochs_done']} epochs done")
        self._vgg_history = meta.get("vgg_history") or {"epochs": [], "train": [], "val": []}   # empty before it was measured
        self._fid_history = meta.get("fid_history") or {"epochs": [], "val": []}
        g_terms = meta.get("g_terms") or {}
        g_terms = {name: g_terms.get(name, [None] * len(meta["g_losses"])) for name in G_LOSS_TERMS}
        return meta["epochs_done"], meta["cur_step"], meta["g_losses"], meta["d_losses"], g_terms

    def Train(self, epochs:int, display_step:int = 100, checkpoint_every:int = 5, resume:bool = True):
        '''
        Trains for `epochs` epochs in total, saving a checkpoint every `checkpoint_every` epochs, after the last epoch, and on Ctrl+C.
        resume: continue from self._checkpoint_path if it exists, else start from scratch.
        photo → [ENCODER] → mu, logvar
                                ↓
                    kld_loss(mu, logvar) = 51      ← SOURCE: raw KL, summed over the 8 photos in a batch
                                ↓ × 0.001 (KL weight)
                            kl = 0.051              ← added to the generator loss, printed in the Epoch line
                                ↓ ÷ 0.001, ÷ 8   <- 0.001: lambda_kl = 0.01 in GauGANApp.__init__, divided by 10 in Loss.__init__
                    KL per photo = 6.4           ← only for you to read, not used in training        
        '''
        if self._train_step is None:
            self.BuildModel()
        self._epochs = epochs
        start_epoch, cur_step = 0, 0
        g_losses, d_losses = [], []   # per-epoch means, for the loss plot
        g_terms = {name: [] for name in G_LOSS_TERMS}   # per-epoch means of the weighted generator loss terms
        if resume and os.path.exists(self._checkpoint_path):
            start_epoch, cur_step, g_losses, d_losses, g_terms = self.LoadCheckpoint()

        mean_g_loss = 0.0
        mean_d_loss = 0.0
        mean_terms = dict.fromkeys(G_LOSS_TERMS, 0.0)
        vgg_vals = [v.value for v in self._vgg_vars]
        writer = Writer(f"logs/GauGAN/{datetime.now().strftime('%Y-%m-%d-%H%M%S')}") # tensorboard --logdir logs
        # What the following 2 nested for-loop do:
        # for epoch in 200 epochs:                    outer loop
        #    set the learning rate and the KL weight
        #    for batch in 372 batches:               inner loop
        #        train on 8 photos
        #    shuffle the photos
        #    print the epoch's averages, and every few epochs measure vgg and save a checkpoint
        for epoch in tqdm(range(start_epoch, epochs), initial=start_epoch, total=epochs, position=0, colour="green", desc="Epochs"): # epochs progress bar. position is the line a bar is drawn on: 0 for epochs, 1 for batches below it.
            start = time.time()
            # Learning rate schedule: constant for decay_after epochs, then linear decay to 0
            lr_scale = self._lr_lambda(epoch)
            self._g_optimizer.learning_rate = self._learning_rate * lr_scale
            self._d_optimizer.learning_rate = self._d_learning_rate * lr_scale
            kl_scale = numpy.float32(self._kl_scale(epoch))
            state = self._get_state()  # the learning rate is part of the optimizer state
            epoch_g_loss = epoch_d_loss = 0.0
            epoch_terms = dict.fromkeys(G_LOSS_TERMS, 0.0)
            epoch_start_step = cur_step
            interrupted = False
            try:
                # batches progress bar. position is the line a bar is drawn on: 0 for epochs, 1 for batches below it.
                # leave=False removes the batch bar when its epoch is finished. Without it, finished bars can clutter the screen.
                for batch in tqdm(self._dataset, position=1, leave=False, colour="cyan", desc=f"Epoch {epoch + 1}, batches"):
                    # this loop goes through all 2,975 training photos once, self._batch_size (8) at a time, and updates the model after every self._batch_size. One full pass of this loop is one epoch.
                    # self._dataset delivers one batch at a time: self._batch_size (8) photos and their label maps. 2,975 ÷ 8 gives 372 batches, and the last one holds only 7 photos. 
                    # So the loop runs 372 times per epoch, and tqdm draws the progress bar that counts to 372.
                    x_real, labels = batch # x_real holds the self._batch_size (8) photos, labels their label maps with the boundary map.
                    state, g_loss, d_loss, x_fake, step_terms = self._train_step(state, vgg_vals, x_real, labels, kl_scale)
                    # Adding up the losses: epoch_g_loss, epoch_d_loss and epoch_terms become the epoch's averages. Those are the points in the loss plot.
                    g_loss, d_loss = float(g_loss), float(d_loss)
                    epoch_g_loss += g_loss / len(self._dataset)
                    epoch_d_loss += d_loss / len(self._dataset)
                    for name in G_LOSS_TERMS:
                        value = float(step_terms[name])
                        epoch_terms[name] += value / len(self._dataset)
                        mean_terms[name] += value / display_step

                    mean_g_loss += g_loss / display_step
                    mean_d_loss += d_loss / display_step

                    if cur_step % display_step == 0 and cur_step > 0:
                        # Every display_step steps, it prints the average losses since the last report and saves the current images as GauGAN_step…_fake.png and GauGAN_step…_real.png.
                        # tqdm.write(), not print(): it clears the progress bar, prints the line, and redraws the bar below it. print() would append the line to the end of the bar
                        tqdm.write('Step {}: Generator loss: {:.5f} ({}), Discriminator loss: {:.5f}'.format(
                            cur_step, mean_g_loss, ", ".join(f"{name} {value:.3f}" for name, value in mean_terms.items()), mean_d_loss))
                        show_tensor_images(x_fake, to_file=os.path.join(self._output_dir, f"GauGAN_step{cur_step}_fake.png"))
                        show_tensor_images(x_real, to_file=os.path.join(self._output_dir, f"GauGAN_step{cur_step}_real.png"))
                        for name, value in {"generator": g_loss, "discriminator": d_loss, **step_terms}.items():
                            writer.add_scalar(f"step/{name}", float(value), cur_step)
                        mean_g_loss = 0.0
                        mean_d_loss = 0.0
                        mean_terms = dict.fromkeys(G_LOSS_TERMS, 0.0)
                    cur_step += 1
            except KeyboardInterrupt:
                interrupted = True
            finally:
                self._set_state(state)  # keep the trained weights, also if training is interrupted
            if interrupted:
                # Keep the weights trained so far; the unfinished epoch is run again in full on resume
                self.SaveCheckpoint(epoch, epoch_start_step, g_losses, d_losses, g_terms)
                tqdm.write(f"Interrupted during epoch {epoch + 1}. Run again to resume.")
                writer.close()
                raise KeyboardInterrupt
            self._dataset.on_epoch_end() # reshuffle for the next epoch
            g_losses.append(epoch_g_loss)
            d_losses.append(epoch_d_loss)
            for name in G_LOSS_TERMS:
                g_terms[name].append(epoch_terms[name])
            tqdm.write(f"Epoch {epoch + 1}: {time.time()-start}s, Generator loss: {epoch_g_loss:.5f} "
                       f"({', '.join(f'{name} {value:.3f}' for name, value in epoch_terms.items())}), Discriminator loss: {epoch_d_loss:.5f}")
            # Unweighted KL per photo: how much information z carries about the photo. Near 0 means the encoder has collapsed
            # At the end of each epoch. It takes the epoch's average kl and undoes the weight and the sum over the batch.
            # len(self._dataset) is 372 batches and len(self._dataset.examples) is 2,975 photos, so that part is the "÷ 8"
            kl_per_photo = epoch_terms["kl"] * len(self._dataset) / (kl_scale * self._loss.lambda3 * len(self._dataset.examples))
            tqdm.write(f"  KL per photo: {kl_per_photo:.2f} (KL weight at {kl_scale:.0%} of its final value)")
            for name, value in {"generator": epoch_g_loss, "discriminator": epoch_d_loss, **epoch_terms, "kl_per_photo": kl_per_photo,
                                "learning_rate": self._learning_rate * lr_scale}.items(): # learning_rate: generator and encoder
                writer.add_scalar(f"epoch/{name}", float(value), epoch + 1)
            writer.flush()
            if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == epochs:
                best = False
                try:
                    if self._val_path and self._n_vgg_scenes:
                        train_vgg, val_vgg, val_fid = self.MeasureVGGAndFID()
                        for name, value in zip(("epochs", "train", "val"), (epoch + 1, train_vgg, val_vgg)):
                            self._vgg_history[name].append(value)
                        self._fid_history["epochs"].append(epoch + 1)
                        self._fid_history["val"].append(val_fid)
                        best = val_fid <= min(self._fid_history["val"])
                        for name, value in {"train_vgg": train_vgg, "val_vgg": val_vgg, "val_fid": val_fid}.items():
                            writer.add_scalar(f"epoch/{name}", float(value), epoch + 1)
                except KeyboardInterrupt:
                    interrupted = True   # skip the measurement, but still save the finished epoch
                except Exception as e:
                    tqdm.write(f"  vgg and FID measurement failed, saving the checkpoint without it: {e}")
                self.SaveCheckpoint(epoch + 1, cur_step, g_losses, d_losses, g_terms)
                if best:
                    # Copy, then rename: a crash while copying never corrupts the previous best checkpoint
                    shutil.copyfile(self._checkpoint_path, self._best_checkpoint_path + ".tmp")
                    os.replace(self._best_checkpoint_path + ".tmp", self._best_checkpoint_path)
                    tqdm.write(f"Lowest validation FID so far: {val_fid:.1f} at epoch {epoch + 1}. Also saved to {self._best_checkpoint_path}")
                if interrupted:
                    tqdm.write(f"Interrupted after epoch {epoch + 1}. Run again to resume.")
                    writer.close()
                    raise KeyboardInterrupt
        writer.close()
        PlotGANPanels("GauGAN", g_losses, d_losses, g_terms, to_file=self._history_plot, vgg_history=self._vgg_history)
        return g_losses, d_losses, g_terms

    def Generate(self, label_map, x=None):
        '''
        Generates images from one-hot label maps (B, H, W, n_classes).
        With a real image x the style comes from its encoding, otherwise z is sampled from N(0, I).

        Photo's style column:
        photo → [ENCODER] → mu → z = mu ─────→ [GENERATOR] → image
                                                    ↑
                                                label map

        Noise 1 column:
        random numbers → z = noise[0] ───────→ [GENERATOR] → image
                                                    ↑
                                                label map

        Noise 2 column:
        different random numbers → z = noise[1] → [GENERATOR] → image
                                                    ↑
                                                label map        
        '''
        label_map = numpy.asarray(label_map)
        if x is not None:
            mu, logvar = self._gaugan.encode(numpy.asarray(x), training=False)
            z = self._gaugan.sample_z(mu, logvar)
        else:
            z = self._gaugan.sample_prior(label_map.shape[0])
        return self._gaugan.generate(z, label_map, training=False)

    def MeasureVGGAndFID(self, n:int = None):
        '''
        Measures vgg on n training scenes and n validation scenes (default n_vgg_scenes), and the FID on the validation scenes. Nothing is trained: no weight changes.
        The FID chooses the best checkpoint: vgg chose epoch 140 (CompareGANs' FID 64.9) although epoch 200 was better (62.3).
        Compare this FID only between epochs, not with CompareGANs, which generates the images from random numbers. Here they are made with the encoder, as for vgg.
        vgg: both are measured in exactly the same way: inference mode, z = mu, no flips. So the two numbers compare directly:
          both falling                                  -> the model is really improving
          training falling, validation flat or rising   -> the model is memorising the training photos
        They differ a little from the vgg in the Epoch line, which is measured in training mode, with sampled z and flips.
        Returns (training vgg, validation vgg, validation FID).

        VGG19 only ever judges images made with the encoder.
        Why not images from random numbers: VGG19 doesn't judge whether an image looks real. It only measures how much an image differs from one particular photo, so there has to be a photo that the image is supposed to match.
        - Made with the encoder: z describes that photo, so the image should look like it. A difference is a real mistake.
        - Made from random numbers: z describes no photo. If the scene's photo shows a white van and the random z gives a red one, vgg counts that as an error, although a red van is just as correct.

        In training, it would do harm. The generator would be told that every random z must produce that same photo. The easiest way to do that is to ignore z, and then columns 4 and 5 would look identical. 
        That would destroy the variety you want.

        In validation, it would do no harm, but it would tell you little. The number would be higher, and you couldn't tell whether the images were bad or just had different colours from the photo.

        So how does the generator learn to handle random numbers? Through kl. It keeps the encoder's z values close to ordinary random numbers. 
        In training, the generator therefore sees z values similar to the random ones it gets later, although it never trains on purely random ones.

        And what judges columns 4 and 5? Your eyes, and CompareGANs. FID compares all 500 generated images as a group with all 500 photos as a group, so no image has to match a particular photo.

        Why no random draw in validation: you want to compare epoch 125 with epoch 150. With a random draw, the same photo would give a slightly different image, and a slightly different vgg, each time you measured. 
        You couldn't tell whether a change came from the training or from chance. With mu, only the training can change the result. And mu is the centre of the draws, so it's the encoder's best single description of the photo.
        '''
        n = n or self._n_vgg_scenes
        gaugan, vgg, weight = self._gaugan, self._loss.vgg, self._loss.lambda2
        variables = gaugan.variables + vgg.variables
        if self._vgg_step is None:
            def step(values, x_real, labels):
                with keras.StatelessScope(state_mapping=list(zip(variables, values))):
                    mu, _ = gaugan.encode(x_real, training=False)
                    x_fake = gaugan.generate(mu, labels, training=False) # mu goes in where z was
                    return weight * vgg_loss(vgg, x_real, x_fake), x_fake
            self._vgg_step = jax.jit(step)
        values = [v.value for v in variables]
        self._inception = self._inception or InceptionFeatures()
        results, real, fake = [], [], []
        for path in (self._path, self._val_path):
            data = GauGANCityscapeDataGenerator(path, img_size=self._gaugan_config["spatial_size"], n_classes=self._classes,
                                                batch_size=self._batch_size, shuffle=False)
            # n scenes spread evenly over the folder's cities, the same ones every time
            chosen = numpy.linspace(0, len(data.examples) - 1, min(n, len(data.examples))).round().astype(int)
            data.examples = [data.examples[i] for i in chosen]
            data.indices = numpy.arange(len(data.examples))
            total = 0.0
            for i in range(len(data)):
                x_real, labels = data[i]
                loss, x_fake = self._vgg_step(values, x_real, labels)
                total += float(loss) * len(x_real)   # the last batch can be smaller
                if path is self._val_path:
                    fake.append(self._inception(x_fake))
                    if self._real_features is None or len(self._real_features) != len(data.examples):
                        real.append(self._inception(x_real))
            results.append(total / len(data.examples))
        if real:
            self._real_features = numpy.concatenate(real) # the photos never change, so once per start is enough
        results.append(FrechetInceptionDistance(numpy.concatenate(fake), self._real_features))
        tqdm.write(f"  vgg on up to {n} scenes each: training {results[0]:.4f}, validation {results[1]:.4f}. FID on the validation scenes: {results[2]:.1f}")
        return tuple(results)

    def SampleValidation(self, n:int = None, to_file:str = None, seed:int = 0):
        '''
        Draws the first n validation scenes (sorted by file name), one row each, in five columns:
          real photo (truth) | coloured label map | generated from the label map and z = mu | generated from the label map alone, noise 1 | noise 2
                                       ↑
                              made by ColouriseLabels          
        The model never trains on these scenes. The scenes and the noise (from `seed`) are the same at every call,
        so images saved at different checkpoints compare directly. Saved as a PNG; returns the grid as uint8 (H, W, 3).
        '''
        n = n or self._n_val_samples
        val = GauGANCityscapeDataGenerator(self._val_path, img_size=self._gaugan_config["spatial_size"], n_classes=self._classes,
                                           batch_size=n, shuffle=False)
        x, labels = val[0]
        n = len(x)
        noise = numpy.random.default_rng(seed).standard_normal((2, n, self._gaugan.z_dim)).astype(numpy.float32)
        mu, _ = self._gaugan.encode(x, training=False)   # the photo's style, without sampling noise. photo -> 256 numbers
        columns = [x, None,
                   self._gaugan.generate(mu, labels, training=False),
                   self._gaugan.generate(noise[0], labels, training=False),
                   self._gaugan.generate(noise[1], labels, training=False)]
        to_uint8 = lambda images: numpy.clip((numpy.asarray(images) + 1) * 127.5 + 0.5, 0, 255).astype(numpy.uint8)
        columns = [ColouriseLabels(labels[..., :self._classes]) if c is None else to_uint8(c) for c in columns]
        gap = 4
        h, w = x.shape[1:3]
        grid = numpy.full((n * h + (n - 1) * gap, len(columns) * w + (len(columns) - 1) * gap, 3), 255, numpy.uint8)
        for row in range(n):
            for col, images in enumerate(columns):
                grid[row * (h + gap):row * (h + gap) + h, col * (w + gap):col * (w + gap) + w] = images[row]
        to_file = to_file or os.path.join(self._output_dir, "GauGAN_val.png")
        os.makedirs(os.path.dirname(to_file) or ".", exist_ok=True)
        PILImage.fromarray(grid).save(to_file)
        print(f"Saved {to_file}: columns are photo | label map | photo's style | label map alone (noise 1) | (noise 2)")
        # The fakes differ only in z: differences near 0 mean the generator ignores z
        difference = lambda a, b: numpy.abs(columns[a].astype(numpy.float32) - columns[b]).mean()
        print(f"  Average pixel difference (0-255): fake from noise 1 vs fake from noise 2 {difference(3, 4):.1f}, "
              f"fake from mu vs fake from noise 1 {difference(2, 3):.1f}")
        return grid

    def _PrepareData(self):
        # Cityscapes images + semantic label maps, resized to spatial_size, NHWC batches of NumPy arrays
        self._dataset = GauGANCityscapeDataGenerator(
            self._path, img_size=self._gaugan_config["spatial_size"], n_classes=self._classes,
            batch_size=self._batch_size, shuffle=True, flip=True)

    def _kl_scale(self, epoch):
        '''
        KL weight schedule: rises linearly over the first kl_warmup epochs, then stays at 1.
        With the full weight from the start, the encoder outputs N(0, 1) for every photo before the generator has learned
        to use z, and the generator then ignores z for good (posterior collapse).
        '''
        return min(1., (epoch + 1) / self._kl_warmup) if self._kl_warmup else 1.

    def _lr_lambda(self, epoch):
        ''' Function for scheduling learning rate '''
        if epoch < self._decay_after or self._epochs <= self._decay_after:
            return 1.
        return 1 - float(epoch - self._decay_after) / (self._epochs - self._decay_after)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train GauGAN on Cityscapes; rerun to resume from the last checkpoint.")
    parser.add_argument("--plot", action="store_true", help="only plot the loss history stored in the checkpoint, then exit")
    parser.add_argument("--sample", type=int, nargs="?", const=8, metavar="N",
                        help="only draw N validation scenes (default 8) with the checkpoint's weights, then exit")
    parser.add_argument("--vgg", action="store_true",
                        help="only measure vgg on training and validation scenes and the FID on validation scenes with the checkpoint's weights, then exit")
    parser.add_argument("--best", action="store_true",
                        help="with --sample or --vgg: use the checkpoint with the lowest validation FID instead of the latest")
    parser.add_argument("--epochs", type=int, default=200,
                        help="total number of epochs to train (default 200); rerun with a larger number to continue")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="save a checkpoint every N epochs (default 5)")
    args = parser.parse_args()
    if args.plot:
        PlotCheckpointHistory(DEFAULT_CHECKPOINT, to_file=os.path.join("output/GauGAN", "GauGAN_history.png"))
        raise SystemExit
    classes = 35
    spatial_size = (128, 256) # Default (256, 512): halve size for memory
    base_channels = 32        # Default 64: halve channels for memory
    z_dim = 256
    n_upsample = 5            # Default 6: decrease layers for memory
    n_disc_layers = 2
    n_disc = 3

    # Default 32: decrease for memory. Measured at (128, 256): weights, optimizer state and VGG take ~0.6 GiB, and one training step
    # needs ~0.3 GiB per example: batch 4 ~2.0 GiB, batch 8 ~3.2 GiB, batch 16 ~5.5 GiB in total (the GPU needs somewhat less).
    batch_size = 8
    epochs = args.epochs            # total number of train epochs
    decay_after = 100               # number of epochs with constant lr
    betas = [0.0, 0.999]
    learning_rate:float = 0.0001    # generator and encoder, as in SPADE
    d_learning_rate:float = 0.0004  # discriminator, as in SPADE

    InitializeGPU()
    # Training split only: the test split's gtFine label maps are placeholders
    train_dirs = ["data/CityScapes/leftImg8bit/train", "data/CityScapes/gtFine/train"]
    Path("output/GauGAN").mkdir(parents=True, exist_ok=True)
    Path("output/GauGAN").is_dir()
    # def __init__(self, path, classes:int, spatial_size, base_channels:int, z_dim: int, n_upsample:int, n_disc_layers:int, n_disc:int, batch_size:int, betas, decay_after, learning_rate, vgg_weights='imagenet', output_dir="output", checkpoint_path=None):
    checkpoint = BEST_CHECKPOINT if args.best and (args.sample or args.vgg) else DEFAULT_CHECKPOINT
    gaugan = GauGANApp(train_dirs, "output/GauGAN", classes, spatial_size, base_channels, z_dim, n_upsample, n_disc_layers, n_disc, batch_size, betas, decay_after, learning_rate, d_learning_rate=d_learning_rate, checkpoint_path=checkpoint)
    gaugan.BuildModel()
    if args.vgg:
        if not os.path.exists(checkpoint):
            raise SystemExit(f"--vgg needs a trained checkpoint, but {checkpoint} does not exist")
        gaugan.LoadCheckpoint()
        gaugan.MeasureVGGAndFID()
        raise SystemExit
    if args.sample:
        if not os.path.exists(checkpoint):
            raise SystemExit(f"--sample needs a trained checkpoint, but {checkpoint} does not exist")
        epochs_done = gaugan.LoadCheckpoint()[0]
        gaugan.SampleValidation(args.sample, to_file=os.path.join("output/GauGAN", f"GauGAN_val_{'best_' if args.best else ''}epoch{epochs_done:03d}.png"))
        raise SystemExit
    gaugan.Train(epochs, checkpoint_every=args.checkpoint_every)
