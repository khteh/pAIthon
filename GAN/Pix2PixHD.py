import os, time, json, gc, shutil
# Pix2PixHD's training step is written for JAX (jax.value_and_grad, jax.jit). The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
# Share of GPU memory JAX reserves up front (utils.GPU.InitializeGPU's default is 0.75), as in GauGAN. An exported value wins.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
# Plots are only saved, never shown. Without this, matplotlib uses tkinter for its figures, which prints errors when a background thread (see _Batches) cleans them up.
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy, keras, jax
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from PIL import Image as PILImage
from sklearn.cluster import KMeans
from tensorboard.summary import Writer
from tqdm import tqdm
from keras import ops
from keras.initializers import RandomNormal
from keras.layers import Input, Conv2D, Conv2DTranspose, ReLU, LeakyReLU, GroupNormalization, AveragePooling2D, ZeroPadding2D, Layer
from keras.models import Model, Sequential
from keras.optimizers import Adam
from keras.utils import plot_model
from .CityscapesDataGenerator import Pix2PixCityscapeDataGenerator, ColouriseLabels
from utils.FID import FrechetInceptionDistance, InceptionFeatures
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotGANPanels
from utils.VGG19 import VGG19Features, vgg_loss
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

OUTPUT_DIR = os.path.join("output", "Pix2PixHD")
# ---------- Settings to raise on a GPU with more memory ----------
# Image width of phase 1 in pixels, a multiple of 32. Everything else follows from it: the height is half of it, and phase 2's images are twice as large.
#   PHASE1_WIDTH   Phase 1       Phase 2       GPU memory phase 1 / 2 (batch size 1, estimated on the CPU)
#   256            256 x 128     512 x 256     1.2 / 2.0 GiB
#   512            512 x 256     1024 x 512    2.2 / 5.0 GiB
#   1024           1024 x 512    2048 x 1024   6.0 / 17.2 GiB   (the notebook's sizes)
PHASE1_WIDTH = 256
BATCH_SIZE = 1      # as in the notebook
BASE_CHANNELS = 64  # as in the notebook
# -----------------------------------------------------------------
MAX_SKIPPED_STEPS = 20 # Stop the training after so many steps in a row with invalid numbers (NaN)
MAX_GRADIENT = 1000. # A step with a larger gradient is skipped. Adam squares the gradients: above about 1.8e19 the square is infinite, and the next update turns the weights into NaN
# Instance ids in Cityscapes: the class id for classes without separate objects (e.g. 7: road), else class id * 1000 + number (e.g. 26003: the 4th car)
IDS_PER_CLASS = 1000

def ConvInitializer():
    return RandomNormal(mean=0.0, stddev=0.02)

def InstanceNormalization(channels):
    '''
    Normalizes every channel of every image on its own. Keras has no such layer: GroupNormalization with as many groups as channels does the same.
    center=False, scale=False: no trainable shift and scale, as in the notebook (affine=False).
    '''
    return GroupNormalization(groups=channels, axis=-1, epsilon=1e-5, center=False, scale=False)

class ReflectionPad2D(Layer):
    ''' Pads all four sides with a mirror image of the pixels at the border, instead of zeros. '''
    def __init__(self, padding:int = 1):
        super().__init__()
        self._padding = padding

    def call(self, x):
        p = self._padding
        return ops.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], mode="reflect")

    def compute_output_shape(self, input_shape):
        b, h, w, c = input_shape
        return (b, h + 2 * self._padding, w + 2 * self._padding, c)

class ResidualBlock(Layer):
    '''
    ResidualBlock Class
    Values
        channels: the number of channels throughout the residual block, a scalar
    '''
    def __init__(self, channels):
        super().__init__()
        self._block = Sequential([
            ReflectionPad2D(1),
            Conv2D(channels, kernel_size=3, padding="valid", kernel_initializer=ConvInitializer()),
            InstanceNormalization(channels),
            ReLU(),
            ReflectionPad2D(1),
            Conv2D(channels, kernel_size=3, padding="valid", kernel_initializer=ConvInitializer()),
            InstanceNormalization(channels),
        ])

    def call(self, x):
        return x + self._block(x)

    def compute_output_shape(self, input_shape):
        return input_shape

def _InputBlock(channels):
    return [ReflectionPad2D(3), Conv2D(channels, kernel_size=7, padding="valid", kernel_initializer=ConvInitializer()), InstanceNormalization(channels), ReLU()]

def _DownBlock(channels):
    ''' Halves height and width '''
    return [Conv2D(channels, kernel_size=3, strides=2, padding="same", kernel_initializer=ConvInitializer()), InstanceNormalization(channels), ReLU()]

def _UpBlock(channels):
    ''' Doubles height and width '''
    return [Conv2DTranspose(channels, kernel_size=3, strides=2, padding="same", kernel_initializer=ConvInitializer()), InstanceNormalization(channels), ReLU()]

def _OutputBlock(channels):
    ''' tanh: values between -1 and 1 '''
    return [ReflectionPad2D(3), Conv2D(channels, kernel_size=7, padding="valid", kernel_initializer=ConvInitializer(), activation="tanh")]

"""
## Multiscale Generator: Generating at multiple scales (resolutions)
The Pix2PixHD generator is comprised of two separate subcomponent generators: G1 is called the global generator and operates at low resolution (1024 x 512) to transfer styles. 
G2 is the local enhancer and operates at high resolution (2048 x 1024) to deal with higher resolution.
The architecture for each network is adapted from [Perceptual Losses for Real-Time Style Transfer and Super-Resolution](https://arxiv.org/abs/1603.08155) (Johnson et al. 2016) and is comprised of
   G = [G(F), G(R), G(B)]
where G(F) is a frontend of convolutional blocks (downsampling), G^(R) is a set of residual blocks, and G(B) is a backend of transposed convolutional blocks (upsampling). 
This is just a type of encoder-decoder generator that is similar with Pix2Pix.
G1 is trained first on low-resolution images. Then, G2 is added to the pre-trained G1 and both are trained jointly on high-resolution images. 
Specifically, G2(F) encodes a high-resolution image, G1 encodes a downsampled, low-resolution image, and the outputs from both are summed and passed sequentially to G2(R) and G2(B). 
This pre-training and fine-tuning scheme works well because the model is able to learn accurate coarser representations before using them to touch up its refined representations, since learning high-fidelity representations is generally a pretty hard task.
   G = [G2(F), G1(F), G1(R), G1(B), G2(R), G2(B)]

Phase 1 learns to draw a small street scene. Phase 2 learns to add sharp detail at twice the size. 
It works like a painter: first a small sketch that gets the whole scene right, then a large version with the fine details.

	            Phase 1	                Phase 2
Image size	    256 x 128	            512 x 256, 4 times as many pixels
Generator	    G1, the large network	G1 plus G2, a small network around it
Starts from     Random weights	        The trained G1 and encoder from phase 1's best checkpoint
What it trains	G1 and the encoder	    G1 (further) and G2. The encoder stays as it is
Discriminators	2	                    3, because the larger image is judged at one more size

How G1 and G2 work together in phase 2:
label map 512 x 256 ──┬── halved to 256 x 128 ──> G1: what belongs where ──┐
                      │                                                    + ──> G2, second part ──> image 512 x 256
                      └── full size ──> G2, first part: fine details ──────┘

1. G1 sees the small version and takes care of the overall scene: the street, the cars, the light.
2. G2 sees the full size and adds what gets lost at half the size: edges, windows, poles.

	                G1	                                                        G2
Weights	            45.7 million	                                            0.32 million, about 140 times fewer
Convolution layers	25	                                                        10
Works on	        The small label map, 256 x 128	                            The full size, 512 x 256
Job	                The whole scene: what belongs where and what it looks like	Sharp details
Trained in	        Phase 1, and further in phase 2	                            Phase 2 only

G2 is split into two parts. One works before G1's result arrives, the other after it. So G1 sits in the middle, like the filling of a sandwich:
              label map, 512 x 256
                │              │
           G2, part 1       made half as large
           (2 layers)          │
                │              G1
                │          (25 layers)
                │              │
                └──── add ─────┘
                       │
                  G2, part 2
                  (8 layers)
                       │
               image, 512 x 256

1. The label map goes to both networks: to G2 at full size, to G1 at half size.
2. G1 and G2's first part each produce a result of the same shape. The two are added together.
3. G2's second part turns the sum into the finished image.

Why is the small one enough for the larger image?
G1 has already done the hard part. G2 only has to enlarge its result and sharpen the details, and that takes far fewer weights.

Train everything at once?
1. Yes, without --phase.
2. Large images are harder to learn. At the start, the network draws only noise. Learning layout and fine detail at the same time often goes wrong, while the layout is much easier to learn in small images.
3. G2 needs something useful from G1. If G1 were untrained, G2 would be adding details to noise.
4. It saves time. In phase 1, an epoch takes 4.5 minutes, in phase 2 about 9. So the basics are learned in the cheaper phase.
5. It gives opportunity to spot problems early and correct course before committing to costly phase 2. 
   For example, if the model is drawing cars in the wrong place, you can fix the label maps before phase 2 starts.
   I found the memorizing and trained phase 1 again with image augmentation (flip: mirror each scene left-right with probability 0.5) before building on it for phase 2.

This is the method from the Pix2PixHD paper. It isn't a workaround, for a small GPU for instance.
"""
class GlobalGenerator(Model):
    '''
    GlobalGenerator Class
    Implements the global subgenerator (G1) for transferring styles at lower resolutions.
    Even though the global generator is nested inside the local enhancer, you'll still need a separate module for training G1 on its own first.
    Starts from the label map, boundary map and features. Label map goes in once, at the start.
    
    Values:
        out_channels: the number of output channels, a scalar
        base_channels: the number of channels in first convolutional layer, a scalar
        fb_blocks: the number of frontend / backend blocks, a scalar
        res_blocks: the number of residual blocks, a scalar
    '''
    def __init__(self, out_channels, base_channels=64, fb_blocks=3, res_blocks=9, **kwargs):
        super().__init__(**kwargs)
        channels = [base_channels * 2 ** i for i in range(fb_blocks + 1)] # 64, 128, 256, 512
        g1 = _InputBlock(base_channels)
        for c in channels[1:]:              # Frontend blocks
            g1 += _DownBlock(c)
        for _ in range(res_blocks):         # Residual blocks
            g1 += [ResidualBlock(channels[-1])]
        for c in reversed(channels[:-1]):   # Backend blocks
            g1 += _UpBlock(c)
        self.g1 = Sequential(g1, name="g1")
        # Output convolutional layer as its own Sequential since it will be omitted in second training phase
        self.out_layers = Sequential(_OutputBlock(out_channels), name="g1_output")

    def call(self, x):
        return self.out_layers(self.g1(x))

class LocalEnhancer(Model):
    '''
    LocalEnhancer Class:
    Implements the local enhancer subgenerator (G2) for handling larger scale images.
    The local enhancer uses (a pretrained) G1 as part of its architecture. The residual connections from the last layers of G2(F) and G1(B) are added together and passed through G2(R) and G2(B) to synthesize a high-resolution image.
    G1 is the trained one of phase 1, without its output layers, and is trained further here.
    Values:
        g1: GlobalGenerator.g1, a Sequential
        out_channels: the number of output channels, a scalar
        base_channels: the number of channels in first convolutional layer, a scalar. Half of G1's, so that the outputs of G2(F) and G1(B) have the same number
        local_res_blocks: the number of local enhancer residual blocks, a scalar
    '''
    def __init__(self, g1, out_channels, base_channels=32, local_res_blocks=3, **kwargs):
        super().__init__(**kwargs)
        # Downsampling layer for high-res -> low-res input to g1
        self.downsample = AveragePooling2D(3, strides=2, padding="same")
        self.g1 = g1
        # Local frontend block
        self.g2_front = Sequential(_InputBlock(base_channels) + _DownBlock(2 * base_channels), name="g2_front")
        # Local residual and backend blocks
        self.g2_back = Sequential([ResidualBlock(2 * base_channels) for _ in range(local_res_blocks)] + _UpBlock(base_channels) + _OutputBlock(out_channels), name="g2_back")

    def call(self, x):
        x_g1 = self.g1(self.downsample(x))      # Output from g1_B
        x_g2 = self.g2_front(x)                 # Output from g2_F
        return self.g2_back(x_g1 + x_g2)        # Final output from g2_B
    
# Multiscale Discriminator: Discriminating at different scales too! Pix2PixHD uses 3 separate subcomponents (subdiscriminators D1, D2, and D3) to generate predictions. 
# They all have the same architectures but D2 and D3 operate on inputs downsampled by 2x and 4x, respectively. Each subdiscriminator is a PatchGAN.
class Discriminator(Layer):
    '''
    Discriminator Class
    Implements the discriminator class for a subdiscriminator, which can be used for all the different scales, just with different argument values.
    Pix2PixHD uses 3 separate subcomponents (subdiscriminators D1, D2 and D3) to generate predictions. They all have the same architectures but D2 and D3 operate on inputs downsampled by 2x and 4x, respectively.
    Each subdiscriminator is a PatchGAN: it outputs one score per patch of the image, not one per image. It also returns the outputs of its intermediate layers, for the feature matching loss.

    Values:
        base_channels: the number of channels in first convolutional layer, a scalar
        n_layers: the number of convolutional layers, a scalar
    '''
    def __init__(self, base_channels=64, n_layers=3, **kwargs):
        super().__init__(**kwargs)
        conv = lambda channels, strides: [ZeroPadding2D(2), Conv2D(channels, kernel_size=4, strides=strides, padding="valid", kernel_initializer=ConvInitializer())]
        # Initial convolutional layer
        self._blocks = [Sequential(conv(base_channels, 2) + [LeakyReLU(0.2)])]
        # Downsampling convolutional layers
        channels = base_channels
        for _ in range(1, n_layers):
            channels = min(2 * channels, 512)
            self._blocks.append(Sequential(conv(channels, 2) + [InstanceNormalization(channels), LeakyReLU(0.2)]))
        # Output convolutional layer
        channels = min(2 * channels, 512)
        self._blocks.append(Sequential(conv(channels, 1) + [InstanceNormalization(channels), LeakyReLU(0.2)] + conv(1, 1)))

    def call(self, x):
        outputs = [] # for feature matching loss
        for block in self._blocks:
            x = block(x)
            outputs.append(x)
        return outputs

class MultiscaleDiscriminator(Model):
    '''
    MultiscaleDiscriminator Class
    The multiscale discriminator in full! This puts together the different subdiscriminator scales.
    Values:
        base_channels: number of channels in first convolutional layer, a scalar
        n_layers: number of downsampling layers in each discriminator, a scalar
        n_discriminators: number of discriminators at different scales, a scalar
    '''
    def __init__(self, base_channels=64, n_layers=3, n_discriminators=3, **kwargs):
        super().__init__(**kwargs)
        self.discriminators = [Discriminator(base_channels=base_channels, n_layers=n_layers) for _ in range(n_discriminators)]
        # Downsampling layer to pass inputs between discriminators at different scales
        self.downsample = AveragePooling2D(3, strides=2, padding="same")

    def call(self, x):
        outputs = []
        for i, discriminator in enumerate(self.discriminators):
            # Downsample input for subsequent discriminators
            if i != 0:
                x = self.downsample(x)
            outputs.append(discriminator(x))
        # Return list of multiscale discriminator outputs
        return outputs
class Encoder(Model):
    '''
    Encoder Class
    ## Instance-level Feature Encoder: Adding controllable diversity
    As you already know, the task of generation has more than one possible realistic output. For example, an object of class `road` could be concrete, cobblestone, dirt, etc. To learn this diversity, the authors introduce an encoder E, which takes the original image as input and outputs a feature map (like the feature extractor from Course 2, Week 1). 
    They apply *instance-wise averaging*, averaging the feature vectors across all occurrences of each instance  (so that every pixel corresponding to the same instance has the same feature vector). They then concatenate this instance-level feature embedding with the semantic label and instance boundary maps as input to the generator.
    What's cool is that the encoder E is trained jointly with G1. One huge backprop! When training G2, E is fed a downsampled image and the corresponding output is upsampled to pass into G2.
    To allow for control over different features (e.g. concrete, cobblestone, and dirt) for inference, the authors first use K-means clustering to cluster all the feature vectors for each object class in the training set. You can think of this as a dictionary, mapping each class label to a set of feature vectors (so K centroids, each representing different clusters of features). 
    Now during inference, you can perform a random lookup from this dictionary for each class (e.g. road) in the semantic label map to generate one type of feature (e.g. dirt). To provide greater control, you can select among different feature types for each class to generate diverse feature types and, as a result, multi-modal outputs from the same input.
    Higher values of K increase diversity and potentially decrease fidelity. You've seen this tradeoff between diversity and fidelity before with the truncation trick, and this is just another way to trade-off between them.

    Values:
        out_channels: number of channels in output feature map, a scalar
        n_classes: the number of object classes, a scalar
        base_channels: number of channels in first convolutional layer, a scalar
        n_layers: number of downsampling layers, a scalar
    '''
    def __init__(self, out_channels, n_classes, base_channels=16, n_layers=4, **kwargs):
        super().__init__(**kwargs)
        self._n_ids = n_classes * IDS_PER_CLASS # All instance ids are smaller than this
        channels = [base_channels * 2 ** i for i in range(n_layers + 1)] # 16, 32, 64, 128, 256
        layers = _InputBlock(base_channels)
        for c in channels[1:]:              # Downsampling layers
            layers += _DownBlock(c)
        for c in reversed(channels[:-1]):   # Upsampling layers
            layers += _UpBlock(c)
        self._network = Sequential(layers + _OutputBlock(out_channels), name="encoder")

    def InstanceMeans(self, x, inst):
        '''
        Averages the feature map over the pixels of each instance.
        Returns the mean features (B * n_ids, out_channels) and the number of pixels (B * n_ids, 1) of every possible instance id, and each pixel's row in them (B, H, W).
        Ids that don't occur in the image have 0 pixels. Most don't, but the table is small (35,000 x 3), and its fixed size is what jax.jit needs.
        '''
        features = self._network(x)
        b, h, w, c = features.shape
        rows = ops.cast(inst[..., 0], "int32") + ops.reshape(ops.arange(b, dtype="int32"), (b, 1, 1)) * self._n_ids # The images of a batch use separate rows
        flat = ops.reshape(rows, (-1,))
        counts = ops.segment_sum(ops.ones((flat.shape[0], 1)), flat, num_segments=b * self._n_ids)
        sums = ops.segment_sum(ops.reshape(features, (-1, c)), flat, num_segments=b * self._n_ids)
        return sums / ops.maximum(counts, 1.), counts, rows

    def call(self, x, inst):
        '''
        x: (B, H, W, 3), inst: (B, H, W, 1). Returns (B, H, W, out_channels): each pixel has the mean features of its instance
        '''
        means, _, rows = self.InstanceMeans(x, inst)
        return ops.take(means, rows, axis=0)

class Loss():
    '''
    Loss Class
    In addition to the architectural and feature-map enhancements, the authors also incorporate a feature matching loss based on the discriminator. Essentially, they output intermediate feature maps at different resolutions from the discriminator and try to minimize the difference between the real and fake image features.
    The authors found this to stabilize training. In this case, this forces the generator to produce natural statistics at multiple scales. This feature-matching loss is similar to StyleGAN's perceptual loss.
    The authors also report minor improvements in performance when adding perceptual loss.

    Implements composite loss for Pix2PixHD
    Values:
        lambda1: weight for feature matching loss, a float
        lambda2: weight for vgg perceptual loss, a float
        norm_weight_to_one: whether to normalize weights to (0, 1], a bool
        vgg_weights: see VGG19Features in utils/VGG19.py
    '''
    TERMS = ("adversarial", "feature_matching", "vgg") # The generator loss is the sum of these weighted terms
    def __init__(self, lambda1=10., lambda2=10., norm_weight_to_one=True, **vgg_args):
        self.vgg = VGG19Features(**vgg_args)
        lambda0 = 1.0
        # Keep ratio of composite loss, but scale down max to 1.0
        scale = max(lambda0, lambda1, lambda2) if norm_weight_to_one else 1.0
        self.lambda0 = lambda0 / scale
        self.lambda1 = lambda1 / scale
        self.lambda2 = lambda2 / scale

    def adv_loss(self, discriminator_preds, is_real):
        '''
        Computes adversarial loss from nested list of fakes outputs from discriminator.
        Mean squared difference between the scores and their target: 1 for real, 0 for fake (LSGAN).
        '''
        target = 1.0 if is_real else 0.0
        return sum(ops.mean(ops.square(preds[-1] - target)) for preds in discriminator_preds)

    def fm_loss(self, real_preds, fake_preds):
        '''
        Computes feature matching loss from nested lists of fake and real outputs from discriminator.
        '''
        return sum(ops.mean(ops.abs(ops.stop_gradient(real) - fake))
                   for real_features, fake_features in zip(real_preds, fake_preds) for real, fake in zip(real_features, fake_features))

    def GeneratorLoss(self, x_real, x_fake, condition, discriminator):
        '''
        condition: label map and boundary map, which the discriminator sees together with the image
        Returns the loss and its weighted terms.
        '''
        fake_preds = discriminator(ops.concatenate((condition, x_fake), axis=-1))
        real_preds = discriminator(ops.concatenate((condition, x_real), axis=-1))
        terms = {
            "adversarial": self.lambda0 * self.adv_loss(fake_preds, True),
            "feature_matching": self.lambda1 * self.fm_loss(real_preds, fake_preds) / len(fake_preds),
            # The notebook swaps x_real and x_fake here. The generator then gets no gradient from this term, because vgg_loss holds its first image fixed.
            "vgg": self.lambda2 * vgg_loss(self.vgg, x_real, x_fake),
        }
        return sum(terms.values()), terms

    def DiscriminatorLoss(self, x_real, x_fake, condition, discriminator):
        real_preds = discriminator(ops.concatenate((condition, x_real), axis=-1))
        fake_preds = discriminator(ops.concatenate((condition, x_fake), axis=-1))
        return 0.5 * (self.adv_loss(real_preds, True) + self.adv_loss(fake_preds, False))

class Pix2PixHD():
    """
    Paper: High-Resolution Image Synthesis and Semantic Manipulation with Conditional GANs (Wang et al., 2018), https://arxiv.org/abs/1711.11585
    Dataset: https://www.cityscapes-dataset.com/
    Trains in two phases, each with its own checkpoint:
        Phase   Image size (default)   Trains                                      Checkpoint
        1       256 x 128              encoder E, global generator G1, 2 D         checkpoints/Pix2PixHD_phase1_256x128.npz
        2       512 x 256              G1 and local enhancer G2, 3 D. E is fixed   checkpoints/Pix2PixHD_phase2_512x256.npz
    Phase 1 trains the generator and the encoder. Phase 2 trains G1 further and leaves the encoder alone.
    The sizes are set by PHASE1_WIDTH or --width. The file names contain the size, so a training at another size starts from scratch without overwriting this one.
    Synthesizes high-resolution images from semantic label maps. Pix2PixHD improves upon Pix2Pix via multiscale architecture, improved adversarial loss, and instance maps.

    Idea from Pix2PixHD                                                Where in GauGAN.py                     The same as Pix2PixHD?
    Several discriminators that look at the image at different sizes   Discriminator, PatchGANDiscriminator   Same idea, but GauGAN adds spectral normalization
    Feature matching loss                                              Loss.fm_loss()                         Yes
    VGG loss                                                           vgg_loss() from utils/VGG19.py         Yes, both files import it
    Weights 1 : 10 : 10 for adversarial, feature matching and VGG      Loss.__init__()                        Yes
    Label map and boundary map as input for the discriminator          PatchGANDiscriminator                  Yes

                                    Pix2PixHD                       Pix2PixHD++ (from the paper)        GauGAN
    Adversarial loss                LSGAN                           Hinge loss                          Hinge loss
    Normalization, activations      Instance normalization          Batch normalization, synchronized   Generator: batch normalization inside SPADE
                                                                    across all GPUs                     Encoder, discriminators: instance normalization
    Normalization, weights          None                            Spectral normalization              Spectral normalization
    Learning rates                  0.0002 for both networks        TTUR: one rate per network          TTUR: generator, encoder 0.0001, discriminators 0.0004
    Batch size                      1                               Large                               8
    Starting weights                Random, standard deviation 0.02 Glorot                              Glorot (Keras' default)
    SPADE layers                    No                              No                                  Yes
    """
    _rgb_channels:int = 3
    _features:int = 3                   # number of channels of the encoder's feature map
    _state_groups = ("generator", "discriminator", "model_state", "g_optimizer", "d_optimizer")
    _train_step = None
    _vgg_step = None
    _inception = None
    _real_features = None
    _state_vars = None
    _encoder = None
    _generator = None
    _discriminator = None
    _g_optimizer = None
    _d_optimizer = None
    def __init__(self, train_path, val_path, output_dir:str = OUTPUT_DIR, checkpoint_dir:str = "checkpoints", classes:int = 35, width:int = PHASE1_WIDTH, base_channels:int = BASE_CHANNELS,
                 batch_size:int = BATCH_SIZE, betas=(0.5, 0.999), decay_after:int = 100, learning_rate:float = 0.0002, n_val_samples:int = 8, **vgg_args):
        self._train_path = train_path   # a folder, or a list of folders, of Cityscapes images + gtFine label and instance maps
        self._val_path = val_path       # scenes to draw at every checkpoint. The model never trains on them
        self._output_dir = output_dir
        self._checkpoint_dir = checkpoint_dir
        self._classes = classes
        if width % 32:
            raise ValueError(f"The width must be a multiple of 32, got {width}: the encoder halves the height (width / 2) four times")
        self._widths = (width, 2 * width) # image width of phase 1 and 2. The local enhancer needs exactly twice phase 1's size
        self._base_channels = base_channels
        self._batch_size = batch_size
        self._betas = betas
        self._decay_after = decay_after # number of epochs with constant learning rate
        self._learning_rate = learning_rate
        self._n_val_samples = n_val_samples
        self._loss = Loss(**vgg_args)
        self._phase = None
        self._centroids = None
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def _Name(self, phase:int) -> str:
        ''' e.g. phase1_256x128: the start of every file name '''
        return f"phase{phase}_{self._widths[phase - 1]}x{self._widths[phase - 1] // 2}"

    def CheckpointPath(self, phase:int, best:bool = False) -> str:
        ''' best: the copy with the lowest FID on the validation scenes, instead of the last checkpoint '''
        return os.path.join(self._checkpoint_dir, f"Pix2PixHD_{self._Name(phase)}{'_best' if best else ''}.npz")

    def BuildModel(self, phase:int):
        '''
        Creates the networks and optimizers of a phase. Phase 2 starts with the encoder and G1 from phase 1's checkpoint.
        '''
        # Free the previous phase's networks and optimizers first: both together wouldn't fit in the GPU memory
        gc.collect()
        self._phase = phase
        w = self._widths[phase - 1]
        h = w // 2
        condition_channels = self._classes + 1 # one-hot label map and boundary map
        self._encoder = Encoder(self._features, self._classes, name="Encoder")
        global_generator = GlobalGenerator(self._rgb_channels, base_channels=self._base_channels, name="GlobalGenerator")
        self._discriminator = MultiscaleDiscriminator(base_channels=self._base_channels, n_discriminators=phase + 1, name="Discriminator")
        # The encoder always works at phase 1's size
        photo, inst = Input((self._widths[0] // 2, self._widths[0], self._rgb_channels), name="photo"), Input((self._widths[0] // 2, self._widths[0], 1), name="instance_map", dtype="int32")
        self._encoder(ops.zeros((1, *photo.shape[1:])), ops.zeros((1, *inst.shape[1:]), dtype="int32"))
        generator_input = Input((h, w, condition_channels + self._features), name="labels_boundaries_features")
        if phase == 1:
            self._generator = global_generator
        else:
            global_generator.g1.build((None, h // 2, w // 2, condition_channels + self._features))
            self._LoadPhase1(global_generator)
            self._generator = LocalEnhancer(global_generator.g1, self._rgb_channels, base_channels=self._base_channels // 2, name="LocalEnhancer")
        discriminator_input = Input((h, w, condition_channels + self._rgb_channels), name="labels_boundaries_image")
        # Running call() on an Input records the layers inside, so that summary() and plot_model() show them
        for name, inputs, outputs in (("Encoder", photo, self._encoder._network(photo)),
                                      (self._generator.name, generator_input, self._generator.call(generator_input)),
                                      ("Discriminator", discriminator_input, self._discriminator.call(discriminator_input))):
            model = Model(inputs, outputs, name=f"{name}_phase{phase}")
            model.summary()
            plot_model(model, to_file=os.path.join(self._output_dir, f"{self._Name(phase)}_{name}.png"), show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=False, show_layer_activations=True)
        self._generator(ops.zeros((1, *generator_input.shape[1:])))         # Creates the weights
        self._discriminator(ops.zeros((1, *discriminator_input.shape[1:])))
        self._loss.vgg(ops.zeros((1, h, w, self._rgb_channels)))
        self._g_optimizer = Adam(learning_rate=self._learning_rate, beta_1=self._betas[0], beta_2=self._betas[1])
        self._d_optimizer = Adam(learning_rate=self._learning_rate, beta_1=self._betas[0], beta_2=self._betas[1])
        # Phase 1 trains the encoder together with the generator. In phase 2 it stays as it is.
        g_vars = self._generator.trainable_variables + (self._encoder.trainable_variables if phase == 1 else [])
        d_vars = self._discriminator.trainable_variables
        state_vars = self._encoder.trainable_variables if phase == 2 else []
        self._g_optimizer.build(g_vars)
        self._d_optimizer.build(d_vars)
        self._state_vars = (g_vars, d_vars, state_vars, self._g_optimizer.variables, self._d_optimizer.variables)
        self._train_step = self._MakeTrainStep()
        self._vgg_step = self._MakeVGGStep()
        self._real_features = None # InceptionV3's features of the validation photos, at this phase's size. See MeasureValidation()

    def _LoadPhase1(self, global_generator):
        path = self.CheckpointPath(1, best=True)
        if not os.path.exists(path): # Trained before the best checkpoint was kept
            path = self.CheckpointPath(1)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Phase 2 starts from phase 1's networks, but {path} doesn't exist. Train phase 1 first.")
        # Phase 1's generator group: G1, its output layers (not used in phase 2), then the encoder
        n_encoder = len(self._encoder.trainable_variables)
        with numpy.load(path) as data:
            meta = json.loads(str(data["meta"]))
            self._CheckConfig(path, meta)
            n = len(meta["paths"]["generator"])
            for i, v in [*enumerate(global_generator.g1.trainable_variables), *enumerate(self._encoder.trainable_variables, start=n - n_encoder)]:
                v.assign(data[f"generator/{i:04d}"])
        print(f"Phase 2 starts with the encoder and G1 from {path}: {meta['epochs_done']} epochs of phase 1")

    def _EncodeFeatures(self, x, inst):
        ''' The encoder's feature map. Phase 2: the encoder gets the image at half size, and its output is enlarged to full size. Nearest neighbour, as in the notebook. '''
        if self._phase == 1:
            return self._encoder(x, inst)
        features = self._encoder(x[:, ::2, ::2], inst[:, ::2, ::2])
        return ops.repeat(ops.repeat(features, 2, axis=1), 2, axis=2)

    def _MakeTrainStep(self):
        '''
        Builds a jitted, stateless JAX training step.
        State is a tuple of arrays: (generator weights with the encoder's in phase 1, discriminator weights, the fixed encoder's weights in phase 2, generator optimizer state, discriminator optimizer state).
        '''
        g_vars, d_vars, state_vars = self._state_vars[:3]
        self._vgg_vars = self._loss.vgg.variables  # frozen: passed in, never updated

        def step(state, vgg_vals, x_real, labels, inst, bounds):
            g_vals, d_vals, state_vals, g_opt_vals, d_opt_vals = state
            condition = ops.concatenate((labels, bounds), axis=-1)

            def g_loss_fn(g_vals):
                with keras.StatelessScope(state_mapping=[*zip(g_vars, g_vals), *zip(d_vars, d_vals), *zip(state_vars, state_vals), *zip(self._vgg_vars, vgg_vals)]):
                    x_fake = self._generator(ops.concatenate((condition, self._EncodeFeatures(x_real, inst)), axis=-1))
                    g_loss, g_terms = self._loss.GeneratorLoss(x_real, x_fake, condition, self._discriminator)
                return g_loss, (x_fake, g_terms)

            def d_loss_fn(d_vals, x_fake):
                with keras.StatelessScope(state_mapping=[*zip(d_vars, d_vals)]):
                    return self._loss.DiscriminatorLoss(x_real, x_fake, condition, self._discriminator)

            (g_loss, (x_fake, g_terms)), g_grads = jax.value_and_grad(g_loss_fn, has_aux=True)(g_vals)
            d_loss, d_grads = jax.value_and_grad(d_loss_fn)(d_vals, x_fake) # x_fake is a plain input here: no gradient flows back into the generator
            # A single invalid number (NaN or infinity) in the losses or gradients would spread to all weights and ruin the training for good.
            # In that case, keep the old weights and optimizer states: the step is skipped.
            # The same goes for a gradient that is far too large, see MAX_GRADIENT.
            largest_grad = ops.max(ops.stack([ops.max(ops.abs(grad)) for grad in (*g_grads, *d_grads)])) # NaN if any gradient is NaN
            ok = ops.isfinite(g_loss) & ops.isfinite(d_loss) & (largest_grad <= MAX_GRADIENT) # NaN <= MAX_GRADIENT is False
            keep_if_bad = lambda new, old: [ops.where(ok, n, o) for n, o in zip(new, old)]
            new_g_vals, new_g_opt_vals = self._g_optimizer.stateless_apply(g_opt_vals, g_grads, g_vals)
            new_d_vals, new_d_opt_vals = self._d_optimizer.stateless_apply(d_opt_vals, d_grads, d_vals)
            state = (keep_if_bad(new_g_vals, g_vals), keep_if_bad(new_d_vals, d_vals), state_vals, keep_if_bad(new_g_opt_vals, g_opt_vals), keep_if_bad(new_d_opt_vals, d_opt_vals))
            return state, {"generator": g_loss, "discriminator": d_loss, **g_terms}, x_fake, ok, largest_grad

        return jax.jit(step, donate_argnums=0)

    def _MakeVGGStep(self):
        ''' Builds the jitted function that MeasureValidation() uses for one scene. It returns the VGG loss and the generated image. '''
        variables = self._VGGVariables()
        def step(values, x_real, labels, inst, bounds):
            with keras.StatelessScope(state_mapping=[*zip(variables, values)]):
                x_fake = self._generator(ops.concatenate((labels, bounds, self._EncodeFeatures(x_real, inst)), axis=-1))
                return self._loss.lambda2 * vgg_loss(self._loss.vgg, x_real, x_fake), x_fake
        return jax.jit(step)

    def _VGGVariables(self):
        return self._generator.variables + self._encoder.variables + self._loss.vgg.variables

    def MeasureValidation(self):
        '''
        Returns the mean VGG loss and the FID of all the validation scenes. Nothing is trained: no weights change.
        Each image is generated with its photo's own features, as in the training.
        VGG loss: has the same weight as in the training, so it compares directly with the VGG loss of the training scenes.
        FID: how far the generated images are from the real photos of the same scenes, lower is better. It chooses the best checkpoint, because the VGG loss turned out to be a poor guide:
             in phase 2 it rose from 0.740 (epoch 4) to 0.796 (epoch 30), while the images got better and CompareGANs' FID fell from 62 to 58.
        Compare this FID only with the other epochs of the same phase, not with CompareGANs, which uses random styles and shrinks phase 2's images to phase 1's size.
        '''
        self._inception = self._inception or InceptionFeatures()
        dataset = self._Dataset(self._val_path, 1, shuffle=False)
        values = [v.value for v in self._VGGVariables()]
        losses, real, fake = [], [], []
        for scene in self._Batches(dataset):
            loss, x_fake = self._vgg_step(values, *scene)
            losses.append(float(loss))
            fake.append(self._inception(x_fake))
            if self._real_features is None:
                real.append(self._inception(scene[0]))
        if self._real_features is None:
            self._real_features = numpy.concatenate(real) # They never change, so once per start is enough
        return sum(losses) / len(losses), FrechetInceptionDistance(numpy.concatenate(fake), self._real_features)

    def _GetState(self):
        return tuple([v.value for v in group] for group in self._state_vars)

    def _SetState(self, state):
        ''' Writes the training state back into the Keras variables (models and optimizers). '''
        if any(getattr(value, "is_deleted", lambda: False)() for values in state for value in values):
            # A training step failed after its inputs were donated: keep the variables as they were at the epoch start
            print("Training step failed: the model keeps its weights from the start of this epoch")
            return
        for group, values in zip(self._state_vars, state):
            for v, value in zip(group, values):
                v.assign(value)

    def _Config(self):
        return {"classes": self._classes, "widths": list(self._widths), "base_channels": self._base_channels, "features": self._features}

    def _CheckConfig(self, path, meta):
        if meta["config"] != self._Config():
            raise ValueError(f"{path} was saved with a different configuration:\n  checkpoint: {meta['config']}\n  current:    {self._Config()}\n"
                             "Delete or move the checkpoint, or run with -r to train from scratch.")

    def SaveCheckpoint(self, epochs_done:int, cur_step:int, history):
        '''
        Saves the full training state: weights, both optimizers' state, the number of finished epochs and the loss history.
        The file is written next to the old one and then renamed, so a crash while saving never corrupts the last checkpoint.
        '''
        path = self.CheckpointPath(self._phase)
        if not all(numpy.isfinite(numpy.asarray(v.value)).all() for group in self._state_vars for v in group):
            raise RuntimeError(f"The weights contain invalid numbers (NaN). They are not saved, so {path} stays as it is. Run again to continue from there.")
        arrays = {f"{name}/{i:04d}": numpy.asarray(v.value) for name, group in zip(self._state_groups, self._state_vars) for i, v in enumerate(group)}
        arrays["meta"] = numpy.array(json.dumps({"epochs_done": epochs_done, "cur_step": cur_step, "history": history, "config": self._Config(),
                                                 "paths": {name: [v.path for v in group] for name, group in zip(self._state_groups, self._state_vars)}}))
        os.makedirs(self._checkpoint_dir, exist_ok=True)
        with open(path + ".tmp", "wb") as file:
            numpy.savez(file, **arrays)
            file.flush()
            os.fsync(file.fileno()) # On the disk before the rename, so that a computer crash can't leave an empty file behind
        os.replace(path + ".tmp", path)
        tqdm.write(f"Saved checkpoint after {epochs_done} epochs to {path}")

    def LoadCheckpoint(self, best:bool = False):
        ''' best: see CheckpointPath(). Restores the training state saved by SaveCheckpoint. Call after BuildModel(). Returns (epochs_done, cur_step, history). '''
        path = self.CheckpointPath(self._phase, best)
        with numpy.load(path) as data:
            meta = json.loads(str(data["meta"]))
            self._CheckConfig(path, meta)
            for name, group in zip(self._state_groups, self._state_vars):
                if len(meta["paths"][name]) != len(group):
                    raise ValueError(f"{path}: {name} has {len(meta['paths'][name])} variables, the model has {len(group)}. Run with -r to train from scratch.")
                for i, v in enumerate(group):
                    v.assign(data[f"{name}/{i:04d}"])
        print(f"Loaded {path}: {meta['epochs_done']} epochs done")
        return meta["epochs_done"], meta["cur_step"], meta["history"]

    def EpochsDone(self, phase:int) -> int:
        ''' Reads only the checkpoint's small metadata entry '''
        if not os.path.exists(self.CheckpointPath(phase)):
            return 0
        with numpy.load(self.CheckpointPath(phase)) as data:
            return json.loads(str(data["meta"]))["epochs_done"]

    def _Dataset(self, path, batch_size, shuffle, flip:bool = False):
        ''' flip: mirror each scene left-right with probability 0.5, every time it is loaded '''
        return Pix2PixCityscapeDataGenerator(path, target_width=self._widths[self._phase - 1], n_classes=self._classes, batch_size=batch_size, shuffle=shuffle, flip=flip)

    def _Batches(self, dataset, workers:int = 4):
        '''
        Yields the batches in order, loading the next ones in the background. The GPU would otherwise wait while the three 2048 x 1024 PNG files of the next scene are read and shrunk.
        '''
        with ThreadPoolExecutor(workers) as pool:
            pending = deque()
            try:
                for i in range(len(dataset)):
                    pending.append(pool.submit(dataset.__getitem__, i))
                    if len(pending) > 2 * workers:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()
            finally:
                for future in pending: # Training stopped early
                    future.cancel()

    def _LearningRate(self, epoch:int, epochs:int) -> float:
        """
        Constant for decay_after epochs, then falls linearly to 0 at the last epoch.
        Example with --epochs 200:

        epoch in the code	Part done	    Learning rate
        0 to 99	            –	            0.0002 (constant)
        100	                0 / 100 = 0	    0.0002 * 1 = 0.0002
        150	                50 / 100 = 0.5	0.0002 * 0.5 = 0.0001
        199 (the last)	    99 / 100 = 0.99	0.0002 * 0.01 = 0.000002

        It would only reach 0 at epoch 200, and only get negative after that. The loop stops at 199, so neither happens.
        """
        if epoch < self._decay_after or epochs <= self._decay_after:
            return self._learning_rate
        return self._learning_rate * (1 - (epoch - self._decay_after) / (epochs - self._decay_after))

    def Train(self, epochs:int, display_step:int = 500, checkpoint_every:int = 5, resume:bool = True):
        '''
        Trains the phase chosen with BuildModel() for `epochs` epochs in total. Saves a checkpoint every `checkpoint_every` epochs, after the last epoch, and on Ctrl+C.
        resume: continue from the phase's checkpoint if it exists, else start from scratch.
        '''
        names = ("generator", "discriminator", *Loss.TERMS)
        start_epoch, cur_step, history = 0, 0, {name: [] for name in names} # history: means per epoch
        if resume and os.path.exists(self.CheckpointPath(self._phase)):
            start_epoch, cur_step, history = self.LoadCheckpoint()
        val_epochs, val_vgg = history.setdefault("val_epochs", []), history.setdefault("val_vgg", []) # MeasureValidation's results, one per checkpoint
        fid_epochs, val_fid = history.setdefault("fid_epochs", []), history.setdefault("val_fid", []) # Separate epochs: older checkpoints have no FID
        dataset = self._Dataset(self._train_path, self._batch_size, shuffle=True, flip=True) # Mirrored scenes make it harder to memorize the photos
        writer = Writer(f"logs/Pix2PixHD_{self._Name(self._phase)}/{datetime.now().strftime('%Y-%m-%d-%H%M%S')}") # tensorboard --logdir logs
        vgg_vals = [v.value for v in self._vgg_vars]
        # 2 progress bars, one below the other: position 0 for the epochs, position 1 for the batches of the current epoch
        for epoch in tqdm(range(start_epoch, epochs), initial=start_epoch, total=epochs, position=0, colour="green", desc=f"Phase {self._phase}, epochs"):
            start = time.time()
            learning_rate = self._LearningRate(epoch, epochs)
            self._g_optimizer.learning_rate = self._d_optimizer.learning_rate = learning_rate
            state = self._GetState() # the learning rate is part of the optimizer state
            sums, epoch_start_step, interrupted = dict.fromkeys(names, 0.0), cur_step, False
            skipped, skipped_in_a_row, epoch_largest_grad = 0, 0, 0.0
            try:
                # leave=False removes the batch bar when its epoch is finished
                progress = tqdm(self._Batches(dataset), total=len(dataset), position=1, leave=False, colour="cyan", desc=f"Epoch {epoch + 1}, batches")
                for x_real, labels, inst, bounds in progress:
                    state, losses, x_fake, ok, largest_grad = self._train_step(state, vgg_vals, x_real, labels, inst, bounds)
                    if not ok:
                        skipped, skipped_in_a_row = skipped + 1, skipped_in_a_row + 1
                        bad_losses = [name for name, value in losses.items() if not numpy.isfinite(value)]
                        tqdm.write(f"Step {cur_step + skipped}: " + (f"invalid numbers (NaN) in the losses {', '.join(bad_losses)}" if bad_losses else f"largest gradient {float(largest_grad):.3g}, allowed {MAX_GRADIENT:g}") + ", step skipped")
                        if skipped_in_a_row == MAX_SKIPPED_STEPS:
                            # Damaged weights: they went bad in the GPU memory or during an update. None damaged: the calculation itself goes wrong
                            damaged = [v.path for group, values in zip(self._state_vars, state) for v, value in zip(group, values) if not numpy.isfinite(numpy.asarray(value)).all()]
                            tqdm.write(f"Weights and optimizer values with invalid numbers: {len(damaged)} {damaged[:5]}")
                            raise RuntimeError(f"{MAX_SKIPPED_STEPS} invalid steps in a row: the weights or the GPU are broken. Nothing was saved. Check 'sudo dmesg | grep -i xid', then run again to continue from the last checkpoint.")
                        continue
                    skipped_in_a_row = 0
                    epoch_largest_grad = max(epoch_largest_grad, float(largest_grad))
                    losses = {name: float(value) for name, value in losses.items()}
                    for name in names:
                        sums[name] += losses[name]
                    cur_step += 1
                    if cur_step % display_step == 0:
                        progress.set_postfix({name: f"{losses[name]:.3f}" for name in ("generator", "discriminator")})
                        for name in names:
                            writer.add_scalar(f"step/{name}", losses[name], cur_step)
                        # The latest training image: generated on top, real below. Overwritten each time
                        self._SaveGrid([[self._ToUint8(x_fake[:1])[0]], [self._ToUint8(x_real[:1])[0]]], f"{self._Name(self._phase)}_latest.png", quiet=True)
            except KeyboardInterrupt:
                interrupted = True
            finally:
                self._SetState(state)  # keep the trained weights, also if training is interrupted
            if interrupted:
                # Keep the weights trained so far; the unfinished epoch is run again in full on resume
                self.SaveCheckpoint(epoch, epoch_start_step, history)
                tqdm.write(f"Interrupted during epoch {epoch + 1}. Run again to resume.")
                raise KeyboardInterrupt
            dataset.on_epoch_end() # reshuffle for the next epoch
            for name in names:
                history[name].append(sums[name] / (len(dataset) - skipped))
                writer.add_scalar(f"epoch/{name}", history[name][-1], epoch + 1)
            writer.add_scalar("epoch/learning_rate", learning_rate, epoch + 1)
            writer.flush()
            tqdm.write(f"Phase {self._phase}, epoch {epoch + 1}: {time.time() - start:.0f}s, " + ", ".join(f"{name} {history[name][-1]:.3f}" for name in names) + f", largest gradient {epoch_largest_grad:.3g}, {skipped} steps skipped")
            if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == epochs:
                try:
                    vgg, fid = self.MeasureValidation()
                    val_vgg.append(vgg)
                    val_epochs.append(epoch + 1)
                    val_fid.append(fid)
                    fid_epochs.append(epoch + 1)
                    writer.add_scalar("epoch/val_vgg", vgg, epoch + 1)
                    writer.add_scalar("epoch/val_fid", fid, epoch + 1)
                except KeyboardInterrupt:
                    interrupted = True # Skip the measurement, but still save the finished epoch
                except Exception as e:
                    tqdm.write(f"  validation measurement failed, saving the checkpoint without it: {e}")
                self.SaveCheckpoint(epoch + 1, cur_step, history)
                if interrupted:
                    tqdm.write(f"Interrupted after epoch {epoch + 1}. Run again to resume.")
                    writer.close()
                    raise KeyboardInterrupt
                measured = val_epochs[-1:] == [epoch + 1]
                if measured:
                    tqdm.write(f"VGG loss: training scenes {history['vgg'][-1]:.4f}, validation scenes {val_vgg[-1]:.4f}. FID: {val_fid[-1]:.1f}")
                if measured and val_fid[-1] <= min(val_fid):
                    # Copy, then rename: a crash while copying never corrupts the previous best checkpoint
                    best_path = self.CheckpointPath(self._phase, best=True)
                    shutil.copyfile(self.CheckpointPath(self._phase), best_path + ".tmp")
                    os.replace(best_path + ".tmp", best_path)
                    tqdm.write(f"Lowest validation FID so far: {val_fid[-1]:.1f} at epoch {epoch + 1}. Also saved to {best_path}")
                with tqdm.external_write_mode(): # These use print(). It hides the progress bars meanwhile, so that they don't get mixed up with the text
                    self.PlotHistory(history)
                    self.SampleValidation(f"{self._Name(self._phase)}_epoch{epoch + 1:03d}.png")
        writer.close()
        return history

    def PlotHistory(self, history):
        ''' The VGG panel compares the scenes at the checkpoints, the only epochs in which the validation scenes are measured '''
        epochs = history.get("val_epochs", [])
        PlotGANPanels(f"Pix2PixHD, phase {self._phase}", history["generator"], history["discriminator"], {name: history[name] for name in Loss.TERMS},
                      to_file=os.path.join(self._output_dir, f"{self._Name(self._phase)}_history.png"),
                      vgg_history={"epochs": epochs, "train": [history["vgg"][epoch - 1] for epoch in epochs], "val": history.get("val_vgg", [])})

    def _ToUint8(self, images):
        return numpy.clip((numpy.asarray(images) + 1) * 127.5 + 0.5, 0, 255).astype(numpy.uint8)

    def _SaveGrid(self, rows, file_name:str, gap:int = 4, quiet:bool = False):
        ''' rows: a list of rows, each a list of uint8 images (H, W, 3) of the same size '''
        h, w = rows[0][0].shape[:2]
        grid = numpy.full((len(rows) * (h + gap) - gap, len(rows[0]) * (w + gap) - gap, 3), 255, numpy.uint8)
        for r, row in enumerate(rows):
            for c, image in enumerate(row):
                grid[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = image
        path = os.path.join(self._output_dir, file_name)
        PILImage.fromarray(grid).save(path)
        if not quiet:
            print(f"Saved {path}")

    def SampleValidation(self, file_name:str, n:int = None):
        '''
        Draws the first n validation scenes, one row each. The scenes are the same at every call, so images saved at different checkpoints compare directly.
        Columns: the photo | its label map | generated with the photo's own features | after Inference() also: generated from the label map alone, twice, with randomly chosen cluster features
        '''
        n = n or self._n_val_samples
        dataset = self._Dataset(self._val_path, 1, shuffle=False)
        rows = []
        for i in range(min(n, len(dataset))):
            x, labels, inst, bounds = dataset[i]
            features = [self._EncodeFeatures(x, inst)] + ([self._SampleFeatures(inst) for _ in range(2)] if self._centroids else [])
            fakes = [self._generator(ops.concatenate((labels, bounds, f), axis=-1)) for f in features]
            rows.append([self._ToUint8(x)[0], ColouriseLabels(labels)[0]] + [self._ToUint8(fake)[0] for fake in fakes])
        self._SaveGrid(rows, file_name)

    def ClusterFeatures(self, k:int = 10):
        '''
        ## Inference with Pix2PixHD
        Recall that in inference time, the encoder feature maps from training are saved and clustered with K-means by object class.
        Collects the encoder's mean features of every instance in the training set, and finds up to k typical feature vectors (centroids) per class.
        Sends all 2,975 training photos through the trained encoder, collects the style of every larger object (3 numbers each), and groups them into up to k typical styles per class.
        The styles aren't saved in the checkpoint, so each script works them out again when it needs them.
        This isn't training: no weights change. It only looks at what the encoder has already learned. 
        Every retrain of the model will change the encoder and the styles with it, so it makes sense to work them out again each time.

        The style of one object is described by 3 (self._features) numbers, each between -1 and 1. For example, a car might have the style (0.62, -0.31, 0.08).
        Where they come from:
        1. The encoder looks at the photo and gives every pixel 3 numbers.
        2. For each object, these are averaged over all of its pixels. So a car covering 2,000 pixels ends up with just 3 numbers.        

        Photo             →  encoder  →  (128, 256, 3)   3 numbers per pixel
        Pixels of car 1   →  average  →  ( 0.62, -0.31,  0.08)
        Pixels of car 2   →  average  →  (-0.45,  0.12,  0.70)
        Pixels of the road →  average  →  ( 0.10,  0.05, -0.22) (The values are fictitious.)

        How the generator uses them: every pixel of car 1 gets the same 3 numbers as extra input, next to the label map and the boundary map. 
        Different numbers give a car that looks different, for example white instead of black.

        Increasing self._features will increase the details of each style. However, unless k is increased, with more details, 
        real object differ from each other in more ways and the rows would then be less representative of the varieties of real objects less well.
        You could make up for that with more rows.
        '''
        dataset = self._Dataset(self._train_path, 1, shuffle=False)
        step = 1 if self._phase == 1 else 2 # The encoder always works at phase 1's size
        encoder_vars = self._encoder.trainable_variables
        def means(vals, x, inst):
            with keras.StatelessScope(state_mapping=[*zip(encoder_vars, vals)]):
                return self._encoder.InstanceMeans(x, inst)[:2]
        means = jax.jit(means)
        vals = [v.value for v in encoder_vars]
        features = {}
        for x, _, inst, _ in tqdm(self._Batches(dataset), total=len(dataset), desc="Encoding the training images"):
            feature, counts = means(vals, x[:, ::step, ::step], inst[:, ::step, ::step])
            feature, counts = numpy.asarray(feature), numpy.asarray(counts)[:, 0]
            # Thresholding by 0.5 isn't mentioned in the paper, but is present in the official code repository, probably so that only frequent features are clustered.
            # The rate is 32 * the instance's share of the image, so instances smaller than 1/64 of the image are left out.
            rate_per_block = 32 * counts / counts.sum()
            for i in numpy.flatnonzero(rate_per_block > 0.5):
                features.setdefault(self._ClassOf(i), []).append(feature[i])
        self._centroids = {label: KMeans(n_clusters=min(len(numpy.unique(f, axis=0)), k), random_state=0).fit(numpy.stack(f)).cluster_centers_ for label, f in features.items()}
        # For each class, it shows how many typical styles were found, 10 at most:
        print("Clusters per class: " + ", ".join(f"{label}: {len(c)}" for label, c in sorted(self._centroids.items())))

    def _ClassOf(self, instance_id) -> int:
        return int(instance_id) if instance_id < IDS_PER_CLASS else int(instance_id) // IDS_PER_CLASS

    def _SampleFeatures(self, inst):
        ''' A feature map made from the clusters instead of a photo: every instance gets a random centroid of its class. Classes without centroids get 0. '''
        inst = numpy.asarray(inst)[..., 0]
        features = numpy.zeros((*inst.shape, self._features), numpy.float32)
        for i in numpy.unique(inst):
            centroids = self._centroids.get(self._ClassOf(i))
            if centroids is not None:
                features[inst == i] = centroids[rng.integers(len(centroids))]
        return features

    def Inference(self, n:int = None):
        ''' Generates images of validation scenes from their label maps alone. '''
        self.ClusterFeatures()
        self.SampleValidation(f"{self._Name(self._phase)}_inference.png", n)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Pix2PixHD on Cityscapes: phase 1, then phase 2. Run it again to resume from the last checkpoint.")
    parser.add_argument("--phase", type=int, choices=(1, 2), help="train only this phase (default: phase 1, then phase 2)")
    parser.add_argument("--epochs", type=int, default=200, help="total number of epochs to train per phase (default 200); rerun with a larger number to continue")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="save a checkpoint every N epochs (default 5)")
    parser.add_argument("--width", type=int, default=PHASE1_WIDTH, help=f"image width of phase 1, a multiple of 32 (default {PHASE1_WIDTH}). Phase 2's images are twice as large")
    parser.add_argument("-r", "--retrain", action="store_true", help="train from scratch, ignoring the checkpoints")
    parser.add_argument("--sample", type=int, nargs="?", const=8, metavar="N", help="only draw N validation scenes (default 8) with the checkpoint's weights, then exit")
    parser.add_argument("--best", action="store_true", help="with --sample: use the checkpoint with the lowest FID on the validation scenes instead of the last one")
    args = parser.parse_args()
    InitializeGPU()
    # Training split only: the test split's gtFine label maps are placeholders
    train_dirs = ["data/CityScapes/leftImg8bit/train", "data/CityScapes/gtFine/train"]
    val_dirs = ["data/CityScapes/leftImg8bit/val", "data/CityScapes/gtFine/val"]
    pix2pix = Pix2PixHD(train_dirs, val_dirs, width=args.width)
    phases = [args.phase] if args.phase else [1, 2]
    if args.sample:
        phases = [phase for phase in phases if pix2pix.EpochsDone(phase)]
        if not phases:
            raise SystemExit("--sample needs a trained checkpoint, but there is none")
        pix2pix.BuildModel(phases[-1])
        pix2pix.LoadCheckpoint(args.best)
        pix2pix.Inference(args.sample)
        raise SystemExit
    for phase in phases:
        if args.retrain or pix2pix.EpochsDone(phase) < args.epochs:
            pix2pix.BuildModel(phase)
            pix2pix.Train(args.epochs, checkpoint_every=args.checkpoint_every, resume=not args.retrain)
            pix2pix.Inference()
        else:
            print(f"Phase {phase} is already trained for {pix2pix.EpochsDone(phase)} epochs")
