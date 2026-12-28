import os
# StyleGAN runs on Keras 3. The backend must be chosen before anything imports keras.
os.environ.setdefault("KERAS_BACKEND", "jax")
import keras, numpy
from keras import ops
from keras.models import Model, Sequential
from keras.layers import Input, Conv2D, LeakyReLU, Layer, Dense, GroupNormalization, UpSampling2D
from keras.utils import plot_model
from scipy.stats import truncnorm
from utils.Image import show_tensor_images
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
# https://jonathan-hui.medium.com/gan-how-to-measure-gan-performance-64b988c47732
# https://jonathan-hui.medium.com/gan-stylegan-stylegan2-479bdf256299
def get_truncated_noise(n_samples, z_dim, truncation):
    '''
    Function for creating truncated noise vectors: Given the dimensions (n_samples, z_dim) and truncation value, creates a tensor of that shape filled with random
    numbers from the truncated normal distribution.
    This is done after the model is trained and when you are sampling beautiful outputs. The truncation trick resamples the noise vector z from a truncated normal distribution 
    which allows you to tune the generator's fidelity/diversity. The truncation value is at least 0, where 1 means there is little truncation (high diversity) and 0 means 
    the distribution is all truncated except for the mean (high quality/fidelity). This trick is not exclusive to StyleGAN.
    
    Parameters:
        n_samples: the number of samples to generate, a scalar
        z_dim: the dimension of the noise vector, a scalar
        truncation: the truncation value, a non-negative scalar
    '''
    truncated_noise = truncnorm.rvs(-truncation, truncation, size=(n_samples, z_dim)).astype("float32")
    #print(f"truncated_noise: {truncated_noise.shape}")
    return truncated_noise

class MappingLayers(Layer):
    '''
    Mapping Layers Class
    The mapping network. It takes the noise vector, z, and maps it to an intermediate noise vector, w. This makes it so z can be represented in a more disentangled space which makes the features easier to control later.
    The mapping network in StyleGAN is composed of 8 layers, but this class will use a neural network with 3 layers. This is to save time training later.
    Values:
        z_dim: the dimension of the noise vector, a scalar
        hidden_dim: the inner dimension, a scalar
        w_dim: the dimension of the intermediate noise vector, a scalar
    '''
    _z_dim: int = None
    _w_dim: int = None
    _hidden_dim: int = None
    _noise_mapping = None
    def __init__(self, z_dim:int, hidden_dim:int, w_dim:int):
        # Input shape (n_samples, z_dim) and outputs (n_samples, w_dim)
        # with a hidden layer with hidden_dim neurons
        super().__init__()
        self._z_dim = z_dim
        self._w_dim = w_dim
        self._hidden_dim = hidden_dim
        self._noise_mapping = Sequential([
            Input(shape=(self._z_dim,)),
            Dense(self._hidden_dim, activation="relu"),
            Dense(self._hidden_dim, activation="relu"),
            Dense(self._w_dim),
        ])
    def call(self, noise):
        return self._noise_mapping(noise)

class InjectNoise(Layer):
    '''
    Inject Noise Class
    The random noise injection that occurs before every AdaIN block. It creates a noise tensor that is the same size as the current feature map (image).
    The noise tensor is not entirely random; it is initialized as one random channel that is then multiplied by learned weights for each channel in the image. For example, imagine an image has 512 channels and its height and width are (4 x 4). You would first create a random (4 x 4) noise matrix with one channel. 
    Then, the model would create 512 values—one for each channel. Next, you multiply the (4 x 4) matrix by each one of these values. This creates a "random" tensor of 512 channels and (4 x 4) pixels, the same dimensions as the image. Finally, you add this noise tensor to the image. This introduces uncorrelated noise and is meant to increase the diversity in the image.
    New starting weights are generated for every new layer, or generator, where this class is used. Within a layer, every following time the noise injection is called, you take another step with the optimizer and the weights that you use for each channel are optimized (i.e. learned).

    Values:
        channels: the number of channels the image has, a scalar
    '''
    _weights = None
    _channels:int = None
    def __init__(self, channels:int):
        super().__init__()
        self._channels = channels
        # A trainable weight per channel, initiated from a random normal distribution
        self._weights = self.add_weight(name="NoiseWeights", shape=(1, 1, 1, self._channels), initializer=keras.initializers.RandomNormal(mean=0., stddev=1.), trainable=True)
        self._seed = keras.random.SeedGenerator() # New noise for every call
    def call(self, image):
        '''
        Inject Noise Class
        Values:
            channels: the number of channels the image has, a scalar
        Function for completing a forward pass of InjectNoise: Given an image, 
        returns the image with random noise added.
        Parameters:
            image: the feature map of shape (n_samples, width, height, channels)
        '''
        # Set the appropriate shape for the noise!
        # You would first create a random (4 x 4) noise matrix with one channel.
        noise = keras.random.normal(shape=(ops.shape(image)[0], image.shape[1], image.shape[2], 1), seed=self._seed)
        #print(f"image: {image.shape}, weight: {self._weights.shape}, noise: {noise.shape}")
        return image + self._weights * noise
    
    def GetNoiseWeights(self):
        return self._weights
    
    def SetNoiseWeights(self, weights):
        self._weights.assign(weights)
        return self._weights

class AdaIN(Layer):
    '''
    AdaIN Class
    To increase control over the image, you inject w — the intermediate noise vector — multiple times throughout StyleGAN. 
    This is done by transforming it into a set of style parameters and introducing the style to the image through AdaIN. 
    Given an image x[i] and the intermediate vector w, AdaIN takes the instance normalization of the image and multiplies it by the style scale y_s and adds the style bias y_b. You need to calculate the learnable style scale and bias by using linear mappings from w.

    Values:
        channels: the number of channels the image has, a scalar
        w_dim: the dimension of the intermediate noise vector, a scalar
    '''
    _channels:int = None
    _w_dim:int = None
    _instance_norm = None
    style_scale_transform: Dense = None
    style_shift_transform: Dense = None
    def __init__(self, channels: int, w_dim: int):
        super().__init__()
        self._channels = channels
        self._w_dim = w_dim
        # Normalize the input per-dimension
        # self._instance_norm = BatchNormalization(axis=1) # axis 'channels'
        # Option 1: Using GroupNormalization to mimic InstanceNormalization
        # For InstanceNormalization, groups are typically set to the number of channels.
        self._instance_norm = GroupNormalization(
            groups=self._channels, # Set groups to the number of channels for Instance Normalization effect
            axis=-1, # channels-last format
            epsilon=1e-5,
            center=False, # No trainable shift and scale of its own: both come from w only, as in the notebook's InstanceNorm2d
            scale=False,
        )
        # You want to map w to a set of style weights per channel.
        # Replace the Nones with the correct dimensions - keep in mind that 
        # both linear maps transform a w vector into style weights 
        # corresponding to the number of image channels.
        self.style_scale_transform = Dense(channels) # dimensionality of the output space.
        self.style_shift_transform = Dense(channels)
    def call(self, image, w):
        '''
        Function for completing a forward pass of AdaIN: Given an image and intermediate noise vector w, 
        returns the normalized image that has been scaled and shifted by the style.
        Parameters:
            image: the feature map of shape (n_samples, width, height, channels)
            w: the intermediate noise vector
        '''
        normalized_image = self._instance_norm(image)
        style_scale = self.style_scale_transform(w)[:, None, None, :]
        style_shift = self.style_shift_transform(w)[:, None, None, :]
        #print(f"image: {image.shape} {ops.mean(image)}, normalized_image: {normalized_image.shape} {ops.mean(normalized_image)}, style_scale: {style_scale.shape} {ops.mean(style_scale)}, style_shift: {style_shift.shape} {ops.mean(style_shift)}")
        # Calculate the transformed image
        return style_scale * normalized_image + style_shift
    
class MicroStyleGANGeneratorBlock(Layer):
    '''
    Micro StyleGAN Generator Block Class
    Values:
        in_chan: the number of channels in the input, a scalar
        out_chan: the number of channels wanted in the output, a scalar
        w_dim: the dimension of the intermediate noise vector, a scalar
        kernel_size: the size of the convolving kernel
        factor: how many times larger the upsampling makes the image, a scalar. 2 turns 4 x 4 into 8 x 8.
                It isn't the size to reach, as starting_size is in the PyTorch notebook.
        use_upsample: whether to upsample at all
    '''
    _in_chan: int = None
    _out_chan: int = None
    _w_dim: int = None
    _kernel_size: int = None
    _factor: int = None
    _use_upsample: bool = None
    upsample: UpSampling2D = None
    conv: Conv2D = None
    inject_noise: InjectNoise = None
    adain : AdaIN = None
    activation: LeakyReLU = None
    def __init__(self, in_chan:int, out_chan:int, w_dim:int, kernel_size:int, factor:int, use_upsample:bool=True):
        super().__init__()
        self._in_chan = in_chan
        self._out_chan = out_chan
        self._w_dim = w_dim
        self._kernel_size = kernel_size
        self._factor = factor
        self._use_upsample = use_upsample
        # Replace the Nones in order to:
        # 1. Upsample by factor, bilinearly (https://keras.io/api/layers/reshaping_layers/up_sampling2d/)
        # 2. Create a kernel_size convolution which takes in 
        #    an image with in_chan and outputs one with out_chan (https://keras.io/api/layers/convolution_layers/convolution2d/)
        # 3. Create an object to inject noise
        # 4. Create an AdaIN object
        # 5. Create a LeakyReLU activation with slope 0.2
        if self._use_upsample:
            self.upsample = UpSampling2D(factor, interpolation='bilinear') # size: The upsampling factors for rows and columns.
        # The thin coloured lines around some images, clearest in column 3, are normal too. The convolutions fill the area outside the image with zeros (padding="same"), so the pixels at the edge come out differently.
        # In an untrained network nothing corrects that.    
        self.conv = Conv2D(out_chan, kernel_size, padding="same")
        self.inject_noise = InjectNoise(out_chan)
        self.adain = AdaIN(out_chan, w_dim)
        self.activation = LeakyReLU(0.2)

    def call(self, x, w):
        '''
        Function for completing a forward pass of MicroStyleGANGeneratorBlock: Given an x and w, 
        computes a StyleGAN generator block.
        Parameters:
            x: the input into the generator, feature map of shape (n_samples, width, height, channels)
            w: the intermediate noise vector
        '''
        if self._use_upsample:
            x = self.upsample(x)
        x = self.conv(x)
        x = self.inject_noise(x)
        x = self.adain(x, w)
        x = self.activation(x)
        return x

class MicroStyleGANGenerator(Model):
    '''
    Micro StyleGAN Generator Class.
    StyleGAN starts with a constant 4 x 4 (x 512 channel) tensor which is put through an iteration of the generator without upsampling. 
    The output is some noise that can then be transformed into a blurry 4 x 4 image. This is where the progressive growing process begins. 
    The 4 x 4 noise can be further passed through a generator block with upsampling to produce an 8 x 8 output. However, this will be done gradually.
    You will simulate progressive growing from an 8 x 8 image to a 16 x 16 image. Instead of simply passing it to the generator block with upsampling, 
    StyleGAN gradually trains the generator to the new size by mixing in an image that was only upsampled. 
    By mixing an upsampled 8 x 8 image (which is 16 x 16) with increasingly more of the 16 x 16 generator output, the generator is more stable as it progressively trains. 
    As such, you will do two separate operations with the 8 x 8 noise:
    1.   Pass it into the next generator block to create an output noise, that you will then transform to an image.
    2.   Transform it into an image and then upsample it to be 16 x 16.
    You will now have two images that are both double the resolution of the 8 x 8 noise. Then, using an alpha term, you combine the higher resolution images obtained from (1) and (2). 
    You would then pass this into the discriminator and use the feedback to update the weights of your generator. The key here is that the alpha term is gradually increased until eventually, only the image from (1), the generator, is used. 
    That is your final image or you could continue this process to make a 32 x 32 image or 64 x 64, 128 x 128, etc. 
    This micro model you will implement will visualize what the model outputs at a particular stage of training, for a specific value of alpha. 
    However to reiterate, in practice, StyleGAN will slowly phase out the upsampled image by increasing the alpha parameter over many training steps, doing this process repeatedly with larger and larger alpha values until it is 1—at this point, 
    the combined image is solely comprised of the image from the generator block. This method of gradually training the generator increases the stability and fidelity of the model.

    In StyleGAN_images.png, look down any column: the picture should go from smooth and blurry at the top to grainy at the bottom, with some of the same colours carrying through. 
    The patterns differ on every run.

    Where the output pictures come from:
    No photos are involved. The generator makes every picture from random numbers. Each column starts from its own list of 128 random numbers and goes through these steps:
    1. The generator turns the numbers into an 8x8 grid with 256 values per cell.
    2. Picture A: that grid is turned directly into an 8x8 colour picture, then scaled up to 16x16.
    3. Picture B: the same grid goes through one more generator block, which works at 16x16, and is then turned into a 16x16 colour picture.

    The weights are random too, because nothing is trained, so you see only coloured patterns.
    How scaling up fills in the pixels: it calculates in-between values from the neighbours (called bilinear). For two neighbouring pixels with brightness 0 and 100:

    Before (2 pixels):   0            100
    After  (4 pixels):   0    25    75    100

    No new detail appears, only gradual steps. That's why A looks blurry.

    At the very end, I also enlarge every finished 16x16 picture 8 times by repeating each pixel, only so that you can see it.

    Rows 2 to 4 in the output picture: A mixed with B

    Every pixel is a weighted average of the same pixel in A and in B. Alpha is B's share:

    result = (1 - alpha) * A + alpha * B

    For a pixel with brightness 100 in A and 200 in B:

    Row   Alpha   Share of A   Share of B   Result
    1     0       100%         0%           100
    2     0.25    75%          25%          125
    3     0.5     50%          50%          150
    4     0.75    25%          75%          175
    5     1       0%           100%         200

    So "25% more per row" means B's share rises by 25 percentage points with each row.

    Grain is the speckle: neighbouring pixels with very different colours. It comes from B, because its extra block adds a separate random number to each of the 16x16 pixels (InjectNoise). In A, the scaling up has smoothed such differences out. 
    The more B in the mix, the more speckle you see.

    Bottom row in the output picture:

    Alpha is 1, so it's 100% B and nothing of A. "Full grain" meant that B's speckle is no longer softened by the smooth A.

    Why StyleGAN does this:
    It's for training. A generator that already makes good 8x8 pictures gets a new, untrained 16x16 block. Switching to that block at once would ruin the pictures, so alpha rises slowly from 0 to 1 while the new block learns. 
    Your image shows five moments of that change, but without any training.
    
    Here are all the steps with their shapes, for one sample:
    Step                                    In the code               Shape afterwards
    Feature map from step 1                 x_small                   (8, 8, 256)
    Picture A
    256 values → 3 colours                  block1_to_image           (8, 8, 3)
    Scale up                                upsample_to_match_size    (16, 16, 3)
    Picture B, starting again from x_small
    Enlarge the feature map                 block2: upsample          (16, 16, 256)
    Convolution, noise, AdaIN, LeakyReLU    the rest of block2        (16, 16, 256)
    256 values → 3 colours                  block2_to_image           (16, 16, 3)

    Both pictures end up as (16, 16, 3), so they can be mixed pixel by pixel.

    The difference between A and B is when the enlarging happens:
    - A becomes a picture first and is enlarged afterwards. Nothing is added after that, so it stays blurry.
    - B is enlarged first, while it's still a feature map. The block then calculates new values for all 16x16 pixels, so it can add detail that an 8x8 picture can't hold. 
    In a trained network that would be real detail. Here it's random speckle.

    How 256 values become 3 colours: each colour is a weighted sum of the pixel's 256 values, plus a constant. The weights are learned in training. 
    That's the Conv2D(out_chan, kernel_size=1) in the code.

    The thin coloured lines around some images, clearest in column 3, are normal too. The convolutions fill the area outside the image with zeros (padding="same"), so the pixels at the edge come out differently.
    In an untrained network nothing corrects that.    
    Values:
        z_dim: the dimension of the noise vector, a scalar
        map_hidden_dim: the mapping inner dimension, a scalar
        w_dim: the dimension of the intermediate noise vector, a scalar
        in_chan: the dimension of the constant input, usually w_dim, a scalar
        out_chan: the number of channels wanted in the output, a scalar
        kernel_size: the size of the convolving kernel
        hidden_chan: the inner dimension, a scalar
    '''
    _z_dim:int = None
    _map_hidden_dim = None
    _w_dim: int = None
    _in_chan: int = None
    _out_chan: int = None
    _kernel_size: int = None
    _hidden_chan: int = None
    alpha:float = None
    def __init__(self, 
                 z_dim, 
                 map_hidden_dim,
                 w_dim,
                 in_chan,
                 out_chan, 
                 kernel_size, 
                 hidden_chan,
                 alpha:float):
        super().__init__()
        self._z_dim = z_dim
        self._map_hidden_dim = map_hidden_dim
        self._w_dim = w_dim
        self._in_chan = in_chan
        self._out_chan = out_chan
        self._kernel_size = kernel_size
        self._hidden_chan = hidden_chan
        self.map = MappingLayers(z_dim, map_hidden_dim, w_dim)
        # Typically this constant is initiated to all ones, but you will initiate to a
        # Gaussian to better visualize the network's effect
        self.starting_constant = self.add_weight(name="starting_constant", shape=(1, 4, 4, in_chan), initializer=keras.initializers.RandomNormal(mean=0., stddev=1.), trainable=True)
        self.block0 = MicroStyleGANGeneratorBlock(in_chan, hidden_chan, w_dim, kernel_size, 1, use_upsample=False) # 4 x 4
        self.block1 = MicroStyleGANGeneratorBlock(hidden_chan, hidden_chan, w_dim, kernel_size, 2) # 4 x 4 -> 8 x 8
        self.block2 = MicroStyleGANGeneratorBlock(hidden_chan, hidden_chan, w_dim, kernel_size, 2) # 8 x 8 -> 16 x 16
        # You need to have a way of mapping from the output noise to an image, 
        # so you learn a 1x1 convolution to transform the e.g. 512 channels into 3 channels
        # (Note that this is simplified, with clipping used in the real StyleGAN)
        self.block1_to_image = Conv2D(out_chan, kernel_size=1)
        self.block2_to_image = Conv2D(out_chan, kernel_size=1)
        self.alpha = alpha

    def upsample_to_match_size(self, smaller_image, bigger_image):
        '''
        Function for upsampling an image to the size of another: Given a two images (smaller and bigger), 
        upsamples the first to have the same dimensions as the second.
        Parameters:
            smaller_image: the smaller image to upsample
            bigger_image: the bigger image whose dimensions will be upsampled to
        '''
        return ops.image.resize(smaller_image, size=bigger_image.shape[1:3], interpolation="bilinear")
        
    def call(self, noise, return_intermediate=False):
        '''
        Function for completing a forward pass of MicroStyleGANGenerator: Given noise, 
        computes a StyleGAN iteration.
        Parameters:
            noise: a noise tensor with dimensions (n_samples, z_dim)
            return_intermediate: a boolean, true to return the images as well (for testing) and false otherwise
        '''
        x = ops.convert_to_tensor(self.starting_constant)
        w = self.map(noise)
        x = self.block0(x, w)
        x_small = self.block1(x, w) # First generator run output
        x_small_image = self.block1_to_image(x_small)
        x_big = self.block2(x_small, w) # Second generator run output 
        x_big_image = self.block2_to_image(x_big)
        x_small_upsample = self.upsample_to_match_size(x_small_image, x_big_image) # Upsample first generator run output to be same size as second generator run output 
        # Interpolate between the upsampled image and the image from the generator using alpha
        interpolation = self._lerp(x_small_upsample, x_big_image, self.alpha)
        if return_intermediate:
            return interpolation, x_small_upsample, x_big_image
        return interpolation

    def _lerp(self, start, end, weight):
        """
        Performs linear interpolation between two tensors, start and end,
        based on a scalar or tensor weight.
        https://docs.pytorch.org/docs/stable/generated/torch.lerp.html
        
        Args:
            start: The tensor with the starting points.
            end: The tensor with the ending points.
            weight: A float or tensor representing the weight for the interpolation.

        Returns:
            A tensor representing the interpolated values.
        """
        return start + weight * (end - start)

class StyleGAN():
    _samples = None
    _truncation = None
    _z_dim:int = None
    _map_hidden_dim = None
    _w_dim: int = None
    _in_chan: int = None
    _out_chan: int = None
    _kernel_size: int = None
    _hidden_chan: int = None
    _alpha:float = None
    _stylegan_generator: MicroStyleGANGenerator = None
    _noise = None
    def __init__(self, samples:int, truncation, z_dim, 
                 map_hidden_dim,
                 w_dim,
                 in_chan,
                 out_chan, 
                 kernel_size, 
                 hidden_chan,
                 alpha:float):
        self._samples = samples
        self._truncation = truncation
        self._z_dim = z_dim
        self._map_hidden_dim = map_hidden_dim
        self._w_dim = w_dim
        self._in_chan = in_chan
        self._out_chan = out_chan
        self._kernel_size = kernel_size
        self._hidden_chan = hidden_chan
        self._alpha = alpha
        self._stylegan_generator = MicroStyleGANGenerator(
            z_dim=z_dim, 
            map_hidden_dim=map_hidden_dim,
            w_dim=w_dim,
            in_chan=in_chan,
            out_chan=out_chan, 
            kernel_size=kernel_size, 
            hidden_chan=hidden_chan,
            alpha=alpha
        )
        self._noise = get_truncated_noise(self._samples, self._z_dim, self._truncation) * 10 # The noise is exaggerated for visual effect
        self._stylegan_generator(self._noise) # Creates the weights
        # A subclassed model has no output shapes in summary() and is a single box in plot_model. Running call() on an Input records its layers.
        # Its total leaves out the starting constant (4 x 4 x in_chan = 8,192 parameters), which belongs to the generator itself and not to a layer.
        noise = Input(shape=(z_dim,), name="noise")
        model = Model(noise, self._stylegan_generator.call(noise), name="MicroStyleGANGenerator")
        model.summary()
        plot_model(model, to_file="output/StyleGAN.png", show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=True, show_layer_activations=True)

    def Run(self):
        '''
        Generates the samples with 5 values of alpha and saves them as a grid: one row per alpha, from 0 (only the upsampled 8 x 8 image)
        at the top to 1 (only the 16 x 16 image) at the bottom, and one column per sample.
        The generator is untrained, so the images are only patterns.
        '''
        print(f"\n=== {self.Run.__name__} ===")
        images = []
        for alpha in numpy.linspace(0, 1, num=5):
            self._stylegan_generator.alpha = alpha
            images.append(ops.convert_to_numpy(self._stylegan_generator(self._noise)))
        images = numpy.concatenate(images)
        images = images.repeat(8, axis=1).repeat(8, axis=2) # Every pixel becomes 8 x 8 pixels, because 16 x 16 images are too small to see
        path = "output/StyleGAN_images.png"
        show_tensor_images(images, nrow=self._samples, num_images=len(images), to_file=path)
        print(f"Saved {path}")
        return images

def StyleGANTests():
    print(f"\n=== {StyleGANTests.__name__} ===")
    z_dim = 128
    out_chan = 3
    truncation = 0.7
    alpha=0.2
    styleGAN = StyleGAN(10, truncation = truncation, z_dim=z_dim, 
        map_hidden_dim=1024,
        w_dim=496,
        in_chan=512,
        out_chan=out_chan, 
        kernel_size=3, 
        hidden_chan=256,
        alpha=alpha
    )
    images = styleGAN.Run()
    assert images.shape == (50, 128, 128, out_chan), f"{bcolors.FAIL}Expected (50, 128, 128, {out_chan}), got {images.shape}{bcolors.DEFAULT}"
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def MicroStyleGANGeneratorTests():
    print(f"\n=== {MicroStyleGANGeneratorTests.__name__} ===")
    z_dim = 128
    out_chan = 3
    truncation = 0.7
    alpha=0.2
    stylegan_generator = MicroStyleGANGenerator(
        z_dim=z_dim, 
        map_hidden_dim=1024,
        w_dim=496,
        in_chan=512,
        out_chan=out_chan, 
        kernel_size=3, 
        hidden_chan=256,
        alpha=alpha
    )
    test_samples = 10
    test_result = stylegan_generator(get_truncated_noise(test_samples, z_dim, truncation))

    # Check if the block works
    assert tuple(test_result.shape) == (test_samples, 16, 16, out_chan), f"{bcolors.FAIL}Expected {(test_samples, 16, 16, out_chan)}, got {tuple(test_result.shape)}{bcolors.DEFAULT}"

    # Check that the interpolation is correct
    stylegan_generator.alpha = 1.
    test_result, _, test_big =  stylegan_generator(
        get_truncated_noise(test_samples, z_dim, truncation), 
        return_intermediate=True)
    difference = ops.mean(ops.abs(test_result - test_big))
    assert difference < 0.001, f"{bcolors.FAIL}alpha = {stylegan_generator.alpha}: expected < 0.001, got {difference}{bcolors.DEFAULT}"
    stylegan_generator.alpha = 0.
    test_result, test_small, _ =  stylegan_generator(
        get_truncated_noise(test_samples, z_dim, truncation), 
        return_intermediate=True)
    difference = ops.mean(ops.abs(test_result - test_small))
    assert difference < 0.001, f"{bcolors.FAIL}alpha = {stylegan_generator.alpha}: expected < 0.001, got {difference}{bcolors.DEFAULT}"
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def MicroStyleGANGeneratorBlockTests():
    print(f"\n=== {MicroStyleGANGeneratorBlockTests.__name__} ===")
    stylegan_generator_block = MicroStyleGANGeneratorBlock(in_chan=128, out_chan=64, w_dim=256, kernel_size=3, factor=2)
    test_x = numpy.ones((1, 4, 4, 128))
    test_x[:, 1:3, 1:3, :] = 0
    test_w = numpy.ones((1, 256))
    test_x = stylegan_generator_block.upsample(test_x)
    print(f"test_x.shape: {test_x.shape}")
    assert tuple(test_x.shape) == (1, 8, 8, 128)
    assert numpy.abs(ops.mean(test_x) - 0.75) < 1e-4
    test_x = stylegan_generator_block.conv(test_x)
    assert tuple(test_x.shape) == (1, 8, 8, 64)
    test_x = stylegan_generator_block.inject_noise(test_x)
    test_x = stylegan_generator_block.activation(test_x)
    assert ops.min(test_x) < 0
    assert -ops.min(test_x) / ops.max(test_x) < 0.4
    test_x = stylegan_generator_block.adain(test_x, test_w) 
    foo = stylegan_generator_block(ops.ones((10, 4, 4, 128)), ops.ones((10, 256)))
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def AdaINTests():
    # https://github.com/tensorflow/tensorflow/issues/102870
    print(f"\n=== {AdaINTests.__name__} ===")
    w_channels = 50
    image_channels = 20
    image_size = 30
    n_test = 10
    adain = AdaIN(image_channels, w_channels)
    test_w = keras.random.normal(shape=(n_test, w_channels))
    assert adain.style_scale_transform(test_w).shape == adain.style_shift_transform(test_w).shape
    assert adain.style_scale_transform(test_w).shape[-1] == image_channels
    # image: -0.000349392561474815, normalized_image: -8.477105128967821e-11, style_scale: torch.Size([10, 20, 1, 1]) 0.016156677156686783, style_shift: torch.Size([10, 20, 1, 1]) -0.03685055673122406
    # image: 0.0011006887070834637, normalized_image: 2.691480815997238e-09, style_scale: (10, 1, 1, 20) -0.005794139113277197, style_shift: (10, 1, 1, 20) 0.005941260606050491
    assert tuple(adain(keras.random.normal(shape=(n_test, image_size, image_size, image_channels)), test_w).shape) == (n_test, image_size, image_size, image_channels)

    w_channels = 3
    image_channels = 2
    image_size = 3
    n_test = 1
    test_input = numpy.ones((n_test, image_channels, image_size, image_size))
    test_input[:, :, 0] = 0
    test_w = ops.ones((n_test, w_channels))

    adain = AdaIN(image_channels, w_channels)
    adain.style_scale_transform(test_w)
    adain.style_shift_transform(test_w)
    style_scale_weights = adain.style_scale_transform.get_weights()
    style_shift_weights = adain.style_shift_transform.get_weights()
    style_scale_weights_kernel = numpy.ones_like(style_scale_weights[0]) / 4
    style_shift_weights_kernel = numpy.ones_like(style_shift_weights[0]) / 5
    style_scale_bias = numpy.zeros_like(style_scale_weights[1])
    style_shift_bias = numpy.zeros_like(style_shift_weights[1])
    adain.style_scale_transform.set_weights([style_scale_weights_kernel, style_scale_bias])
    adain.style_shift_transform.set_weights([style_shift_weights_kernel, style_shift_bias])
    # The bias (and kernel) attributes of a Dense layer are only created when the layer is built, which happens during the first call to the layer with input data or when the model containing the layer is compiled and trained.
    # If you try to access layer.bias before this, it won't exist.
    style_scale_weights = adain.style_scale_transform.get_weights()
    style_shift_weights = adain.style_shift_transform.get_weights()
    assert (style_scale_weights[0] == 1 / 4).all()
    assert (style_shift_weights[0] == 1 / 5).all()
    assert (style_scale_weights[1] == 0).all()
    assert (style_shift_weights[1] == 0).all()

    print(f"test_input: {test_input.shape} {test_input}")
    test_output = adain(ops.transpose(ops.convert_to_tensor(test_input, dtype="float32"), axes=[0,2,3,1]), test_w)
    print(f"test_output: {test_output.shape} {test_output}")
    # image: 0.6666666865348816, normalized_image: 0.0, style_scale: torch.Size([1, 2, 1, 1]) 0.75, style_shift: torch.Size([1, 2, 1, 1]) 0.6000000238418579
    # image: 0.6666666865348816, normalized_image: -7.947286206899662e-08, style_scale: (1, 1, 1, 2) 0.75, style_shift: (1, 1, 1, 2) 0.6000000238418579
    assert ops.abs(test_output[0, 0, 0, 0] - 3 / 5 + numpy.sqrt(9 / 8)) < 1e-4, f"{bcolors.FAIL}Expects < 1e-4, actual: {ops.abs(test_output[0, 0, 0, 0] - 3 / 5 + numpy.sqrt(9 / 8))}{bcolors.DEFAULT}"
    assert ops.abs(test_output[0, 1, 0, 0] - 3 / 5 - numpy.sqrt(9 / 32)) < 1e-4, f"{bcolors.FAIL}Expects < 1e-4, actual: {ops.abs(test_output[0, 1, 0, 0] - 3 / 5 - numpy.sqrt(9 / 32))}{bcolors.DEFAULT}"
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def InjectNoiseTests():
    print(f"\n=== {InjectNoiseTests.__name__} ===")
    # First, check the weights * stochastic noise broadcasting.
    weights = numpy.ones((1,1,1,3)) # 3 channels
    image = numpy.ones((5,10,10,3)) # 5 samples, 3 channels, w = h = 10
    noise = numpy.zeros(shape=(image.shape[0], image.shape[1], image.shape[2], 1))
    weighted_noise = weights * noise
    noisy_image = image + weighted_noise
    print(f"noise: {noise.shape}")
    print(f"weihted_noise: {weighted_noise.shape}")
    print(f"noisy_image: {noisy_image.shape}")
    assert image.shape == weighted_noise.shape
    assert 0.0 == numpy.mean(weighted_noise)
    assert 1.0 == numpy.mean(noisy_image)

    inject_noise = InjectNoise(3000)

    test_noise_channels = 3000
    test_noise_samples = 20
    fake_images = keras.random.normal(shape=(test_noise_samples, 10, 10, test_noise_channels))
    weights = inject_noise.GetNoiseWeights()
    assert ops.abs(ops.std(weights) - 1) < 0.1
    assert ops.abs(ops.mean(weights)) < 0.1

    assert tuple(weights.shape) == (1, 1, 1, test_noise_channels)
    weights = inject_noise.SetNoiseWeights(ops.ones(weights.shape))
    # Check that something changed
    assert ops.mean(ops.abs((inject_noise(fake_images) - fake_images))) > 0.1
    # Check that the change is per-channel
    for i in range(4):
        print(f"{i}: {ops.mean(ops.abs(ops.std(inject_noise(fake_images) - fake_images, axis=i)))}")
    assert ops.mean(ops.abs(ops.std(inject_noise(fake_images) - fake_images, axis=0))) > 1e-4
    #print(f"{ops.abs((inject_noise(fake_images) - fake_images).std(1)).mean()}")
    assert ops.mean(ops.abs(ops.std(inject_noise(fake_images) - fake_images, axis=1))) > 1e-4
    assert ops.mean(ops.abs(ops.std(inject_noise(fake_images) - fake_images, axis=2))) > 1e-4
    assert ops.mean(ops.abs(ops.std(inject_noise(fake_images) - fake_images, axis=3))) < 1e-4
    # Check that the per-channel change is roughly normal
    per_channel_change = ops.std(ops.mean(inject_noise(fake_images) - fake_images, axis=-1))
    print(f"per_channel_change: {per_channel_change}")
    assert per_channel_change > 0.9 and per_channel_change < 1.1
    # Make sure that the weights are being used at all
    weights = inject_noise.SetNoiseWeights(ops.zeros(weights.shape))
    assert ops.abs((ops.mean(inject_noise(fake_images) - fake_images))) < 1e-4
    assert len(weights.shape) == 4
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def NoiseMappingLayersTests():
    print(f"\n=== {NoiseMappingLayersTests.__name__} ===")
    mapping = MappingLayers(10,20,30)
    assert tuple(mapping(keras.random.normal(shape=(2, 10))).shape) == (2, 30)
    #assert len(mapping.mapping) > 4 # Check number of sequential layers
    outputs = mapping(keras.random.normal(shape=(1000, 10)))
    print(f"std: {ops.std(outputs)}, min: {ops.min(outputs)}, max: {ops.max(outputs)}")
    # Wider limits than the notebook's (std 0.05 to 0.3, values -2 to 2): Keras starts Dense layers with larger random weights than PyTorch
    assert ops.std(outputs) > 0.1 and ops.std(outputs) < 1, f"{bcolors.FAIL}std: expected 0.1 to 1, got {ops.std(outputs)}{bcolors.DEFAULT}"
    assert ops.min(outputs) > -10 and ops.min(outputs) < 0, f"{bcolors.FAIL}min: expected -10 to 0, got {ops.min(outputs)}{bcolors.DEFAULT}"
    assert ops.max(outputs) < 10 and ops.max(outputs) > 0, f"{bcolors.FAIL}max: expected 0 to 10, got {ops.max(outputs)}{bcolors.DEFAULT}"
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

def truncated_noise_tests():
    print(f"\n=== {truncated_noise_tests.__name__} ===")
    # Test the truncation sample
    assert tuple(get_truncated_noise(n_samples=10, z_dim=5, truncation=0.7).shape) == (10, 5)
    simple_noise = get_truncated_noise(n_samples=1000, z_dim=10, truncation=0.2)
    assert simple_noise.max() > 0.199 and simple_noise.max() < 2
    assert simple_noise.min() < -0.199 and simple_noise.min() > -0.2
    assert simple_noise.std() > 0.113 and simple_noise.std() < 0.117
    print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    InitializeGPU()
    truncated_noise_tests()
    NoiseMappingLayersTests()
    InjectNoiseTests()
    AdaINTests()
    MicroStyleGANGeneratorBlockTests()
    MicroStyleGANGeneratorTests()
    StyleGANTests()