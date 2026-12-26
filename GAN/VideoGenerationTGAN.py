import os
# The training step is written for JAX (jax.value_and_grad, jax.jit). The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
import jax, numpy, time
from tqdm import tqdm
from pathlib import Path
from moviepy import ImageSequenceClip
from keras import Model, Sequential, ops, optimizers
from keras.datasets import mnist
from keras.layers import Input, Conv2D, Conv3D, LeakyReLU, ReLU, Dense, BatchNormalization, Reshape, Conv1DTranspose, Conv2DTranspose
from keras.initializers import RandomUniform, VarianceScaling
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
from utils.TrainingMetricsPlot import PlotGANLossHistory
rng = numpy.random.Generator(numpy.random.PCG64DXSM())

LATENT_DIM = 100 # size of the latent vector z_c, and of each temporal vector
FRAMES = 16      # frames in a video
SIZE = 64        # height and width of a video, in pixels

# The initial weights and the batch normalization settings
# Functions, not shared objects: an initializer object gives the same numbers every time, so layers of the same shape would start out identical.
def XavierUniform():
    return VarianceScaling(scale=2.0, mode="fan_avg", distribution="uniform")
def XavierNormal():
    return VarianceScaling(scale=2.0, mode="fan_avg", distribution="untruncated_normal")
def SmallUniform():
    return RandomUniform(minval=-0.01, maxval=0.01)
BATCH_NORM = {"momentum": 0.9, "epsilon": 1e-5}

"""
## How to Generate Videos
The first thing to note about video generation is that we are now generating tensors with an added dimension. While conventional image methods work to generate tensors in (H,W,C), we are now generating tensors of size (T,H,W,C).
To solve this problem, TGAN proposed generating temporal dynamics first, then generating images. Gordon and Parde, 2020 have a visual that summarizes the generator's process.

A latent vector vec{z}_c is sampled from a distribution. This vector is fed into some generic G_t and it transforms the vector into a series of latent temporal vectors. 
G_t: z_c -> {z0, z1, ..., zt} From there each temporal vector is joined with vec{z}_c and fed into an image generator G_i. 
With all images created, our last step is to concatenate all of the images to form a video. Under this setup we decompose time and the images.
"""
class TemporalGenerator(Model):
    """
    ## The Temporal Generator G_t
    Here we will be implementing our temporal generator. It transforms a vector in R{100} to multiple (16 to be exact) vectors in R{100}. 
    In TGAN they used a series of transposed 1D convolutions.
    Input: (batch, 100). Output: (batch, 16, 100)
    """
    def __init__(self):
        super().__init__()
        # Create a sequential model to turn one vector into 16: one time step with 100 channels, then the number of time steps doubles 4 times
        # The generator turns 1 time step into 16 by doubling it 4 times (1 → 2 → 4 → 8 → 16)
        # strides tells you what each does to the number of time steps: strides=1 keeps it, strides=2 doubles it.
        self.model = Sequential([
            Input(shape=(LATENT_DIM,)),
            Reshape((1, LATENT_DIM)),
            Conv1DTranspose(512, kernel_size=1, strides=1, padding="valid", kernel_initializer=XavierUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv1DTranspose(256, kernel_size=4, strides=2, padding="same", kernel_initializer=XavierUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv1DTranspose(128, kernel_size=4, strides=2, padding="same", kernel_initializer=XavierUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv1DTranspose(128, kernel_size=4, strides=2, padding="same", kernel_initializer=XavierUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv1DTranspose(LATENT_DIM, kernel_size=4, strides=2, padding="same", activation="tanh", kernel_initializer=XavierUniform()),
        ])

    def call(self, x, training=None):
        return self.model(x, training=training)

class VideoGenerator(Model):
    """
    With our vector z_c generated, and our temporal vectors created, it is time to generate our individual images. 
    The first step is to map the two vectors into appropriate sizes to be fed into a transposed 2D convolutional kernel. 
    This is done by a linear transformation with a nonlinearity. Each newly transformed vector is reshaped to a (4,4,256) tensor. 
    In this shape the two sets of vectors are concatenated across the channel dimension.
    After the vectors are transformed, reshaped, and concatenated, it's finally time for us to make the images! 
    TGAN ensues with a generic image generator of multiple transposed 2D convolutions. After enough transposed convolutions, batchnorms, and ReLUs, the final two operations are a transposed convolution to 3 color channels and a tanh activation.
    Our last step is to alter the shape so that the tensor has time, height, width and color-channel dimensions. We now have a video!
    Input: (batch, 100). Output: (batch, 16, SIZE, SIZE, 3), with pixels between -1 and 1
    """
    def __init__(self):
        super().__init__()
        # instantiate the temporal generator
        self.temp = TemporalGenerator()

        # create a transformation for the temporal vectors: what changes from frame to frame
        self.fast = Sequential([
            Input(shape=(LATENT_DIM,)),
            Dense(256 * 4**2, use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Reshape((4, 4, 256))
        ])

        # create a transformation for the content vector: what stays the same in the whole video
        self.slow = Sequential([
            Input(shape=(LATENT_DIM,)),
            Dense(256 * 4**2, use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Reshape((4, 4, 256))
        ])

        # define the image generator: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.model = Sequential([
            Input(shape=(4, 4, 512)),
            Conv2DTranspose(256, kernel_size=4, strides=2, padding="same", use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv2DTranspose(128, kernel_size=4, strides=2, padding="same", use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv2DTranspose(64, kernel_size=4, strides=2, padding="same", use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv2DTranspose(32, kernel_size=4, strides=2, padding="same", use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Conv2DTranspose(3, kernel_size=3, strides=1, padding="same", activation="tanh", kernel_initializer=SmallUniform())
        ])

    def call(self, x, training=None):
        # one temporal vector for each frame. The frames of all the videos go through the image generator as one batch of (batch * 16) images
        z_fast = ops.reshape(self.temp(x, training=training), (-1, LATENT_DIM))
        z_fast = self.fast(z_fast, training=training)
        # the same content for the 16 frames of a video: v0 v0 ... v0 v1 v1 ... v1, the order of the frames in z_fast
        z_slow = ops.repeat(self.slow(x, training=training), FRAMES, axis=0)

        # concatenate the temporal and content vectors
        z = ops.concatenate([z_slow, z_fast], axis=-1)

        # transform into image frames, and group the frames of each video
        return ops.reshape(self.model(z, training=training), (-1, FRAMES, SIZE, SIZE, 3))

class VideoDiscriminator(Model):
    """
    We're no longer operating on images, so now we need to rethink our discriminator. 2D convolutions won't work due to our time dimension, what should we do? 
    TGAN proposes a discriminator composed of a series of 3D convolutions and singular 2D convolution. From one video it produces a single score.
    Once our discriminator performs inference on some samples the generated scores are then used in the WGAN formulation
    Input: (batch, 16, SIZE, SIZE, 3). Output: (batch, 1)
    """
    def __init__(self):
        super().__init__()
        # Each convolution halves the frames, the height and the width: (16, 64, 64) -> (1, 4, 4)
        self.model3d = Sequential([
            Input(shape=(FRAMES, SIZE, SIZE, 3)),
            Conv3D(64, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            LeakyReLU(0.2),
            Conv3D(128, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            Conv3D(256, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            Conv3D(512, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            Reshape((4, 4, 512)) # drop the time dimension, which is 1 by now
        ])
        self.conv2d = Conv2D(1, kernel_size=4, strides=1, padding="valid", kernel_initializer=XavierNormal())

    def call(self, x, training=None):
        return ops.reshape(self.conv2d(self.model3d(x, training=training)), (-1, 1))

class MovingDigits:
    """
    The training data: videos of an MNIST digit that moves in a straight line at a constant speed, and bounces off the edges.
    The videos are made as they are needed, so every batch is new and nothing is stored.
    """
    _digits = None # (60000, 28, 28), pixels between -1 (black) and 1 (white)
    def __init__(self):
        (images, _), (_, _) = mnist.load_data()
        self._digits = (images.astype(numpy.float32) - 127.5) / 127.5

    def Batch(self, batch_size: int):
        """Returns batch_size videos: (batch_size, 16, 64, 64, 3), with pixels between -1 and 1. The digits are grey, so the 3 colour channels are equal."""
        digit_size = self._digits.shape[1]
        limit = SIZE - digit_size # the furthest that the top-left corner of a digit can go
        digits = self._digits[rng.integers(len(self._digits), size=batch_size)]
        start = rng.uniform(0, limit, (batch_size, 1, 2))     # (row, column) of the top-left corner in the first frame
        speed = rng.uniform(1, 4, (batch_size, 1))            # pixels per frame
        angle = rng.uniform(0, 2 * numpy.pi, (batch_size, 1))
        velocity = numpy.stack([speed * numpy.sin(angle), speed * numpy.cos(angle)], axis=-1) # (batch_size, 1, 2)
        positions = start + velocity * numpy.arange(FRAMES)[None, :, None] # (batch_size, 16, 2), as if there were no edges
        # Bounce: fold the straight line back at 0 and at the limit
        positions = limit - numpy.abs(positions % (2 * limit) - limit)
        positions = numpy.rint(positions).astype(int)
        videos = numpy.full((batch_size, FRAMES, SIZE, SIZE), -1, dtype=numpy.float32)
        for video, digit, path in zip(videos, digits, positions):
            for frame, (row, column) in zip(video, path):
                frame[row:row + digit_size, column:column + digit_size] = digit
        return numpy.repeat(videos[..., None], 3, axis=-1)

class TGAN:
    """
    Trains the generator and the discriminator with the WGAN losses and singular value clipping (SVC).
    https://arxiv.org/abs/1611.06624: Temporal Generative Adversarial Nets with Singular Value Clipping
    The optimizer is the paper's: RMSprop with a learning rate of 0.00005, and one discriminator update for each generator update.

    Number	    What it is	                    Can you change it?
    16 videos	how many are shown in each GIF	yes, freely
    16 frames	the length of each video	    not easily: the networks are built for it. The generator turns 1 time step into 16 by doubling it 4 times (1 → 2 → 4 → 8 → 16), and the discriminator halves it back to 1
    32 videos	the batch size: how many real 	yes, but more needs more GPU memory
                and how many generated videos
                are compared in each training step
    """
    _title: str = None           # title of the loss history plot, which also names its file
    _output_dir: str = None      # where the videos go
    _checkpoint_path: str = None # start of the names of the saved models
    _batch_size: int = None
    _epochs: int = None
    _steps_per_epoch: int = None # the videos are made on the fly, so an epoch is just a number of steps between two progress reports
    _clip_every: int = None      # number of steps between two singular value clippings
    _data: MovingDigits = None
    _generator: VideoGenerator = None
    _discriminator: VideoDiscriminator = None
    _g_optimizer = None
    _d_optimizer = None
    def __init__(self, title: str, output_dir: str, checkpoint_path: str, batch_size: int, epochs: int, steps_per_epoch: int, learning_rate: float = 5e-5, clip_every: int = 5):
        self._title = title
        self._output_dir = output_dir
        self._checkpoint_path = checkpoint_path
        self._batch_size = batch_size
        self._epochs = epochs
        self._steps_per_epoch = steps_per_epoch
        self._clip_every = clip_every
        self._data = MovingDigits()
        self._generator = VideoGenerator()
        self._discriminator = VideoDiscriminator()
        # Run both once to create their weights
        videos = self._generator(numpy.zeros((1, LATENT_DIM), dtype=numpy.float32))
        scores = self._discriminator(videos)
        assert videos.shape == (1, FRAMES, SIZE, SIZE, 3), f"{bcolors.FAIL}Wrong shape of the videos: {videos.shape}{bcolors.DEFAULT}"
        assert scores.shape == (1, 1), f"{bcolors.FAIL}Wrong shape of the scores: {scores.shape}{bcolors.DEFAULT}"
        # epsilon: RMSprop divides the gradient by sqrt(average of its square + epsilon), so the default, 1e-7, would hold back the weights whose gradients are smaller than sqrt(1e-7) = 0.0003.
        self._g_optimizer = optimizers.RMSprop(learning_rate, rho=0.99, epsilon=1e-16)
        self._d_optimizer = optimizers.RMSprop(learning_rate, rho=0.99, epsilon=1e-16)
        self._g_optimizer.build(self._generator.trainable_variables)
        self._d_optimizer.build(self._discriminator.trainable_variables)

    def _DiscriminatorLoss(self, real, fake):
        """
        real, fake: the discriminator's scores of the real and the generated videos. It learns to score the real ones high and the generated ones low.
        This is the only place where the ground truth is used. There are no labels such as "this is a 7". The only truth is "this batch is real, that batch is generated", 
        and the code knows that because it made the two batches separately.
        """
        return -ops.mean(real) + ops.mean(fake) # real scores should go up, generated scores down

    def _GeneratorLoss(self, fake):
        """fake: the discriminator's scores of the generated videos. The generator learns to make videos with a high score."""
        return -ops.mean(fake) # the generated scores should go up

    def _MakeTrainStep(self):
        """
        Builds a jitted, stateless JAX training step: one discriminator update, then one generator update, each with new noise.
        State: the values of the variables of both models and both optimizers, and a random key for the noise.
        """
        generator, discriminator = self._generator, self._discriminator

        def discriminator_loss(d_weights, d_other, g_weights, g_other, videos, z):
            fakes, g_other = generator.stateless_call(g_weights, g_other, z, training=True) # generated videos, from noise
            real, d_other = discriminator.stateless_call(d_weights, d_other, videos, training=True) # scores of the real videos
            fake, d_other = discriminator.stateless_call(d_weights, d_other, fakes, training=True) # scores of the generated videos
            return self._DiscriminatorLoss(real, fake), (g_other, d_other)

        def generator_loss(g_weights, g_other, d_weights, d_other, z):
            fakes, g_other = generator.stateless_call(g_weights, g_other, z, training=True)
            fake, d_other = discriminator.stateless_call(d_weights, d_other, fakes, training=True)
            return self._GeneratorLoss(fake), (g_other, d_other)

        def step(state, videos):
            g_weights, g_other, d_weights, d_other, g_opt, d_opt, key = state
            key, d_key, g_key = jax.random.split(key, 3)
            noise = lambda k: jax.random.uniform(k, (videos.shape[0], LATENT_DIM), minval=-1, maxval=1)
            (d_loss, (g_other, d_other)), grads = jax.value_and_grad(discriminator_loss, has_aux=True)(d_weights, d_other, g_weights, g_other, videos, noise(d_key))
            d_weights, d_opt = self._d_optimizer.stateless_apply(d_opt, grads, d_weights)
            (g_loss, (g_other, d_other)), grads = jax.value_and_grad(generator_loss, has_aux=True)(g_weights, g_other, d_weights, d_other, noise(g_key))
            g_weights, g_opt = self._g_optimizer.stateless_apply(g_opt, grads, g_weights)
            return (g_weights, g_other, d_weights, d_other, g_opt, d_opt, key), g_loss, d_loss

        # donate_argnums=0 lets JAX reuse the memory of the old state for the new one.
        return jax.jit(step, donate_argnums=0)

    def _MakeClipStep(self):
        """
        Builds a jitted function that applies singular value clipping (SVC) to the discriminator's weights.
        The WGAN losses only work if the discriminator's score can't change too steeply (1-Lipschitz). Otherwise the discriminator can lower its loss forever by making its scores larger.
        A layer multiplies its input by a weight matrix, whose largest singular value is the most that it can stretch an input. SVC lowers every singular value above 1 to 1.
        Batch normalization also stretches: it divides by the standard deviation of its input and multiplies by gamma. So gamma is kept between 0.01 and 1 times that standard deviation.
        """
        weights, other = self._discriminator.trainable_variables, self._discriminator.non_trainable_variables
        # Position of a variable in the lists of weights, by its path, such as ".../batch_normalization/gamma"
        kernels = [i for i, v in enumerate(weights) if v.path.endswith("/kernel")]
        variances = {v.path.removesuffix("/moving_variance"): i for i, v in enumerate(other) if v.path.endswith("/moving_variance")}
        gammas = [(i, variances[v.path.removesuffix("/gamma")]) for i, v in enumerate(weights) if v.path.endswith("/gamma")]

        def clip(d_weights, d_other):
            d_weights = list(d_weights)
            for i in kernels:
                kernel = d_weights[i]
                # The last axis of a kernel is the output channels. The others are put together to make a matrix.
                u, s, v = ops.linalg.svd(ops.reshape(kernel, (-1, kernel.shape[-1])), full_matrices=False)
                d_weights[i] = ops.reshape((u * ops.minimum(s, 1)) @ v, kernel.shape)
            for i, j in gammas:
                std = ops.sqrt(d_other[j])
                d_weights[i] = ops.clip(d_weights[i], 0.01 * std, std)
            return d_weights
        return jax.jit(clip)

    def Train(self):
        """
        After each epoch, saves a GIF of 16 videos made from the same 16 noise vectors, so the GIFs differ only by what the generator has learned, and saves both models.
        """
        print(f"\n=== {self.Train.__name__} ===")
        train_step, clip_step = self._MakeTrainStep(), self._MakeClipStep()
        variables = (self._generator.trainable_variables, self._generator.non_trainable_variables, self._discriminator.trainable_variables, self._discriminator.non_trainable_variables,
                     self._g_optimizer.variables, self._d_optimizer.variables)
        state = tuple([v.value for v in group] for group in variables) + (jax.random.key(int(rng.integers(2 ** 31))),)
        z = rng.uniform(-1, 1, (16, LATENT_DIM)).astype(numpy.float32)
        g_losses, d_losses = [], []
        step = 0
        for epoch in range(1, self._epochs + 1):
            start = time.time()
            epoch_losses = []
            for _ in tqdm(range(self._steps_per_epoch), desc=f"Epoch {epoch}/{self._epochs}", leave=False):
                # makes 32 real videos and passes them to the training step:
                state, g_loss, d_loss = train_step(state, self._data.Batch(self._batch_size))
                epoch_losses.append((g_loss, d_loss))
                if step % self._clip_every == 0:
                    state = (*state[:2], clip_step(state[2], state[3]), *state[3:])
                step += 1
            g_loss, d_loss = numpy.mean(numpy.asarray(epoch_losses), axis=0)
            g_losses.append(g_loss)
            d_losses.append(d_loss)
            # Write the trained values back into the Keras variables, for the GIF and the saved weights
            for group, values in zip(variables, state):
                for variable, value in zip(group, values):
                    variable.assign(value)
            GenerateSamples(self._generator, z, f"{self._output_dir}/TGAN_epoch_{epoch:04d}.gif")
            self._generator.save_weights(f"{self._checkpoint_path}_generator.weights.h5")
            self._discriminator.save_weights(f"{self._checkpoint_path}_discriminator.weights.h5")
            print(f"Epoch {epoch}: {time.time() - start:.1f}s, Generator Loss: {g_loss:.4f}, Discriminator Loss: {d_loss:.4f}")
        PlotGANLossHistory(self._title, g_losses, d_losses)

def GenerateSamples(generator, z, path: str):
    '''
    Generate a square grid of videos, one for each latent vector in z, and save it as a GIF
    z: (n * n, 100)
    '''
    n = int(len(z) ** 0.5)
    # Not generator.predict(): under JAX, it deletes the arrays of the weights, which Train() still holds
    videos = numpy.asarray(generator(z, training=False)) # (n * n, T, H, W, C)
    SaveVideoGrid(videos, n, path)

def SaveVideoGrid(videos, n: int, path: str):
    '''
    Save n * n videos, (n * n, T, H, W, C) with pixels between -1 and 1, as an n by n grid in a GIF
    '''
    _, t, h, w, c = videos.shape
    # (row, column, T, H, W, C) -> (T, row, H, column, W, C) -> (T, n * H, n * W, C)
    grid = videos.reshape(n, n, t, h, w, c).transpose(2, 0, 3, 1, 4, 5).reshape(t, n * h, n * w, c)
    grid = ((grid + 1) / 2 * 255).astype(numpy.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # fps=8 is the playback speed (frames per second), and 16 is the number of frames in the video. They don't need to match.
    # The number of frames comes from list(grid), which has 16 pictures. All 16 are in the GIF.
    # fps=8 only says how long each picture stays on the screen: 1/8 of a second.
    # So the GIF lasts 16 frames ÷ 8 frames per second = 2 seconds, then repeats.
    ImageSequenceClip(list(grid), fps=8).write_gif(path, fps=8, logger=None)

if __name__ == "__main__":
    BATCH_SIZE = 32
    EPOCHS = 40
    STEPS_PER_EPOCH = 500
    output_dir = "output/TGAN"
    Path("models").mkdir(parents=True, exist_ok=True)
    InitializeGPU()
    tgan = TGAN("TGAN Moving Digits", output_dir, "models/TGAN", BATCH_SIZE, EPOCHS, STEPS_PER_EPOCH)
    # what the generated videos should look like. No neural network is involved in this file, and the training doesn't read it. 
    # It's only there for you, to compare with the generator's results:
    SaveVideoGrid(tgan._data.Batch(16), 4, f"{output_dir}/TGAN_real.gif")
    tgan.Train()
