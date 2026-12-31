import os
# The training step is written for JAX (jax.value_and_grad, jax.jit). The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
import jax, numpy, time
from tqdm import tqdm
from pathlib import Path
from moviepy import ImageSequenceClip
from keras import Model, Sequential, ops, optimizers
from keras.datasets import mnist
from keras.layers import Input, Conv2D, Conv3D, LeakyReLU, ReLU, Dense, BatchNormalization, GlobalMaxPooling2D, Reshape, Conv1DTranspose, Conv2DTranspose
from keras.initializers import RandomUniform, VarianceScaling
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
from utils.TrainingMetricsPlot import PlotGANLossHistory
rng = numpy.random.Generator(numpy.random.PCG64DXSM())

LATENT_DIM = 100 # size of the latent vector z_c, and of each temporal vector
FRAMES = 32      # frames in a video
# The image generator gets CONTENT_CHANNELS + MOTION_CHANNELS channels for each frame.
CONTENT_CHANNELS = 480 # what is in the video: the same for all its frames
MOTION_CHANNELS = 256  # what changes from frame to frame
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
    Here we will be implementing our temporal generator. It transforms a vector in R{100} to multiple (32 to be exact) vectors in R{100}. 
    In TGAN they used a series of transposed 1D convolutions.
    Input: (batch, 100). Output: (batch, 32, 100)
    """
    def __init__(self):
        super().__init__()
        # Create a sequential model to turn one vector into 32: one time step with 100 channels, then the number of time steps doubles 5 times
        # The generator turns 1 time step into 32 by doubling it 5 times (1 → 2 → 4 → 8 → 16 → 32)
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
    This is done by a linear transformation with a nonlinearity. Each newly transformed vector is reshaped to a (4,4,channels) tensor. 
    In this shape the two sets of vectors are concatenated across the channel dimension.
    After the vectors are transformed, reshaped, and concatenated, it's finally time for us to make the images! 
    TGAN ensues with a generic image generator of multiple transposed 2D convolutions. After enough transposed convolutions, batchnorms, and ReLUs, the final two operations are a transposed convolution to 3 color channels and a tanh activation.
    Our last step is to alter the shape so that the tensor has time, height, width and color-channel dimensions. We now have a video!
    Input: (batch, 100). Output: (batch, 32, 64, 64, 3), with pixels between -1 and 1
    """
    def __init__(self):
        super().__init__()
        # instantiate the temporal generator
        self.temp = TemporalGenerator()

        # create a transformation for the temporal vectors: what changes from frame to frame
        self.fast = Sequential([
            Input(shape=(LATENT_DIM,)),
            Dense(MOTION_CHANNELS * 4**2, use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Reshape((4, 4, MOTION_CHANNELS))
        ])

        # create a transformation for the content vector: what stays the same in the whole video
        self.slow = Sequential([
            Input(shape=(LATENT_DIM,)),
            Dense(CONTENT_CHANNELS * 4**2, use_bias=False, kernel_initializer=SmallUniform()),
            BatchNormalization(**BATCH_NORM),
            ReLU(),
            Reshape((4, 4, CONTENT_CHANNELS))
        ])

        # define the image generator: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.model = Sequential([
            Input(shape=(4, 4, CONTENT_CHANNELS + MOTION_CHANNELS)),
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
        # one temporal vector for each frame. The frames of all the videos go through the image generator as one batch of (batch * 32) images
        z_fast = ops.reshape(self.temp(x, training=training), (-1, LATENT_DIM))
        z_fast = self.fast(z_fast, training=training)
        # the same content for the 32 frames of a video: v0 v0 ... v0 v1 v1 ... v1, the order of the frames in z_fast
        z_slow = ops.repeat(self.slow(x, training=training), FRAMES, axis=0)

        # concatenate the temporal and content vectors
        z = ops.concatenate([z_slow, z_fast], axis=-1)

        # transform into image frames, and group the frames of each video
        return ops.reshape(self.model(z, training=training), (-1, FRAMES, SIZE, SIZE, 3))

class VideoDiscriminator(Model):
    """
    2D convolutions won't work due to our time dimension.
    TGAN proposes a discriminator composed of a series of 3D convolutions and singular 2D convolution. From one video it produces a single score.

    The video discriminator judges everything: does this look like a real video? It sees all 32 frames together, so it covers three things:

    It checks	                                        Example of what it punishes
    Appearance: is each frame a clear digit on black?	grey background, blobs, two digits at once, empty frames
    Movement: does the digit move naturally?	        standing still, jumping, moving too fast
    The video as a whole	                            a digit that fades or falls apart along the way

    Nobody programmed these three points. It's only told "these videos are real, those are generated", and it finds whatever differences help it tell them apart.

    Once our discriminator performs inference on some samples the generated scores are then used in the WGAN formulation
    Input: (batch, 32, 64, 64, 3). Output: (batch, 1)
    """
    def __init__(self):
        super().__init__()
        # Each of the first 4 convolutions halves the frames, the height and the width: (32, 64, 64) -> (2, 4, 4). The last one puts the 2 halves of the video together: (1, 4, 4)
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
            Conv3D(512, kernel_size=(2, 1, 1), padding="valid", kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            Reshape((4, 4, 512)) # drop the time dimension, which is 1 by now
        ])
        self.conv2d = Conv2D(1, kernel_size=4, strides=1, padding="valid", kernel_initializer=XavierNormal())

    def call(self, x, training=None):
        return ops.reshape(self.conv2d(self.model3d(x, training=training)), (-1, 1))

class FramePairDiscriminator(Model):
    """
    The second discriminator. It sees only 2 frames of a video, at random times, and judges whether they show the same digit.
    It sees only the difference between its descriptions of two frames. If they match, it's satisfied, whatever they show.
    VideoDiscriminator sees all the 32 frames, but a digit that slowly turns into another one changes so little from frame to frame that it goes unnoticed.

                        What each discriminator sees	What it's good at catching
    TGAN, current one	all 32 frames	                unnatural strokes and movement
    TGAN, new one	    only 2 frames of the video	    a digit that has changed

    1. Discriminator 1 learns to tell real videos from generated ones.
    2. Discriminator 2 learns to tell real pairs of frames from generated pairs. It never sees the rest of the video.

    The discriminators never talk to each other. They meet only in generator's loss, where the gradients add up: one pushes for good movement, the other for keeping the digit. weight sets how much the second one counts.
    Too high, and the videos could freeze, since a digit that doesn't move never changes.

    It is a Siamese network, like SiameseNN.py: the same encoder describes each frame with 256 numbers, and the score depends only on the difference between the 2 descriptions.
    GlobalMaxPooling2D keeps the strongest response of each filter wherever it is in the frame, so the description doesn't depend on where the digit has moved to.
    Real frames of the same digit against real frames of 2 different digits, after 400 training steps: this network tells them apart with an AUC of 0.87.
    A network that takes the 2 frames stacked as one 6-channel image was still guessing after 800 steps (AUC 0.50).
    Input: (batch, 2, 64, 64, 3). Output: (batch, 1)
    """
    def __init__(self):
        super().__init__()
        self.encoder = Sequential([
            Input(shape=(SIZE, SIZE, 3)),
            Conv2D(64, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            LeakyReLU(0.2),
            Conv2D(128, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            Conv2D(256, kernel_size=4, padding="same", strides=2, kernel_initializer=XavierNormal()),
            BatchNormalization(**BATCH_NORM),
            LeakyReLU(0.2),
            GlobalMaxPooling2D()
        ])
        self.head = Sequential([
            Input(shape=(256,)),
            Dense(256, kernel_initializer=XavierNormal()),
            LeakyReLU(0.2),
            Dense(1, kernel_initializer=XavierNormal())
        ])

    def call(self, x, training=None):
        # Both frames go through the encoder as one batch of (batch * 2) images
        codes = self.encoder(ops.reshape(x, (-1, SIZE, SIZE, 3)), training=training)
        codes = ops.reshape(codes, (-1, 2, 256))
        return self.head(ops.abs(codes[:, 0] - codes[:, 1]), training=training)

def RandomFramePairs(videos, key):
    """
    Picks 2 different frames of each video, at random times. Not the first and the last frame: the digit could then change in the middle of the video and change back.
    videos: (batch, 32, 64, 64, 3). Returns (batch, 2, 64, 64, 3)
    """
    batch = videos.shape[0]
    first_key, gap_key = jax.random.split(key)
    first = jax.random.randint(first_key, (batch,), 0, FRAMES)
    second = (first + jax.random.randint(gap_key, (batch,), 1, FRAMES)) % FRAMES # 1 to 31 frames later, starting again at 0 after the last frame, so it's never the same frame
    index = ops.arange(batch)
    return ops.stack([videos[index, first], videos[index, second]], axis=1)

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
        """Returns batch_size videos: (batch_size, 32, 64, 64, 3), with pixels between -1 and 1. The digits are grey, so the 3 colour channels are equal."""
        digit_size = self._digits.shape[1]
        limit = SIZE - digit_size # the furthest that the top-left corner of a digit can go
        digits = self._digits[rng.integers(len(self._digits), size=batch_size)]
        start = rng.uniform(0, limit, (batch_size, 1, 2))     # (row, column) of the top-left corner in the first frame
        speed = rng.uniform(1, 4, (batch_size, 1))            # pixels per frame
        angle = rng.uniform(0, 2 * numpy.pi, (batch_size, 1))
        velocity = numpy.stack([speed * numpy.sin(angle), speed * numpy.cos(angle)], axis=-1) # (batch_size, 1, 2)
        positions = start + velocity * numpy.arange(FRAMES)[None, :, None] # (batch_size, 32, 2), as if there were no edges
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
    32 frames	the length of each video	    not easily: the networks are built for it. The generator turns 1 time step into 32 by doubling it 5 times (1 → 2 → 4 → 8 → 16 → 32), and the discriminator halves it back to 1
    32 videos	the batch size: how many real 	yes, but more needs more GPU memory
                and how many generated videos
                are compared in each training step

    _pair_weight is used to balance the loss ratio of the 2 discriminators:

                                If the generator changes its video slightly, the score changes by
    fake (video discriminator)	0.014
    pair (pair discriminator)	0.044, about 3.2 times as much

    Without a multiplier, changing the video to please the pair discriminator would pay off 3.2 times as much. 
    The generator would mostly do that, and neglect the video discriminator. With the multiplier:

    fake:  1.0 × 0.014 = 0.014
    pair:  0.3 × 0.044 = 0.013     → about equal    
    """
    _title: str = None           # title of the loss history plot, which also names its file
    _output_dir: str = None      # where the videos go
    _model_path: str = None     # saved .h5 files
    _checkpoint_path: str = None # start of the names of the saved models
    _batch_size: int = None
    _parts: int = None           # number of parts that a batch is split into, to use less GPU memory. 1: the whole batch at once. See PARTS at the end of this file
    _epochs: int = None          # total number of epochs, including those of the runs that this one continues
    _steps_per_epoch: int = None # the videos are made on the fly, so an epoch is just a number of steps between two progress reports
    _clip_every: int = None      # number of steps between two singular value clippings
    _data: MovingDigits = None
    _generator: VideoGenerator = None
    _discriminator: VideoDiscriminator = None
    _pair_discriminator: FramePairDiscriminator = None
    _pair_weight: float = None   # weight of the second discriminator's score in the generator's loss
    _g_optimizer = None
    _d_optimizer = None
    _p_optimizer = None
    _learning_rate: float = None
    _variables = None            # the variables of the 3 models and the 3 optimizers, in the order of the state in _MakeTrainStep()
    def __init__(self, title: str, output_dir: str, model_path:str, checkpoint_path: str, batch_size: int, epochs: int, steps_per_epoch: int, learning_rate: float = 5e-5, clip_every: int = 5, pair_weight: float = 0.3, parts: int = 1):
        self._title = title
        self._output_dir = output_dir
        self._model_path = model_path
        self._checkpoint_path = checkpoint_path
        assert batch_size % parts == 0, f"{bcolors.FAIL}The batch size {batch_size} can't be split into {parts} equal parts{bcolors.DEFAULT}" # Remove this line when PARTS = 1
        self._batch_size = batch_size
        self._parts = parts
        self._epochs = epochs
        self._steps_per_epoch = steps_per_epoch
        self._clip_every = clip_every
        self._pair_weight = pair_weight
        self._learning_rate = learning_rate
        self._data = MovingDigits()
        self._generator = VideoGenerator()
        self._discriminator = VideoDiscriminator()
        self._pair_discriminator = FramePairDiscriminator()
        # Run both once to create their weights
        videos = self._generator(numpy.zeros((1, LATENT_DIM), dtype=numpy.float32))
        scores = self._discriminator(videos)
        self._pair_discriminator(videos[:, :2])
        assert videos.shape == (1, FRAMES, SIZE, SIZE, 3), f"{bcolors.FAIL}Wrong shape of the videos: {videos.shape}{bcolors.DEFAULT}"
        assert scores.shape == (1, 1), f"{bcolors.FAIL}Wrong shape of the scores: {scores.shape}{bcolors.DEFAULT}"
        # epsilon: RMSprop divides the gradient by sqrt(average of its square + epsilon), so the default, 1e-7, would hold back the weights whose gradients are smaller than sqrt(1e-7) = 0.0003.
        self._g_optimizer = optimizers.RMSprop(learning_rate, rho=0.99, epsilon=1e-16)
        self._d_optimizer = optimizers.RMSprop(learning_rate, rho=0.99, epsilon=1e-16)
        self._p_optimizer = optimizers.RMSprop(learning_rate, rho=0.99, epsilon=1e-16)
        self._g_optimizer.build(self._generator.trainable_variables)
        self._d_optimizer.build(self._discriminator.trainable_variables)
        self._p_optimizer.build(self._pair_discriminator.trainable_variables)
        self._variables = (self._generator.trainable_variables, self._generator.non_trainable_variables, self._discriminator.trainable_variables, self._discriminator.non_trainable_variables,
                           self._pair_discriminator.trainable_variables, self._pair_discriminator.non_trainable_variables,
                           self._g_optimizer.variables, self._d_optimizer.variables, self._p_optimizer.variables)

    def _CheckpointFiles(self):
        """
        Returns 2 things: {file: model} for the weights of the 3 models, and the file of everything else that is needed to continue the training:
        the number of finished epochs, the losses, the noise vectors of the GIFs and the state of the optimizers.
        """
        weights = {f"{self._model_path}_{name}.weights.h5": model for name, model in
                   (("generator", self._generator), ("discriminator", self._discriminator), ("pair_discriminator", self._pair_discriminator))}
        return weights, f"{self._checkpoint_path}.npz"

    def SaveCheckpoint(self, losses, z):
        """
        losses: one (generator, discriminator, pair discriminator) loss for each finished epoch
        z: the noise vectors of the GIFs
        Every file is written under a temporary name and then renamed, so a crash while saving never leaves a broken file.
        """
        weights, checkpoint_path = self._CheckpointFiles()
        for path, model in weights.items():
            temporary = path.replace(".weights.h5", "_tmp.weights.h5")
            model.save_weights(temporary)
            os.replace(temporary, path)
        optimizer_state = {f"{name}/{i:03d}": numpy.asarray(v.value) for name, optimizer in self._Optimizers().items() for i, v in enumerate(optimizer.variables)}
        temporary = checkpoint_path.replace(".npz", "_tmp.npz")
        numpy.savez(temporary, losses=numpy.asarray(losses, dtype=numpy.float32), z=z, **optimizer_state)
        os.replace(temporary, checkpoint_path)

    def LoadCheckpoint(self):
        """
        Restores what SaveCheckpoint() saved. Returns (losses, z)
        """
        weights, training = self._CheckpointFiles()
        for path, model in weights.items():
            model.load_weights(path)
        with numpy.load(training) as data:
            for name, optimizer in self._Optimizers().items():
                for i, v in enumerate(optimizer.variables):
                    v.assign(data[f"{name}/{i:03d}"])
                optimizer.learning_rate = self._learning_rate # it is saved with the optimizer, but the value given to this run counts
            losses, z = [tuple(l) for l in data["losses"].tolist()], data["z"]
        print(f"Resumed from {training}: {len(losses)} epochs done")
        return losses, z

    def _Optimizers(self):
        return {"g_optimizer": self._g_optimizer, "d_optimizer": self._d_optimizer, "p_optimizer": self._p_optimizer}

    def _DiscriminatorLoss(self, real, fake):
        """
        real, fake: the discriminator's scores of the real and the generated videos. It learns to score the real ones high and the generated ones low.
        This is the only place where the ground truth is used. There are no labels such as "this is a 7". The only truth is "this batch is real, that batch is generated", 
        and the code knows that because it made the two batches separately.
        """
        return -ops.mean(real) + ops.mean(fake) # real scores should go up, generated scores down

    def _GeneratorLoss(self, fake, pair):
        """
        fake: the first discriminator's scores of the generated videos
        pair: the second discriminator's scores of 2 frames of each generated video
        The generator learns to make videos with a high score from both. The gradients of the 2 terms add up: one pushes for realistic videos, the other for keeping the digit.
        """
        return -ops.mean(fake) - self._pair_weight * ops.mean(pair) # both scores should go up

    def _MakeTrainStep(self):
        """
        Builds a jitted, stateless JAX training step: one update of each discriminator with the same videos, then one generator update with new noise.
        State: the values of the variables of the 3 models and their optimizers, and a random key for the noise and the frame pairs.

        Only the discriminators' sign means something. The generator's sign on its own doesn't.

        Discriminator loss (both of them) = average score of generated videos - average score of real videos

        Sign	    Meaning
        Negative	real videos score higher. It's doing its job, so this is normal
        0	        it can't tell them apart: the generator is very good, or the discriminator very weak
        Positive	generated videos score higher: it's getting it wrong. Fine for a moment at the start, bad if it stays

        The size is the gap between the two. For example, -0.20 means real videos score 0.20 higher on average. So moving from -0.24 towards 0 is good news for the generator.

        Generator loss = -(average score of generated videos), from the first discriminator, plus 0.3 × the same from the second

        Sign	    Meaning
        Positive	generated videos have a negative score on average
        Negative	generated videos have a positive score on average

        That sounds like "bad" and "good", but it isn't, because the scores have no fixed zero point. An example:

                Real score	Generated score	Discriminator loss	Generator loss (one discriminator)
        Case A	0.5     	0.3	            -0.2	            -0.3
        Case B	0.1	        -0.1	        -0.2	            +0.1

        In both cases, the generated videos are exactly as far behind the real ones: 0.2. But the generator's loss has a different sign, only because the discriminator's scores are all 0.4 higher in case A. 
        Nothing in the training holds those scores in place, so they can drift.

        So in the plots:
        1. Watch the discriminator losses: are they moving towards 0?
        2. Don't read much into the generator's loss. When yours fell from 0.22 to 0.01, and if it now goes below 0, crossing 0 isn't a milestone.
        3. Trust the GIFs most. A loss can approach 0 because the videos improve, or because the discriminator stopped learning. Only the pictures tell you which.        
        """
        generator, discriminator, pair_discriminator = self._generator, self._discriminator, self._pair_discriminator

        def split(x):
            """
            This is only needed for PARTS > 1
            (batch, ...) -> (parts, batch / parts, ...)
            """
            return ops.reshape(x, (self._parts, -1) + x.shape[1:])

        def mean_gradients(loss_function, weights, other, *inputs):
            """
            This is only needed for PARTS > 1
            The loss and its gradients with respect to the weights, averaged over the parts of the batch. jax.lax.scan does the parts one after the other,
            so the GPU memory only has to hold the intermediate results of one part. The weights are updated once, with the average, as with the whole batch at once.
            The only difference is batch normalization, which uses the mean and variance of each part.
            """
            def one_part(carry, part):
                total, other = carry
                (loss, other), grads = jax.value_and_grad(loss_function, has_aux=True)(weights, other, *part)
                return (jax.tree.map(ops.add, total, grads), other), loss
            zeros = jax.tree.map(ops.zeros_like, weights)
            (total, other), losses = jax.lax.scan(one_part, (zeros, other), tuple(split(x) for x in inputs))
            return ops.mean(losses), other, jax.tree.map(lambda g: g / self._parts, total)

        def gradients(loss_function, weights, other, *inputs):
            """
            This replaces mean_gradients when PARTS == 1 with GPU of larger VRAM.
            The loss and its gradients with respect to the weights
            """
            (loss, other), grads = jax.value_and_grad(loss_function, has_aux=True)(weights, other, *inputs)
            return loss, other, grads
        
        def discriminator_loss(model):
            """The same loss for both discriminators. They differ only in what they are given: whole videos, or 2 frames of each."""
            def loss(weights, other, real_input, fake_input):
                real, other = model.stateless_call(weights, other, real_input, training=True) # scores of the real videos
                fake, other = model.stateless_call(weights, other, fake_input, training=True) # scores of the generated videos
                return self._DiscriminatorLoss(real, fake), other
            return loss

        def generate(g_weights, g_other, z):
            def one_part(g_other, z):
                fakes, g_other = generator.stateless_call(g_weights, g_other, z, training=True)
                return g_other, fakes
            g_other, fakes = jax.lax.scan(one_part, g_other, split(z))
            return ops.reshape(fakes, (-1,) + fakes.shape[2:]), g_other

        def step(state, videos):
            g_weights, g_other, d_weights, d_other, p_weights, p_other, g_opt, d_opt, p_opt, key = state
            key, d_key, g_key, real_key, fake_key, pair_key = jax.random.split(key, 6)
            noise = lambda k: jax.random.uniform(k, (videos.shape[0], LATENT_DIM), minval=-1, maxval=1)
            # fakes, g_other = generator.stateless_call(g_weights, g_other, noise(d_key), training=True) # generated videos, from noise. Use this line when PARTS = 1
            fakes, g_other = generate(g_weights, g_other, noise(d_key)) # generated videos, from noise

            # Each discriminator learns on its own, from its own loss. They only meet in the generator's loss.
            # d_loss, d_other, grads = gradients(discriminator_loss(discriminator), d_weights, d_other, videos, fakes) # Use this line when PARTS = 1
            d_loss, d_other, grads = mean_gradients(discriminator_loss(discriminator), d_weights, d_other, videos, fakes)
            d_weights, d_opt = self._d_optimizer.stateless_apply(d_opt, grads, d_weights)
            # p_loss, p_other, grads = gradients(discriminator_loss(pair_discriminator), p_weights, p_other, RandomFramePairs(videos, real_key), RandomFramePairs(fakes, fake_key))  # Use this line when PARTS = 1
            p_loss, p_other, grads = mean_gradients(discriminator_loss(pair_discriminator), p_weights, p_other, RandomFramePairs(videos, real_key), RandomFramePairs(fakes, fake_key))
            p_weights, p_opt = self._p_optimizer.stateless_apply(p_opt, grads, p_weights)

            def generator_loss(g_weights, other, z, pair_key):
                g_other, d_other, p_other = other
                fakes, g_other = generator.stateless_call(g_weights, g_other, z, training=True)
                fake, d_other = discriminator.stateless_call(d_weights, d_other, fakes, training=True)
                # pair, p_other = pair_discriminator.stateless_call(p_weights, p_other, RandomFramePairs(fakes, pair_key), training=True) # Use this line when PARTS = 1
                pair, p_other = pair_discriminator.stateless_call(p_weights, p_other, RandomFramePairs(fakes, pair_key[0]), training=True)
                return self._GeneratorLoss(fake, pair), (g_other, d_other, p_other)
            # g_loss, (g_other, d_other, p_other), grads = gradients(generator_loss, g_weights, (g_other, d_other, p_other), noise(g_key), pair_key) # Use this line when PARTS = 1
            g_loss, (g_other, d_other, p_other), grads = mean_gradients(generator_loss, g_weights, (g_other, d_other, p_other), noise(g_key), jax.random.split(pair_key, self._parts))
            g_weights, g_opt = self._g_optimizer.stateless_apply(g_opt, grads, g_weights)
            return (g_weights, g_other, d_weights, d_other, p_weights, p_other, g_opt, d_opt, p_opt, key), g_loss, d_loss, p_loss

        # donate_argnums=0 lets JAX reuse the memory of the old state for the new one.
        return jax.jit(step, donate_argnums=0)

    def _MakeClipStep(self, discriminator):
        """
        Builds a jitted function that applies singular value clipping (SVC) to the weights of a discriminator.
        The WGAN losses only work if the discriminator's score can't change too steeply (1-Lipschitz). Otherwise the discriminator can lower its loss forever by making its scores larger.
        A layer multiplies its input by a weight matrix, whose largest singular value is the most that it can stretch an input. SVC lowers every singular value above 1 to 1.
        Batch normalization also stretches: it divides by the standard deviation of its input and multiplies by gamma. So gamma is kept between 0.01 and 1 times that standard deviation.
        """
        weights, other = discriminator.trainable_variables, discriminator.non_trainable_variables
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

    def Train(self, resume: bool = True):
        """
        After each epoch, saves a GIF of 16 videos made from the same 16 noise vectors, so the GIFs differ only by what the generator has learned, and saves a checkpoint.
        resume: continue from the checkpoint if there is one, with the next epoch and the same noise vectors, until self._epochs epochs are done in total. False: start from scratch.
        """
        print(f"\n=== {self.Train.__name__} ===")
        losses = [] # (generator, discriminator, pair discriminator) of each epoch
        z = rng.uniform(-1, 1, (16, LATENT_DIM)).astype(numpy.float32)
        weights, checkpoint_path = self._CheckpointFiles()
        if resume:
            if Path(checkpoint_path).exists():
                losses, z = self.LoadCheckpoint()
            elif any(Path(path).exists() for path in weights):
                raise SystemExit(f"{bcolors.FAIL}Found trained models but no checkpoint {checkpoint_path}. Training from scratch would overwrite them. Move the models away first, or call Train(resume=False).{bcolors.DEFAULT}")
        if len(losses) >= self._epochs:
            print(f"All the {self._epochs} epochs are done already. Increase the number of epochs to train more.")
            return
        train_step, clip_step, clip_pair_step = self._MakeTrainStep(), self._MakeClipStep(self._discriminator), self._MakeClipStep(self._pair_discriminator)
        state = tuple([v.value for v in group] for group in self._variables) + (jax.random.key(int(rng.integers(2 ** 31))),)
        step = 0
        for epoch in range(len(losses) + 1, self._epochs + 1):
            start = time.time()
            epoch_losses = []
            for _ in tqdm(range(self._steps_per_epoch), desc=f"Epoch {epoch}/{self._epochs}", leave=False):
                # makes 32 real videos and passes them to the training step:
                state, g_loss, d_loss, p_loss = train_step(state, self._data.Batch(self._batch_size))
                # float() waits for the step to finish. Without it, JAX would already queue the next steps, whose videos take GPU memory too
                epoch_losses.append((float(g_loss), float(d_loss), float(p_loss)))
                if step % self._clip_every == 0:
                    state = (*state[:2], clip_step(state[2], state[3]), state[3], clip_pair_step(state[4], state[5]), *state[5:])
                step += 1
            losses.append(tuple(numpy.mean(numpy.asarray(epoch_losses), axis=0)))
            # Write the trained values back into the Keras variables, for the GIF and the checkpoint
            for group, values in zip(self._variables, state):
                for variable, value in zip(group, values):
                    variable.assign(value)
            GenerateSamples(self._generator, z, f"{self._output_dir}/TGAN_epoch_{epoch:04d}.gif")
            self.SaveCheckpoint(losses, z)
            g_loss, d_loss, p_loss = losses[-1]
            print(f"Epoch {epoch}: {time.time() - start:.1f}s, Generator Loss: {g_loss:.4f}, Discriminator Loss: {d_loss:.4f}, Pair Discriminator Loss: {p_loss:.4f}")
        g_losses, d_losses, p_losses = zip(*losses)
        PlotGANLossHistory(self._title, g_losses, d_losses, disc_label="Video Discriminator Loss", more_losses={"Pair Discriminator Loss": p_losses})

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
    # fps=8 is the playback speed (frames per second), and 32 is the number of frames in the video. They don't need to match.
    # The number of frames comes from list(grid), which has 32 pictures. All 32 are in the GIF.
    # fps=8 only says how long each picture stays on the screen: 1/8 of a second.
    # So the GIF lasts 32 frames ÷ 8 frames per second = 4 seconds, then repeats.
    ImageSequenceClip(list(grid), fps=8).write_gif(path, fps=8, logger=None)

if __name__ == "__main__":
    BATCH_SIZE = 32
    # PARTS exists only to save GPU memory: a batch is processed in PARTS equal parts, one after the other, and their gradients are averaged before the weights are updated.
    # On a GPU with more memory, set PARTS = 1 to process the whole batch at once. Nothing else has to change.
    # Memory that a training step needs for 32 videos of 32 frames (measured on the CPU, the GPU may need a little more):
    #   PARTS   memory   GPU
    #   1       3.4 GB   at least 6 GB, because InitializeGPU() lets JAX use 75% of the GPU memory. An RTX A2000 with 4 GB ran out of memory, even when JAX could use 95%
    #   2       1.8 GB   4 GB
    #   4       1.0 GB   for a larger BATCH_SIZE or more FRAMES
    # The memory grows in proportion to BATCH_SIZE / PARTS and to FRAMES. BATCH_SIZE must be a multiple of PARTS.
    # Don't make the parts too small: batch normalization uses the mean and variance of each part, and with 1 video in a part the generator learns nothing.
    PARTS = 2 # Split the training batch to PARTS in order to use more frames or a larger batch.
    EPOCHS = 60 # in total. Run again with a higher number to continue the training
    STEPS_PER_EPOCH = 500
    output_dir = f"output/TGAN_{FRAMES}_frames"
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(parents=True, exist_ok=True)
    InitializeGPU()
    tgan = TGAN(f"TGAN Moving Digits {FRAMES} frames", output_dir, f"models/TGAN_{FRAMES}_frames", f"checkpoints/TGAN_{FRAMES}_frames", BATCH_SIZE, EPOCHS, STEPS_PER_EPOCH, parts=PARTS)
    # what the generated videos should look like. No neural network is involved in this file, and the training doesn't read it. 
    # It's only there for you, to compare with the generator's results:
    SaveVideoGrid(tgan._data.Batch(16), 4, f"{output_dir}/TGAN_real.gif")
    tgan.Train()
