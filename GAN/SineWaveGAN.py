import matplotlib.pyplot as plt, os, time, math
# The training step is written for JAX (stateless calls, jax.vjp, jax.jit). TensorFlow is used only by the data pipeline (tf.data).
# The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
# Share of GPU memory JAX reserves up front (utils.GPU.InitializeGPU's default is 0.75). An exported value wins.
# On a 4 GiB GPU, 0.85 reserves 3.4 GiB and leaves room for the driver and the CUDA/cuDNN workspaces outside JAX's pool.
# JAX reads this when it first uses the GPU, so it must be set before any model is built.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
import numpy, keras, jax
if keras.config.backend() != "jax":
    raise RuntimeError(f"SineWaveGAN needs the JAX Keras backend, but keras was already imported with '{keras.config.backend()}'. "
                       "Import GAN.SineWaveGAN before anything else that imports keras, or export KERAS_BACKEND=jax.")
import tensorflow as tf # tf.data only
from tqdm import tqdm
from pathlib import Path
from keras import ops
from keras.models import Sequential
from keras.layers import Input, Dropout, Dense
from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from utils.Image import CreateGIF
from utils.FigureUtils import SaveOrShow
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotGANLossHistory
# numpy.random.Generator in full: this module's Generator class (the GAN's generator) would hide it
rng = numpy.random.Generator(numpy.random.PCG64DXSM())
# https://jonathan-hui.medium.com/gan-how-to-measure-gan-performance-64b988c47732
class Discriminator():
    _samples: int = None
    model = None
    _cross_entropy = None
    optimizer = None
    def __init__(self, samples: int):
        """
        Multilayer Perceptron NN defined in a sequential way using Sequential()
        The input is two-dimensional, and the first hidden layer is composed of 256 neurons with ReLU activation.
        The second and third hidden layers are composed of 128 and 64 neurons, respectively, with ReLU activation.
        The output is composed of a single neuron with sigmoidal activation to represent a probability.
        L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
        L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
                                  Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
                                  Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
        L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
                                  Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
                                  Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
        """
        self._samples = samples
        self.model = Sequential([
            Input(shape=(self._samples, 2)),
            Dense(256, activation='relu', name="L1"), # Densely connected, or fully connected
            Dropout(0.3),
            Dense(128, activation='relu', name="L2"),
            Dropout(0.3),
            Dense(64, activation='relu', name="L3"),
            Dropout(0.3),
            Dense(1, activation='linear', name="L4")]) # Just compute z. Puts both the activation function g(z) and cross entropy loss into the specification of the loss function below. This gives less roundoff error.
        """
        In TensorFlow Keras, the from_logits argument in cross-entropy loss functions determines how the input predictions are interpreted. When from_logits=True, the loss function expects raw, unscaled output values (logits) from the model's last layer. 
        These logits are then internally converted into probabilities using the sigmoid or softmax function before calculating the cross-entropy loss. Conversely, when from_logits=False, the loss function assumes that the input predictions are already probabilities, typically obtained by applying a sigmoid or softmax activation function in the model's output layer.
        Using from_logits=True can offer numerical stability and potentially improve training, as it avoids the repeated application of the sigmoid or softmax function, which can lead to precision errors. 
        It is crucial to match the from_logits setting with the model's output activation to ensure correct loss calculation and effective training.
        More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
        In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
        logit = z. from_logits=True gives Tensorflow more flexibility in terms of how to compute this and whether or not it wants to compute g(z) explicitly. TensorFlow will compute z as an intermediate value, but it can rearrange terms to make this become computed more accurately with a little but less numerical roundoff error.
        """
        self._cross_entropy = BinaryCrossentropy(from_logits=True) # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) 
        self.optimizer = Adam(1e-4) # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.

    def forward(self, input, training: bool):
        """
        Function for completing a forward pass of the discriminator: Given an image tensor, returns a 1-dimension tensor representing fake/real.
        Parameters:
            image: a flattened image tensor with dimension (im_chan)
        """
        return self.model(input, training=training)

    def loss(self, real, fake):
        """
        This method quantifies how well the discriminator is able to distinguish real images from fakes. It compares the discriminator's predictions on real images to an array of 1s, 
        and the discriminator's predictions on fake (generated) images to an array of 0s.
        """
        real_loss = self._cross_entropy(ops.ones_like(real), real)
        fake_loss = self._cross_entropy(ops.zeros_like(fake), fake)
        return real_loss + fake_loss

class Generator():
    """
    The generator’s input is noise with the same shape as a batch of training data, (100 waves, 1,024 points, 2). Each point of the noise is an (x, y) pair:

    x is uniform from 0 to 2π, the same range as the training data.
    y is Gaussian noise, scaled by a factor drawn uniformly from 0.1 to 0.9, once per wave.
    The generator’s job is to move every noise point onto the sine curve: it learns a function that turns each (x, y) into a point near (x̃, sin(x̃)), with no more spread than the training data. 
    The discriminator never sees the noise. It sees only the generated points, and its feedback through the generator’s loss is what pushes them toward the curve.

    Takes samples from a latent space as its input and generates data resembling data in the training dataset.
    Use NN as multilayer perceptron.
    """
    _samples: int = None
    model = None
    _cross_entropy = None
    optimizer = None
    def __init__(self, samples: int):
        """
        self.model = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
        L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
        L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
                                  Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
                                  Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
        L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
                                  Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
                                  Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
        """
        self._samples = samples
        self.model = Sequential([
                Input(shape=(self._samples,2)),
                Dense(16, activation='relu', name="L1"),
                Dense(32, activation='relu', name="L2"),
                # Just compute z. Puts both the activation function g(z) and cross entropy loss into the specification of the loss function below. This gives less roundoff error.
                # The output will consist of a vector with two elements that can be any value ranging from negative infinity to infinity, which will represent (x̃₁, x̃₂).
                Dense(2, name="L3")]) # Linear activation ("pass-through") if not specified
        print(f"Generator L3 output shape: {self.model.output_shape}")
        assert self.model.output_shape == (None, self._samples, 2)
        """
        In TensorFlow Keras, the from_logits argument in cross-entropy loss functions determines how the input predictions are interpreted. When from_logits=True, the loss function expects raw, unscaled output values (logits) from the model's last layer. 
        These logits are then internally converted into probabilities using the sigmoid or softmax function before calculating the cross-entropy loss. Conversely, when from_logits=False, the loss function assumes that the input predictions are already probabilities, typically obtained by applying a sigmoid or softmax activation function in the model's output layer.
        Using from_logits=True can offer numerical stability and potentially improve training, as it avoids the repeated application of the sigmoid or softmax function, which can lead to precision errors. 
        It is crucial to match the from_logits setting with the model's output activation to ensure correct loss calculation and effective training.
        More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
        In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
        logit = z. from_logits=True gives Tensorflow more flexibility in terms of how to compute this and whether or not it wants to compute g(z) explicitly. TensorFlow will compute z as an intermediate value, but it can rearrange terms to make this become computed more accurately with a little but less numerical roundoff error.
        """
        self._cross_entropy = BinaryCrossentropy(from_logits=True) # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) 
        self.optimizer = Adam(1e-4) # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.

    def forward(self, input, training: bool):
        """
        Function for completing a forward pass of the generator: Given a noise tensor, returns generated images.
        Parameters:
            noise: a noise tensor with dimensions (n_samples, z_dim)
        """
        return self.model(input, training = training)

    def loss(self, real, fake):
        """
        This method quantifies how well the generator fools the discriminator. It compares the discriminator's predictions on fake (generated) data to an array of 1s, the label for real data.
        The loss is low when the discriminator takes the fake data for real. For each fake point, it's -ln(sigmoid(z)) = -ln D(G(noise)), where z is the discriminator's output (a logit).
        This is the non-saturating form of the generator loss. The original GAN game minimizes ln(1 - D(G(noise))) instead, which gives almost no gradient early on, when the discriminator easily rejects the fakes and D(G(noise)) is near 0.
        real is not used: the generator's loss depends only on the discriminator's predictions on the fake data.
        """
        return self._cross_entropy(ops.ones_like(fake), fake)

class SineWaveGAN():
    """
    https://realpython.com/generative-adversarial-networks/
    What Are Generative Adversarial Networks?
    Generative adversarial networks are machine learning systems that can learn to mimic a given distribution of data. They were first proposed in a 2014 NeurIPS paper by deep learning expert Ian Goodfellow and his colleagues.

    GANs consist of two neural networks, one trained to generate data and the other trained to distinguish fake data from real data (hence the “adversarial” nature of the model). Although the idea of a structure to generate data isn’t new, when it comes to image and video generation, GANs have provided impressive results such as:

    Style transfer using CycleGAN, which can perform a number of convincing style transformations on images
    Generation of human faces with StyleGAN, as demonstrated on the website This Person Does Not Exist
    Structures that generate data, including GANs, are considered generative models in contrast to the more widely studied discriminative 
    """
    _num_sine_waves: int = None
    _samples: int = None
    _generator: Generator = None
    _discriminator: Discriminator = None
    def __init__(self, num_sine_waves:int, batch_size:int, samples:int, epochs:int, checkpoint_path: str):
        self._num_sine_waves = num_sine_waves
        self._batch_size = batch_size
        self._samples = samples
        self._epochs = epochs
        self._noise_dim = 100
        self._checkpoint_path = checkpoint_path
        self._discriminator = Discriminator(self._samples)
        self._generator = Generator(self._samples)
        for model in (self._generator, self._discriminator):
            # build() creates the optimizer's variables (moments, iteration count), which the stateless training step carries
            model.optimizer.build(model.model.trainable_variables)
        self._train_step = self._MakeTrainStep()

    def _MakeTrainStep(self):
        """
        Builds a jitted, stateless JAX training step.
        The training loop begins with generator receiving random noise as input, and produces fake data. The discriminator is then used to classify real data (drawn from the training set) and the fake data produced by the generator.
        The loss is calculated for each of these models, and the gradients are used to update the generator and discriminator.
        Under JAX, Keras variables can't be changed inside a jitted function, so the step takes the values of all the variables (the state) and returns their new values.
        State: (generator weights, generator non-trainable variables, discriminator weights, discriminator non-trainable variables (the Dropout layers' random seeds),
                generator optimizer variables, discriminator optimizer variables, random key for the noise)
        """
        generator, discriminator = self._generator, self._discriminator
        samples = self._samples

        def losses(g_weights, d_weights, g_other, d_other, data_batch, noise):
            generated, g_other = generator.model.stateless_call(g_weights, g_other, noise, training=True)
            real_output, d_other = discriminator.model.stateless_call(d_weights, d_other, data_batch, training=True)
            fake_output, d_other = discriminator.model.stateless_call(d_weights, d_other, generated, training=True)
            gen_loss = generator.loss(real_output, fake_output)
            disc_loss = discriminator.loss(real_output, fake_output)
            return (gen_loss, disc_loss), (g_other, d_other)

        def step(state, data_batch):
            """
            Fresh noise for every wave of the batch, every step: the x values uniform in [0, 2π), the y values normal, with a standard deviation from 0.1 to 0.9 per wave
            Inside the training step: state carries a JAX random key, split into new keys at every step
            The noise is drawn inside the jitted training step with jax.random, so every wave of every batch gets fresh noise at every step:
            JAX random functions are pure: the same key always gives the same numbers.
            So the step splits its key into 4 new ones at every call, uses 3 of them for the noise, and returns the fourth in its state for the next step.
            """
            g_weights, g_other, d_weights, d_other, g_opt, d_opt, key = state
            # NumPy's rng has hidden internal state. Every call advances it, which is why two calls give different numbers. 
            # A jitted JAX function can't change hidden state (it can only compute outputs from inputs), so JAX has no hidden random state. 
            # Instead, every random function takes a key argument, and the same key always gives the same numbers.
            # To get different numbers, you need different keys. jax.random.split(key, 4) turns one key into 4 new, independent keys, deterministically from the old one:
            #
            # Key	                                    Used for
            # x_key	                                    the x values
            # scale_key	                                one scale per wave
            # y_key	                                    the Gaussian part of the y values
            # key (the first one, overwriting the old)	nothing here: it goes back into state, so the next step can split it again
            #
            # Each draw needs its own key, so that the x values, the scales and the y values are independent of one another. 
            # The old key is never used again, so every step's noise is different.
            key, x_key, scale_key, y_key = jax.random.split(key, 4)
            batch = data_batch.shape[0]
            # 2. The shapes: one wave = one row
            #
            # With batch = 100 waves and samples = 1,024 points:
            #
            # Draw	                                                Shape	        What it is
            # jax.random.uniform(x_key, (batch, samples), 0, 2π)	(100, 1024)	    an x for every point of every wave
            # jax.random.uniform(scale_key, (batch, 1), 0.1, 0.9)	(100, 1)	    one scale per wave
            # jax.random.normal(y_key, (batch, samples))	        (100, 1024)	    a standard normal number for every point
            # scale × normal	                                    (100, 1024)	    y: the (100, 1) column is broadcast across the 1,024 points, so all the points of a wave share that wave's scale
            # ops.stack([x, y], axis=-1)	                        (100, 1024, 2)	pairs each point's x and y on a new last axis, matching the training data's shape
            #
            # The (batch, 1) shape is the part that's easy to miss: because the second axis has size 1, it stretches across all 1,024 points when multiplied. 
            # Some waves get a narrow band of noise (scale near 0.1), others a wide one (near 0.9).
            #
            # Uniform: every value in the range is equally likely. rng.random(...) in the old code draws uniformly from [0, 1):
            #
            # Every number is between 0 and 1. 0.03, 0.5 and 0.97 are all equally likely, and nothing is negative or above 1.
            # The average is 0.5, so all 100 noise values of an image are positive, centred on 0.5.
            # The spread (standard deviation) is about 0.29.
            #
            # Normal (Gaussian): the bell curve. jax.random.normal(...) draws from the standard normal, with mean 0 and standard deviation 1:
            #
            # Values near 0 are the most likely, and the further a value is from 0, the less likely it is.
            # About 68% of values fall between −1 and +1, about 95% between −2 and +2, and about 99.7% between −3 and +3.
            # There's no hard limit, but a value beyond ±4 is very rare, about 6 in 100,000.
            # Values are negative and positive equally often.
            #
            # In this module, both distributions are used.
            # Its noise is shaped like its training data, as pairs of (x, y) points, and each half of a pair comes from a different distribution. From the training step:
            # x: uniform on [0, 2π). Every position along one period of the sine wave is equally likely.
            # y: normal, scaled. A standard normal value for every point, multiplied by one scale per wave. The scale is itself uniform on [0.1, 0.9), so each wave's y values have a standard deviation between 0.1 and 0.9.
            # The generator's input noise is only its starting material. The generator learns to remove the spread, whatever its size, and produce a sine curve with the real data's small jitter. 
            # Wide or narrow input noise doesn't change the target.
            noise = ops.stack([jax.random.uniform(x_key, (batch, samples), minval=0, maxval=2 * math.pi),
                               jax.random.uniform(scale_key, (batch, 1), minval=0.1, maxval=0.9) * jax.random.normal(y_key, (batch, samples))], axis=-1)
            # One forward pass. Then the generator loss is differentiated with respect to the generator's weights, and the discriminator loss with respect to the discriminator's.
            # As with the 2 GradientTapes this replaces, both gradients come from the same pass, before either model is updated.
            (gen_loss, disc_loss), vjp, (g_other, d_other) = jax.vjp(
                lambda g, d: losses(g, d, g_other, d_other, data_batch, noise), g_weights, d_weights, has_aux=True)
            g_grads, _ = vjp((ops.ones_like(gen_loss), ops.zeros_like(disc_loss)))
            _, d_grads = vjp((ops.zeros_like(gen_loss), ops.ones_like(disc_loss)))
            g_weights, g_opt = generator.optimizer.stateless_apply(g_opt, g_grads, g_weights)
            d_weights, d_opt = discriminator.optimizer.stateless_apply(d_opt, d_grads, d_weights)
            return (g_weights, g_other, d_weights, d_other, g_opt, d_opt, key), gen_loss, disc_loss

        self._state_variables = (generator.model.trainable_variables, generator.model.non_trainable_variables,
                                 discriminator.model.trainable_variables, discriminator.model.non_trainable_variables,
                                 generator.optimizer.variables, discriminator.optimizer.variables)
        # jax.jit compiles the whole step, both models’ forward and backward passes and both optimizer updates, into one XLA program for the GPU. 
        # donate_argnums=0 lets JAX reuse the memory of the old state for the new one.
        return jax.jit(step, donate_argnums=0)

    def _GetState(self):
        """
        The current values of the models' and optimizers' variables, and a new random key for the noise
        """
        return tuple([v.value for v in group] for group in self._state_variables) + (jax.random.key(int(rng.integers(2 ** 31))),)

    def _SetState(self, state):
        """
        Writes the trained values back into the Keras variables, so that forward() and save() use them
        """
        for group, values in zip(self._state_variables, state[:-1]):
            for variable, value in zip(group, values):
                variable.assign(value)

    def Train(self):
        """
        The training loop begins with generator receiving a random seed as input. That seed is used to produce an image. 
        The discriminator is then used to classify real images (drawn from the training set) and fakes images (produced by the generator). 
        The loss is calculated for each of these models, and the gradients are used to update the generator and discriminator.

        The training loop carries the state from step to step. After each epoch, it writes the trained values back into the Keras variables, 
        so that the generator can draw the epoch’s image and the models can be saved:

        Reuse this seed overtime so that it's easier to visualize progress in the animated GIF
        A separate, fixed noise sample, the seed, is drawn once before training. After each epoch, the generator turns that same seed into a wave, 
        and the images are saved and combined into a GIF. Because the input never changes, the frames show only what the generator has learned.
        The noise distribution is part of what the generator learns. A generator trained on normal noise has to be given normal noise when generating, and the same goes for uniform.
        """
        seed = numpy.empty((1, self._samples, 2))
        seed[0,:,0] = rng.uniform(low=0, high=(2 * math.pi), size=self._samples)
        seed[:,:,1] = rng.uniform(low=0.1, high=0.9) * rng.standard_normal(seed[0,:,0].shape[0])
        gen_losses = []
        disc_losses = []
        state = self._GetState()
        for epoch in tqdm(range(self._epochs)):
            start = time.time()
            ave_gen_loss = 0
            ave_disc_loss = 0
            count = 0
            for data_batch in self._batch_dataset.as_numpy_iterator():
                state, gen_loss, disc_loss = self._train_step(state, data_batch)
                count += 1
                ave_gen_loss += float(gen_loss)
                ave_disc_loss += float(disc_loss)
            self._SetState(state)

            # Produce images for the GIF as you go
            # The GIF seed uses the same recipe with NumPy (rng.uniform for x and for the scale, rng.standard_normal for y).
            self._save_images(self._generator.forward(seed, training=False), f"Generated Image at Epoch {epoch + 1}", f'sinewave_gan_epoch_{epoch+1:04d}.png')

            # Save the models every 15 epochs
            if (epoch + 1) % 15 == 0:
                self._generator.model.save(f"{self._checkpoint_path}_generator.keras")
                self._discriminator.model.save(f"{self._checkpoint_path}_discriminator.keras")

            ave_gen_loss /= count
            ave_disc_loss /= count
            gen_losses.append(ave_gen_loss)
            disc_losses.append(ave_disc_loss)
            # tqdm.write(), not print(): it clears the progress bar, prints the line, and redraws the bar below it. print() would append the line to the end of the bar
            tqdm.write(f"Epoch {epoch + 1}: {time.time()-start:.1f}s, Generator Loss: {ave_gen_loss:.4f}, Discriminator Loss: {ave_disc_loss:.4f}")

        PlotGANLossHistory("Sine Wave GAN", gen_losses, disc_losses)

    def _save_images(self, data, title:str, filename: str):
        # Notice `training` is set to False. This is so all layers forward in inference mode (batchnorm).
        #print(f"save_images data.shape: {data.shape}, ndim: {data.ndim}") # data.shape: (1, 1024, 2), ndim: 3
        plt.plot(data[0, :, 0], data[0, :, 1], ".", color="blue")
        plt.suptitle(title, fontsize=22, fontweight="bold")
        plt.savefig(f"output/SineWaveGAN/{filename}")
        plt.close()

    def _ShowSineWaves(self, data):
        fig, axes = plt.subplots(3,3, layout="constrained", figsize=(10,10))
        for i, ax in enumerate(axes.flat):
            index = rng.choice(len(data))
            ax.plot(data[index, :, 0], data[index, :, 1], ".", color="blue")
            ax.set_axis_off()
        fig.suptitle("Noisy Sine Waves", fontsize=22, fontweight="bold")
        SaveOrShow(fig, "output/SineWaveGAN/NoisySineWaves.png")

    def PrepareTrainingData(self):
        """
        The training data is composed of pairs (x₁, x₂) so that x₂ consists of the value of the sine of x₁ for x₁ in the interval from 0 to 2π.
        """
        dataset = numpy.empty((self._num_sine_waves, self._samples, 2))
        for i in range(self._num_sine_waves):
            dataset[i, :, 0] = rng.uniform(low=0, high=(2 * math.pi), size = self._samples)
            #dataset[i, :, 1] = numpy.sin(dataset[i, :, 0]) + (rng.uniform(low=0.1, high=0.9) * rng.standard_normal(dataset[i, :, 0].shape[0])) Fails to converge when large multiplier values
            # The real data's jitter defines what the generator must learn to produce. Large jitter makes the target barely look like a sine wave, so a smaller, fixed amount gives a clear target.
            dataset[i, :, 1] = numpy.sin(dataset[i, :, 0]) + (0.1 * rng.standard_normal(dataset[i, :, 0].shape[0]))
        self._ShowSineWaves(dataset)
        assert dataset.shape == (self._num_sine_waves, self._samples, 2)
        print(f"dataset type: {type(dataset)}, shape: {dataset.shape}") # <class 'numpy.ndarray'>, shape: (10000, 1024, 2)
        # float32: JAX computes in 32 bits by default, and the generator's output is float32
        self._batch_dataset = tf.data.Dataset.from_tensor_slices(tf.constant(dataset, dtype=tf.float32)).cache().shuffle(self._num_sine_waves, reshuffle_each_iteration=True).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE) # batches of shape (batch_size, samples, 2), float32

if __name__ == "__main__":
    NUM_SINE_WAVES = 25000
    SAMPLES = 1024
    BATCH_SIZE = 100
    EPOCHS = 150
    InitializeGPU()
    checkpoint_prefix = os.path.join("models", "SineWaveGAN")
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("output/SineWaveGAN").mkdir(parents=True, exist_ok=True)
    Path("output/SineWaveGAN").is_dir()
    sinewaveGAN = SineWaveGAN(NUM_SINE_WAVES, BATCH_SIZE, SAMPLES, EPOCHS, checkpoint_prefix)
    sinewaveGAN.PrepareTrainingData()
    sinewaveGAN.Train()
    CreateGIF("output/SineWaveGAN/sinewave_gan.gif", 'output/SineWaveGAN/sinewave_gan_epoch_*.png')