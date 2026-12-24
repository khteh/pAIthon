import os
# The training step is written for JAX (jax.grad, jax.jit). The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
import jax
from pathlib import Path
from keras import ops
from GAN.MNISTGAN import Generator as MNIST_Generator, Discriminator, MNISTGAN
from utils.Image import CreateGIF
from utils.GPU import InitializeGPU
# https://www.tensorflow.org/tutorials/generative/dcgan
# https://jonathan-hui.medium.com/gan-how-to-measure-gan-performance-64b988c47732
class Critic(Discriminator):
    _lambda: float = None # Weight of the gradient penalty
    def __init__(self, _lambda: float):
        self._lambda = _lambda
        super().__init__()

    def loss(self, real, fake, penalty):
        """
        https://ai.stackexchange.com/questions/25411/wasserstein-gan-implemention-of-critic-loss-correct
        real, fake: the critic's scores on the real and the generated images
        penalty: the unweighted gradient penalty, from GradientPenalty()
        self._lambda: the weight of the gradient penalty

        The critic's loss is negative whenever the critic is doing its job.

        L_critic = −(mean(c(real)) − mean(c(fake))) + λ · penalty

        - The first term: the critic is trained to score real images higher than fake ones. As soon as it does, mean(c(real)) − mean(c(fake)) is positive, and with the minus sign in front, the first term is negative.
        - The penalty term, λ · mean((‖∇‖ − 1)²), is always ≥ 0, but once the critic's gradient norms are near 1, it's small.
        - The total is therefore usually negative. Its size is the useful part: −L_critic, ignoring the penalty, is the critic's estimate of the Wasserstein distance between the real and the generated images, how far apart the two distributions are. 
          As the generator improves, that distance shrinks, so the critic loss should move up towards 0 from below. A critic loss going further negative means the generator is falling behind.

        The critic scores real images high and fake images low. Its loss: -(E[c(x)] - E[c(g(z))]) + lambda * penalty
        Adam will minimize the loss. So, by minimizing -(mean(real) - mean(fake)), it effectively maximizes the distance between the real and fake distributions.
        """
        return -(ops.mean(real) - ops.mean(fake)) + penalty * self._lambda

    def GradientPenalty(self, gradient):
        '''
        Return the gradient penalty, given a gradient.
        Given a batch of image gradients, you calculate the magnitude (L2 norm) of each image's gradient
        and penalize the mean squared distance of each magnitude to 1.        

        The norm: GradientPenalty() treats each map as a list of 784 numbers and takes its length:

        ‖∇‖ = √(g₁² + g₂² + … + g₇₈₄²)

        That's one number per image: how strongly the critic's score reacts to changes in that image, in total. 
        WGAN-GP pushes this length towards 1 for every mixed image, so that the critic's score can't change too steeply anywhere between the real and fake images. 
        That's the "smoothness" condition (being 1-Lipschitz) that the Wasserstein loss needs.        

        Parameters:
            gradient: the gradient of the critic's scores, with respect to the mixed images: (batch, 28, 28, 1)
        Returns:
            penalty: the gradient penalty, mean((||gradient|| - 1)^2) over the batch
        '''
        # The magnitude of every image's gradient: the square root of the sum of squares over all its pixels.
        # 1e-12 keeps the square root's derivative finite where a gradient is exactly 0.
        gradient_norm = ops.sqrt(ops.sum(ops.square(gradient), axis=[1, 2, 3]) + 1e-12) # (batch,)
        # Penalize the mean squared distance of the gradient norms from 1
        return ops.mean(ops.square(gradient_norm - 1))

class WGANGenerator(MNIST_Generator):
    def loss(self, real, fake):
        """
        The generator's loss quantifies how well it was able to trick the critic. Intuitively, if the generator is performing well, the critic will score the generated images high.
        The generator tries to maximize the scores (or equivalently minimize the negative). real is not used.
        The optimizer can only minimize, so to make the generator maximize the critic's scores on its images, the loss puts a minus sign in front. 
        Minimizing −mean(c(fake)) is the same as maximizing mean(c(fake)). When L_gen goes down, the fake scores go up.
        
        Parameters:
            real:
            fake: the critic's average score on the fakes
        """
        return -ops.mean(fake)

class MNIST_WGAN_GP(MNISTGAN):
    """
    There are two WGANs, and they differ in how they keep the critic smooth (1-Lipschitz), which the Wasserstein loss needs:
                                    WGAN	                                                        WGAN-GP
    paper	                        Arjovsky, Chintala and Bottou, Wasserstein GAN, 2017	        Gulrajani et al., Improved Training of Wasserstein GANs, 2017
    how the critic is kept smooth	weight clipping: after every critic update, 	                gradient penalty: λ · mean((‖∇‖ − 1)²) in the critic's loss, computed on the mixed images
                                    each weight is forced into a small range such as [−0.01, 0.01]
    drawbacks	                    clipping limits what the critic can learn, 	                    each critic update needs a gradient of a gradient, so it's slower
                                    and training is sensitive to the clipping range
    
    WGAN-GP isn't necessarily meant to improve overall performance of a GAN, but just **increases stability** and avoids mode collapse. 
    In general, a WGAN will be able to train in a much more stable way than the vanilla DCGAN from last assignment, though it will generally forward a bit slower. 
    You should also be able to train your model for more epochs without it collapsing.
    The critic takes the discriminator's place: self._discriminator is a Critic, so MNISTGAN.Train() builds its optimizer, carries its state and saves it.
    """
    _critic_repeats: int = None # number of times to update the critic per generator update
    def __init__(self, name:str, title:str, output_dir:str, _lambda: float, _critic_repeats: int, buffer_size:int, batch_size:int, epochs:int, checkpoint_path: str):
        super().__init__(name, title, output_dir, buffer_size, batch_size, epochs, checkpoint_path, discriminator_label="Critic Loss")
        self._critic_repeats = _critic_repeats
        self._generator = WGANGenerator()
        self._discriminator = Critic(_lambda)

    def _MakeTrainStep(self):
        """
        Builds a jitted, stateless JAX training step: self._critic_repeats critic updates, then one generator update.
        For each critic update: fresh noise, and mixed images epsilon * real + (1 - epsilon) * fake, with a uniformly random proportion epsilon per image.
        The gradient penalty needs the gradient of the critic's scores with respect to the mixed images. jax.grad computes it inside the critic's loss,
        so the outer jax.value_and_grad differentiates through it (a gradient of a gradient), as the persistent GradientTape did.

        Each mixed image blends one real image and one fake image into a single image, pixel by pixel. The batch gives 256 such pairs, so 256 mixed images.
        
        For pair k:

        mixed_k = ε_k · real_k + (1 − ε_k) · fake_k

        - real_k is the k-th image of the training batch, and fake_k the k-th image the generator just made from the k-th noise vector. The pairing is simply by position in the batch, so any real image may be paired with any fake one.
        - ε_k is a random weight between 0 and 1, drawn separately for each pair.
        - Every pixel of the mixed image is the same weighted average of the two pixels at that position. For example, with ε_k = 0.7, a real pixel of 0.8 and a fake pixel of −0.2 give 0.7 × 0.8 + 0.3 × (−0.2) = 0.50.

        So the mixed image looks like the two images overlaid, like two transparencies stacked, with the real one at 70% strength and the fake one at 30%. With ε near 1, it's almost the real image; with ε near 0, almost the fake one.

        Why mix at all: the WGAN-GP penalty should keep the critic's gradient norm near 1 everywhere between the real and fake images. That can't be checked everywhere, so each step checks it at random points. 
        Each mixed image is a random point on the straight line between one real and one fake image, and a new ε every step means a new point on that line. 
        Over training, the penalty covers the space between the real images and the generator's images, which is where the critic needs to be smooth for the generator to learn from it.

        State: as in MNISTGAN._MakeTrainStep(), with the critic in the discriminator's place.
        """
        generator, critic = self._generator, self._discriminator
        noise_dim, critic_repeats = self._noise_dim, self._critic_repeats

        def critic_loss(d_weights, d_other, g_weights, g_other, images, noise, epsilon):
            generated_images, g_other = generator.model.stateless_call(g_weights, g_other, noise, training=True)
            real_output, d_other = critic.model.stateless_call(d_weights, d_other, images, training=True)
            fake_output, d_other = critic.model.stateless_call(d_weights, d_other, generated_images, training=True)
            # Mix the images together
            mixed_images = images * epsilon + generated_images * (1 - epsilon)
            def mixed_scores(x, d_other):
                scores, d_other = critic.model.stateless_call(d_weights, d_other, x, training=True)
                # Each image's score depends only on that image, so the gradient of the sum is every image's own gradient
                return ops.sum(scores), d_other
            # Take the gradient of the scores with respect to the mixed images
            # For the batch: the training step mixes 256 real and fake images, so jax.grad returns 256 of these maps, one per mixed image. 
            # That's the (256, 28, 28, 1) array passed to GradientPenalty(). In the code, jax.grad differentiates the sum of the 256 scores. 
            # Each score depends only on its own image, so the sum's gradient with respect to image k is just image k's own gradient.        
            gradients, d_other = jax.grad(mixed_scores, has_aux=True)(mixed_images, d_other)
            return critic.loss(real_output, fake_output, critic.GradientPenalty(gradients)), (g_other, d_other)

        def generator_loss(g_weights, g_other, d_weights, d_other, noise):
            """
            jax.value_and_grad(generator_loss) runs generator_loss, which runs the generator, the critic and generator.loss(). From that one computation, it gives back two results:

            1. gen_loss, the value: the number the function returned, for example −3.2.
            2. g_grads, the gradient: for every generator weight, how much the loss would change if that weight changed slightly. 
              JAX works this out by differentiating every operation the function performed, −mean(...) included.            
            """
            generated_images, g_other = generator.model.stateless_call(g_weights, g_other, noise, training=True)
            fake_output, d_other = critic.model.stateless_call(d_weights, d_other, generated_images, training=True)
            return generator.loss(None, fake_output), (g_other, d_other)

        def step(state, images):
            g_weights, g_other, d_weights, d_other, g_opt, d_opt, key = state
            batch = images.shape[0]
            critic_losses = []
            for _ in range(critic_repeats):
                key, noise_key, epsilon_key = jax.random.split(key, 3)
                noise = jax.random.normal(noise_key, (batch, noise_dim))
                epsilon = jax.random.uniform(epsilon_key, (batch, 1, 1, 1))
                (loss, (g_other, d_other)), d_grads = jax.value_and_grad(critic_loss, has_aux=True)(d_weights, d_other, g_weights, g_other, images, noise, epsilon)
                d_weights, d_opt = critic.optimizer.stateless_apply(d_opt, d_grads, d_weights)
                # Keep track of the average critic loss in this batch
                critic_losses.append(loss)
            key, noise_key = jax.random.split(key)
            noise = jax.random.normal(noise_key, (batch, noise_dim))
            (gen_loss, (g_other, d_other)), g_grads = jax.value_and_grad(generator_loss, has_aux=True)(g_weights, g_other, d_weights, d_other, noise)
            g_weights, g_opt = generator.optimizer.stateless_apply(g_opt, g_grads, g_weights)
            return (g_weights, g_other, d_weights, d_other, g_opt, d_opt, key), gen_loss, ops.mean(ops.stack(critic_losses))

        self._state_variables = (generator.model.trainable_variables, generator.model.non_trainable_variables,
                                 critic.model.trainable_variables, critic.model.non_trainable_variables,
                                 generator.optimizer.variables, critic.optimizer.variables)
        # donate_argnums=0 lets JAX reuse the memory of the old state for the new one.
        return jax.jit(step, donate_argnums=0)

if __name__ == "__main__":
    BUFFER_SIZE = 60000
    BATCH_SIZE = 256
    EPOCHS = 100
    checkpoint_prefix = os.path.join("models", "MNIST_WGAN_GP")
    output_dir = "output/MNIST_WGAN_GP"
    Path("models").mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    InitializeGPU()
    mnistGAN = MNIST_WGAN_GP("mnist_wgan", "MNIST WGAN-GP", output_dir, 10, 5, BUFFER_SIZE, BATCH_SIZE, EPOCHS, checkpoint_prefix)
    mnistGAN.Train(16, 4, 4)
    CreateGIF(f"{output_dir}/mnist_wgan.gif", f"{output_dir}/mnist_wgan_epoch_*.png")
