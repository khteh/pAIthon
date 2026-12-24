import os
# The training step is written for JAX (jax.value_and_grad, jax.jit). The backend must be chosen before anything imports keras.
os.environ["KERAS_BACKEND"] = "jax"
import numpy, keras, jax, matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from keras import ops
from keras.models import Model
from keras.optimizers import Adam
from keras.optimizers.schedules import CosineDecay
from keras.applications.vgg19 import VGG19
from utils.FigureUtils import SaveOrShow
from utils.GPU import InitializeGPU
# torchvision's ImageNet VGG19 converted to Keras (tools/ConvertVGG19TorchToKeras.py): the same file as GauGAN's VGG loss uses
TORCHVISION_VGG19 = os.path.join("models", "vgg19_torchvision_notop.weights.h5")
class _VGG19(Model):
    '''
    VGG19 Class
    Wrapper for pretrained VGG19 to output the activations of the given layers, in the same order.
    Use the eponymously named VGG network from the [original NST paper](https://arxiv.org/abs/1508.06576) published by the Visual Geometry Group at University of Oxford in 2014. Specifically, you'll use VGG-19, a 19-layer version of the VGG network. 
    This model has already been trained on the very large ImageNet database, and has learned to recognize a variety of low level features (at the shallower layers) and high level features (at the deeper layers). 
    Input: RGB images in [0, 1], channels-last.
    Adapted from GauGAN's _VGG19, with two differences: the layers are an argument, because the content cost needs block5_conv4 as well, and
    the images are normalized with ImageNet's mean and standard deviation, as torchvision's VGG19 was trained. GauGAN leaves that out on purpose, to match the official SPADE code.
    '''
    # Mean and standard deviation of ImageNet's pixels in [0, 1], per channel (R, G, B). The weights were trained by torchvision on images normalized with exactly these values.
    # Converting the file to Keras only reordered the kernels' axes, so the network still expects this input: don't tune these numbers.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    def __init__(self, feature_layers, weights=TORCHVISION_VGG19, **kwargs):
        kwargs.setdefault('name', 'vgg19_features')
        super().__init__(**kwargs)
        if not os.path.exists(weights):
            raise FileNotFoundError(f"{weights} not found. Create it once with tools/ConvertVGG19TorchToKeras.py:\n"
                                    f"  uv run tools/ConvertVGG19TorchToKeras.py --out {os.path.abspath(weights)}")
        vgg = VGG19(weights=None, include_top=False)
        vgg.load_weights(weights)
        self.features = Model(inputs=vgg.input, outputs=[vgg.get_layer(name).output for name in feature_layers])
        self.features.trainable = False

    def call(self, x):
        x = (x - ops.convert_to_tensor(self.imagenet_mean, dtype=x.dtype)) / ops.convert_to_tensor(self.imagenet_std, dtype=x.dtype)
        return self.features(x, training=False)

class NeuralStyleTransfer():
    """
    One goal you should aim for when performing NST is for the content in generated image G to match the content of image C. A method to achieve this is to calculate the content cost function, which will be defined as:
    Jc(C, G) = sum(|a(l,c) - a(l,g)| ** 2) / (4*nH*nW*nC)
    Here, nH,nW and nC are the height, width and number of channels of the hidden layer you have chosen, and appear in a normalization term in the cost.
    For clarity, note that a(C) and a(G) are the 3D volumes corresponding to a hidden layer's activations.
    In order to compute the cost Jcontent(C,G), it might also be convenient to unroll these 3D volumes into a 2D matrix, as shown below.
    Technically this unrolling step isn't needed to compute Jcontent, but it will be good practice for when you do need to carry out a similar operation later for computing the style cost Jstyle.

    parameter	weight of	default	raise it to get
    alpha	    content	    10	    more content: the buildings, pyramid and clouds stay closer to the content image
    beta	    style	    40	    more style: stronger colours and brush texture from the style image    

    Only their ratio matters much. alpha=10, beta=40 and alpha=20, beta=80 give nearly the same picture. Doubling both only doubles the cost, and Adam largely cancels out the overall size of the cost. So change one and leave the other alone.
    Change it by a factor of about 10 at a time. A small change, say from 40 to 50, will probably be hard to see. I haven't tested other values with the new weights, so the numbers in the table are starting points, not recommendations.
    """
    STYLE_LAYERS = [
        ('block1_conv1', 0.2),
        ('block2_conv1', 0.2),
        ('block3_conv1', 0.2),
        ('block4_conv1', 0.2),
        ('block5_conv1', 0.2)]
    CONTENT_LAYER = 'block5_conv4'
    _img_size:int = None
    _output_dir:str  = None
    _content_path: str = None
    _style_path: str = None
    _learning_rate: float = None
    _alpha: float = None # weight of the content cost
    _beta: float = None # weight of the style cost
    _vgg: _VGG19 = None
    def __init__(self, path:str, content_path:str, style_path:str, image_size:int, learning_rate:float = 0.01, alpha:float = 10, beta:float = 40):
        self._img_size = image_size
        self._output_dir = path
        self._content_path = content_path
        self._style_path = style_path
        self._learning_rate = learning_rate
        self._alpha = alpha
        self._beta = beta
        Path(self._output_dir).mkdir(parents=True, exist_ok=True)
        # The model outputs the activations of the STYLE_LAYERS, then of the content layer
        self._vgg = _VGG19([name for name, _ in self.STYLE_LAYERS] + [self.CONTENT_LAYER])

    def Train(self, epochs:int):
        """
        Puts everything together: paints the content image in the style of the style image.

        Load the content image
        Load the style image
        Randomly initialize the image to be generated
        Compute the activations of the content image and of the style image
        Minimize the total cost by updating the pixels of the generated image

        Saves the generated image every 250 epochs, and a figure of the 3 images and the cost history plot at the end.
        """
        rng = numpy.random.default_rng(272) # fixed seed: every run starts from the same noise
        content_image = self._LoadImage(self._content_path)
        style_image = self._LoadImage(self._style_path)

        # Now, you get to initialize the "generated" image as a noisy image created from the content_image.
        # The generated image is slightly correlated with the content image.
        # By initializing the pixels of the generated image to be mostly noise but slightly correlated with the content image, this will help the content of the "generated" image more rapidly match the content of the "content" image. 
        noise = rng.uniform(-0.25, 0.25, content_image.shape).astype("float32")
        generated_image = keras.Variable(numpy.clip(content_image + noise, 0.0, 1.0))
        print(f"content image: {content_image.shape}, style image: {style_image.shape}, generated image: {generated_image.shape}\n")

        # a_C and a_S: the activations of the selected layers for the content image and for the style image. They stay the same during the training.
        a_C = self._vgg.predict_on_batch(content_image)
        a_S = self._vgg.predict_on_batch(style_image)
        # Lower the learning rate along half a cosine wave, from self._learning_rate at the first epoch to min_lr at the last one. With a constant rate, Adam overshoots near the minimum and the cost spikes late in the run.
        # The same curve as utils.TrainingUtils.CreateLearningRateScheduleCallback(strategy="cosine"), which can't be used here: Keras callbacks only run inside model.fit().
        min_lr = 1e-5
        optimizer = Adam(learning_rate=CosineDecay(self._learning_rate, decay_steps=max(epochs - 1, 1), alpha=min_lr / self._learning_rate))
        optimizer.build([generated_image]) # creates Adam's variables for the image
        train_step = self._MakeTrainStep(optimizer)
        image, optimizer_variables = generated_image.value, [v.value for v in optimizer.variables]
        # Read the weights after the last predict_on_batch(): it gives their memory to JAX, so arrays read before it are deleted
        vgg_weights = [v.value for v in self._vgg.non_trainable_variables]
        history = [] # (total cost, content cost, style cost) of every epoch
        for i in tqdm(range(epochs), 0, total=epochs):
            image, optimizer_variables, J, costs = train_step(image, optimizer_variables, vgg_weights, a_S, a_C)
            history.append((J, *costs)) # still JAX arrays: converting them to floats here would make every epoch wait for the GPU
            if i % 250 == 0:
                # tqdm.write(), not print(): it clears the progress bar, prints the line, and redraws the bar below it. print() would append the line to the end of the bar
                tqdm.write(f"Epoch {i}, cost: {float(J):.4f}")
                self._TensorToImage(image).save(f"{self._output_dir}/image_{i}.jpg")

        # Show the 3 images in a row
        fig, axs = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
        for ax, title, picture in zip(axs, ("Content image", "Style image", "Generated image"), (content_image, style_image, image)):
            ax.imshow(self._TensorToImage(picture))
            ax.set_title(title, fontsize=20)
            ax.axis("off")
        SaveOrShow(fig, f"{self._output_dir}/comparison.png")
        self._PlotHistory(history)

    def _PlotHistory(self, history):
        """
        Plots the total cost and its two weighted terms, alpha * J_content and beta * J_style, which add up to it.
        The cost axis is logarithmic, because the costs fall by several orders of magnitude.
        """
        total, content, style = numpy.array(history, dtype=numpy.float32).T
        x = range(1, len(total) + 1)
        fig, ax = plt.subplots(figsize=(20, 10), constrained_layout=True)
        ax.plot(x, total, color="black", linewidth=3, alpha=0.4, label="Total cost")
        ax.plot(x, content, "b", label=f"Content cost x {self._alpha}")
        ax.plot(x, style, "r", label=f"Style cost x {self._beta}")
        ax.set_yscale("log")
        ax.set_title("Neural Style Transfer", fontsize=22, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=20)
        ax.set_ylabel("Cost (log scale)", fontsize=20)
        ax.tick_params(axis="both", labelsize=20)
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize="x-large")
        SaveOrShow(fig, f"{self._output_dir}/history.png")

    def _MakeTrainStep(self, optimizer):
        """
        Builds a jitted JAX training step. Unlike the other models in this repo, the weights are fixed and the image is what gets trained:
        the cost is differentiated with respect to the pixels of the generated image, and Adam updates those pixels.
        The VGG weights and the activations a_S and a_C are arguments of the step: used from outside it, jax.jit would copy these large arrays into the compiled program.
        """
        def cost(generated_image, vgg_weights, a_S, a_C):
            # Compute a_G, the activations of the current generated image
            a_G, _ = self._vgg.stateless_call([], vgg_weights, generated_image) # the VGG network is frozen, so all its weights are non-trainable
            J_style = self._StyleCost(a_S, a_G)
            J_content = self._ContentCost(a_C, a_G)
            return self._TotalCost(J_content, J_style), (self._alpha * J_content, self._beta * J_style)

        def step(generated_image, optimizer_variables, vgg_weights, a_S, a_C):
            # has_aux: only J is differentiated; the two weighted costs come along for the history plot
            (J, costs), gradient = jax.value_and_grad(cost, has_aux=True)(generated_image, vgg_weights, a_S, a_C)
            [generated_image], optimizer_variables = optimizer.stateless_apply(optimizer_variables, [gradient], [generated_image])
            # Keep all the pixels between 0 and 1
            return ops.clip(generated_image, 0.0, 1.0), optimizer_variables, J, costs

        # donate_argnums: JAX reuses the memory of the old image and optimizer variables for the new ones
        return jax.jit(step, donate_argnums=(0, 1))

    def _ContentCost(self, content_output, generated_output):
        """
        Computes the content cost.
    
        Arguments:
        a_C -- tensor of dimension (1, n_H, n_W, n_C), hidden layer activations representing content of the image C 
        a_G -- tensor of dimension (1, n_H, n_W, n_C), hidden layer activations representing content of the image G
    
        Returns: 
        J_content -- scalar that you compute using equation 1 above.
        """
        a_C = content_output[-1]
        a_G = generated_output[-1]
    
        # Retrieve dimensions from a_G (≈1 line)
        m, n_H, n_W, n_C = a_G.shape
    
        # Reshape 'a_C' and 'a_G' (≈2 lines)
        # DO NOT reshape 'content_output' or 'generated_output'
        a_C_unrolled = ops.reshape(a_C, [m,-1,n_C])
        a_G_unrolled = ops.reshape(a_G, [m,-1,n_C])
    
        # compute the cost (≈1 line)
        return ops.sum(ops.square(a_C_unrolled - a_G_unrolled)) / (4 * n_H * n_W * n_C)

    def _GramMatrix(self, A):
        """
        Argument:
        A -- matrix of shape (n_C, n_H*n_W)
    
        Returns:
        GA -- Gram matrix of A, of shape (n_C, n_C)
        """  
        #(≈1 line)
        return A @ ops.transpose(A)

    def _LayerStyleCost(self, a_S, a_G):
        """
        Arguments:
        a_S -- tensor of dimension (1, n_H, n_W, n_C), hidden layer activations representing style of the image S 
        a_G -- tensor of dimension (1, n_H, n_W, n_C), hidden layer activations representing style of the image G
    
        Returns: 
        J_style_layer -- tensor representing a scalar value, style cost defined above by equation (2)
        """
        # Retrieve dimensions from a_G (≈1 line)
        _, n_H, n_W, n_C = a_G.shape
    
        # Reshape the tensors from (1, n_H, n_W, n_C) to (n_C, n_H * n_W) (≈2 lines)
        # If you prefer to re-order the dimensions, you can use ops.transpose(tensor, axes), where axes is a list of integers containing the original index of the dimensions.
        # For example, ops.transpose(a_C, axes=[0,3,1,2]) changes the dimensions from (m,nH,nW,nC) to (m,nC,nH,nW).
        a_S = ops.transpose(a_S, axes=[0,3,1,2])
        a_G = ops.transpose(a_G, axes=[0,3,1,2])
        a_S = ops.reshape(a_S, [n_C, n_H * n_W])
        a_G = ops.reshape(a_G, [n_C, n_H * n_W])

        # Computing gram_matrices for both images S and G (≈2 lines)
        GS = self._GramMatrix(a_S)
        GG = self._GramMatrix(a_G)

        # Computing the loss (≈1 line)
        divisor = (4.0 * (n_C ** 2) * (n_H * n_W) ** 2)
        return ops.sum(ops.square(GS - GG)) / divisor

    def _StyleCost(self, style_image_output, generated_image_output):
        """
        Computes the overall style cost from several chosen layers. J(S,G) = sum(lambda[l] * J[l](S,G)) for all l; lambda[l]: the coefficients in STYLE_LAYERS
    
        Arguments:
        style_image_output -- the VGG model's outputs for the style image: the activations of the STYLE_LAYERS, then of the content layer
        generated_image_output -- the same outputs for the generated image
    
        Returns: 
        J_style -- tensor representing a scalar value, style cost defined above by equation (2)
        """
    
        # initialize the overall style cost
        J_style = 0

        # Set a_S to be the hidden layer activation from the layer we have selected.
        # The last element of the array contains the content layer image, which must not be used.
        a_S = style_image_output[:-1]

        # Set a_G to be the output of the choosen hidden layers.
        # The last element of the list contains the content layer image which must not be used.
        a_G = generated_image_output[:-1]
        for i, weight in zip(range(len(a_S)), self.STYLE_LAYERS):
            # Compute style_cost for the current layer
            J_style_layer = self._LayerStyleCost(a_S[i], a_G[i])

            # Add weight * J_style_layer of this layer to overall style cost
            J_style += weight[1] * J_style_layer

        return J_style

    def _TotalCost(self, J_content, J_style):
        """
        Computes the total cost function: J = alpha * J_content + beta * J_style
    
        Arguments:
        J_content -- content cost coded above
        J_style -- style cost coded above
        self._alpha -- hyperparameter weighting the importance of the content cost
        self._beta -- hyperparameter weighting the importance of the style cost
    
        Returns:
        J -- total cost as defined by the formula above.
        """
        return self._alpha * J_content + self._beta * J_style

    def _LoadImage(self, path: str):
        """
        Loads an image, resized to the model's image size, as a float32 array of shape (1, size, size, 3) with values between 0 and 1
        """
        image = numpy.array(Image.open(path).resize((self._img_size, self._img_size)))
        return image[None].astype("float32") / 255

    def _TensorToImage(self, tensor):
        """
        Converts the given tensor into a PIL image
    
        Arguments:
        tensor -- Tensor
    
        Returns:
        Image: A PIL image
        """
        tensor = tensor * 255
        tensor = numpy.array(tensor, dtype=numpy.uint8)
        if numpy.ndim(tensor) > 3:
            assert tensor.shape[0] == 1
            tensor = tensor[0]
        return Image.fromarray(tensor)

if __name__ == "__main__":
    InitializeGPU()
    # def __init__(self, path:str, content_path:str, style_path:str, image_size:int, learning_rate:float = 0.01, alpha:float = 10, beta:float = 40):
    nst = NeuralStyleTransfer("output/NeuralStyleTransfer", "images/louvre_small.jpg", "images/monet.jpg", 400, 0.01, 10, 40)
    nst.Train(1501) # the Louvre museum picture, in the style of Claude Monet's painting
