"""
Pretrained VGG19 as a feature extractor, shared by GAN/GauGAN.py, GAN/Pix2PixHD.py and NeuralStyleTransfer.py.
Importing this module imports keras, so choose the backend (KERAS_BACKEND) before.
"""
import os
from keras import ops
from keras.applications.vgg19 import VGG19
from keras.models import Model

# torchvision's ImageNet VGG19 converted to Keras (tools/ConvertVGG19TorchToKeras.py): the network the official SPADE code uses for its VGG loss
TORCHVISION_VGG19 = os.path.join("models", "vgg19_torchvision_notop.weights.h5")
# The layers that vgg_loss compares (relu1_1, relu2_1, relu3_1, relu4_1, relu5_1), and the weight of each. The deeper the layer, the more it counts.
VGG_LOSS_LAYERS = ('block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1')
VGG_LOSS_WEIGHTS = (1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0)
# VGG19 is a network trained to recognise objects in photos. It was trained on about 1.3 million photos (ImageNet) to say which of 1,000 kinds of object each one shows.
# What it's made of:
# "19" counts its layers with weights: 16 convolution layers, then 3 fully connected layers that name the object. GauGAN never needs the name, so your code leaves those last 3 out (include_top=False).

# A convolution layer slides small 3 × 3 filters over the image. Each filter produces a high number wherever it finds its pattern. Those numbers are the features.
# ReLU, after each convolution, sets negative numbers to 0, so a feature means "pattern found, this strongly" or "not found".
# Max pooling, after each of the 5 blocks, halves the width and height by keeping the highest number of every 2 × 2. Later filters therefore cover a larger part of the image.

# Nobody programmed the patterns. The network learned them because they help to recognise objects. Each layer builds on the one before: edges combine into textures, and textures into parts of objects.

# Why not just compare pixels?
# Suppose a generated wall has the right brick texture, but shifted by 2 pixels. Compared pixel by pixel, it looks very wrong, so the generator would learn to play safe and paint a blurry average. 
# In the deeper VGG19 layers, a small shift changes much less, because they respond to "brick texture around here" rather than to exact pixels. The generator is therefore rewarded for painting a sharp, believable texture.

# VGG19's own weights never change during your training. It only tells the generator in which direction to change the image.
class VGG19Features(Model):
    '''
    Wrapper for pretrained VGG19 to output the activations of the given layers, in the same order.
    VGG-19 is a 19-layer version of the VGG network, published by the Visual Geometry Group at University of Oxford in 2014. It has already been trained on the very large ImageNet database,
    and has learned to recognize a variety of low level features (at the shallower layers) and high level features (at the deeper layers). It is frozen: training never changes it.
    The [original NST paper](https://arxiv.org/abs/1508.06576) uses the same network.

    Input: RGB images, channels-last. The range depends on normalize:
        normalize   Input range   Used by                What happens to the images
        False       [-1, 1]       GauGAN, Pix2PixHD      Fed in directly, exactly as in the official SPADE code, so the VGG loss has the size the paper's loss weights were tuned for
        True        [0, 1]        NeuralStyleTransfer    Normalized with ImageNet's mean and standard deviation, as torchvision's VGG19 was trained

    Values:
        feature_layers: names of the layers to output, a list. Default: the five layers of vgg_loss
        weights:
            a .weights.h5 file (default TORCHVISION_VGG19): torchvision's VGG19 converted to Keras
            'imagenet' or the Keras .h5 file: Keras's VGG19, ported from the original Caffe model. It expects 0-255 BGR minus the
                ImageNet mean, and its features are ~150x larger, so the VGG term outweighs the other loss terms (measured with
                tools/CompareVGGScale.py). Kept for comparison and for older checkpoints. Only with normalize=False.
            None: random weights, for tests only
        normalize: see the table above, a bool

    imagenet_bgr_mean = [103.939, 116.779, 123.68]:
    They're the average blue, green and red pixel values (0–255 scale) of the ImageNet training images, copied from Keras: keras.applications.vgg19.preprocess_input uses this exact list in its "caffe" mode.
    Where they originally come from: the Oxford team that created VGG (Simonyan and Zisserman, 2014) subtracted the training set's mean RGB value from every pixel, and that was their only preprocessing.
    Keras's VGG19 weights are a port of that network, so its inputs need the same subtraction.

    Why the order is blue, green, red: the original was trained in Caffe, which loaded images as BGR. That's why the code flips the channels before subtracting:

    x = ops.flip((x + 1.0) * 127.5, axis=-1) - mean   # [-1, 1] RGB -> [0, 255] BGR -> mean-subtracted

    You may know them in another form: PyTorch's ImageNet mean, [0.485, 0.456, 0.406], is almost the same thing in RGB order on a 0–1 scale. Multiplied by 255 and reversed, it gives [103.53, 116.28, 123.67].
    The small differences are because the two were computed separately.

    They apply only when Keras's own weights are loaded (setup == "keras-caffe"). The default, the converted torchvision file, doesn't use them.
    '''
    imagenet_bgr_mean = [103.939, 116.779, 123.68]
    # Mean and standard deviation of ImageNet's pixels in [0, 1], per channel (R, G, B). The weights were trained by torchvision on images normalized with exactly these values.
    # Converting the file to Keras only reordered the kernels' axes, so the network still expects this input: don't tune these numbers.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    def __init__(self, feature_layers=VGG_LOSS_LAYERS, weights=TORCHVISION_VGG19, normalize=False, **kwargs):
        kwargs.setdefault('name', 'vgg19_features')
        super().__init__(**kwargs)
        self.normalize = normalize
        if isinstance(weights, str) and weights.endswith(".weights.h5"):
            if not os.path.exists(weights):
                raise FileNotFoundError(f"{weights} not found. Create it once with tools/ConvertVGG19TorchToKeras.py:\n"
                                        f"  uv run tools/ConvertVGG19TorchToKeras.py --out {os.path.abspath(weights)}")
            vgg = VGG19(weights=None, include_top=False)
            vgg.load_weights(weights)
            self.setup = "torchvision"
        else:
            vgg = VGG19(weights=weights, include_top=False)
            self.setup = "keras-caffe" if weights is not None else "random"
        if normalize and self.setup == "keras-caffe":
            raise ValueError("normalize=True is for torchvision's weights. Keras's own weights need the preprocessing in call().")
        self.features = Model(inputs=vgg.input, outputs=[vgg.get_layer(name).output for name in feature_layers])
        self.features.trainable = False

    def call(self, x):
        if self.normalize:
            x = (x - ops.convert_to_tensor(self.imagenet_mean, dtype=x.dtype)) / ops.convert_to_tensor(self.imagenet_std, dtype=x.dtype)
        elif self.setup == "keras-caffe":
            # Same as keras.applications.vgg19.preprocess_input: [-1, 1] RGB -> [0, 255] BGR -> mean-subtracted
            x = ops.flip((x + 1.0) * 127.5, axis=-1) - ops.convert_to_tensor(self.imagenet_bgr_mean, dtype=x.dtype)
        return self.features(x, training=False)

def vgg_loss(vgg, x_real, x_fake):
    """
    Perceptual loss: how different the real and the generated images look to VGG19. For each of the five layers, the mean absolute difference
    between the activations of both, times the layer's weight, summed. Only x_fake gets a gradient.
    NVIDIA's official SPADE loss file (copyright 2019 NVIDIA)

    vgg: a VGG19Features with its default layers

    What vgg measures: in each training step, the generator makes a fake from a real photo's label map and z. Both the fake and the real photo then go through VGG19, a network already trained to recognise objects in photos:

    real photo → [VGG19] → features of the photo ─┐
                                                  ├→ average difference = vgg
    fake       → [VGG19] → features of the fake  ─┘
    
    "Features" are the numbers inside VGG19 that respond to things like edges, textures and shapes. If the fake has similar edges, textures and shapes to the photo, vgg is low.
    VGG19's weights never change during your training. It's like measuring with the same ruler every time. If vgg drops, the ruler didn't change, so the fakes did.

    Why that's fairer than the other losses: feature matching does the same comparison, but with the discriminator in place of VGG19. The discriminator is being trained too, so that ruler keeps changing. 
    As it gets better at noticing differences, feature matching can go up even while the fakes improve.
    So when vgg falls and feature matching rises, as in your plot, vgg is the one to trust. Since this is a pretrained VGG19 network, it doesn't participate in the training of a bigger network that it is part of.
    Therefore, if the loss number moves, the fakes changed. Not the VGG.
    What it doesn't tell you:
    1. It compares each fake with one specific photo. A realistic fake with a different car colour still scores worse.
    2. It's measured on the training photos, not the validation scenes.
    3. It can miss obvious flaws. It kept falling even though the same road markings appear in every scene.
    """
    loss = 0.0
    for real, fake, weight in zip(vgg(x_real), vgg(x_fake), VGG_LOSS_WEIGHTS):
        loss += weight * ops.mean(ops.abs(ops.stop_gradient(real) - fake))
    return loss
