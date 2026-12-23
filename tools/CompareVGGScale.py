# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "pillow", "h5py", "jax", "keras>=3", "torch", "torchvision"]
# ///
"""
One-off check: how big is GauGAN's VGG perceptual loss in three setups, on the same Cityscapes validation images?

  keras  - what pAIthon's GAN/GauGAN.py trains with: Keras VGG19 weights (vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5),
           images converted from [-1, 1] to 0-255 BGR minus the ImageNet mean ("caffe" preprocessing), as its _VGG19 does
  spade  - the official SPADE/GauGAN code: torchvision VGG19 with generator images in [-1, 1] fed in directly
  torch  - torchvision VGG19 with its standard ImageNet normalization

Each setup computes the same weighted L1 loss as GauGAN's Loss.vgg_loss (relu1_1 ... relu5_1, weights 1/32 ... 1) between
  blur:  each photo and a copy with fine detail removed (4x down- and up-sampled), like a slightly blurry generated image
  other: each photo and a different photo, like a badly wrong generated image
Only averaged numbers are printed; no image leaves the computer.

Self-contained: save it in any folder and run it with uv, which installs the dependencies listed above into a temporary
environment for this script only (nothing is added to any project):
    uv run CompareVGGScale.py --cityscapes /usr/src/Python/pAIthon/data/CityScapes \\
        --keras-weights /usr/src/Python/pAIthon/models/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5
Everything runs on the CPU. The first run downloads torchvision's VGG19 weights (~550 MB) to ~/.cache/torch/hub/checkpoints.
Afterwards the packages can be removed from uv's cache with: uv cache clean torch torchvision
"""
import os, sys, glob, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only: a small job, and it must not take GPU memory from a training run
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["KERAS_BACKEND"] = "jax"
import numpy
from PIL import Image
import keras, torch, torchvision

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--cityscapes", required=True, help="Cityscapes folder holding leftImg8bit/val")
parser.add_argument("--keras-weights", required=True, help="path of vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5")
parser.add_argument("--images", type=int, default=16, help="number of validation images (default 16)")
args = parser.parse_args()

SIZE = (256, 128)  # (width, height) that GauGAN trains at
LAYER_WEIGHTS = [1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0]  # GauGAN's Loss.vgg_weights
LAYERS = ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"]

paths = sorted(glob.glob(os.path.join(args.cityscapes, "leftImg8bit", "val", "*", "*_leftImg8bit.png")))[:args.images]
if not paths:
    sys.exit(f"No images found in {os.path.join(args.cityscapes, 'leftImg8bit', 'val')}")
def load(path):
    return Image.open(path).convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)
def to_array(images):  # NHWC in [-1, 1], like the generator's output
    return numpy.stack([numpy.asarray(img, numpy.float32) / 127.5 - 1.0 for img in images])
photos = [load(p) for p in paths]
real = to_array(photos)
blur = to_array([img.resize((SIZE[0] // 4, SIZE[1] // 4), Image.Resampling.BOX).resize(SIZE, Image.Resampling.BICUBIC) for img in photos])
other = numpy.roll(real, 1, axis=0)
pairs = {"blur": blur, "other": other}

# --- keras: the same network and preprocessing as GauGAN's _VGG19
vgg = keras.applications.VGG19(weights=args.keras_weights, include_top=False)
keras_vgg = keras.Model(vgg.input, [vgg.get_layer(n).output for n in ["block1_conv1", "block2_conv1", "block3_conv1", "block4_conv1", "block5_conv1"]])
IMAGENET_BGR_MEAN = numpy.array([103.939, 116.779, 123.68], numpy.float32)
def keras_features(x):
    caffe = numpy.flip((x + 1.0) * 127.5, axis=-1) - IMAGENET_BGR_MEAN
    return [numpy.asarray(f) for f in keras_vgg(caffe, training=False)]

# --- torchvision VGG19, cut after relu1_1, relu2_1, relu3_1, relu4_1, relu5_1 (as in the official SPADE code)
tv = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
ENDS = [2, 7, 12, 21, 30]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
@torch.no_grad()
def torch_features(x, normalize):
    h = torch.from_numpy(numpy.ascontiguousarray(x)).permute(0, 3, 1, 2)  # NHWC -> NCHW
    if normalize:
        h = ((h + 1) / 2 - MEAN) / STD
    features, start = [], 0
    for end in ENDS:
        h = tv[start:end](h)
        features.append(h.numpy())
        start = end
    return features

def weighted_l1(features_a, features_b):
    per_layer = [w * float(numpy.mean(numpy.abs(a - b))) for w, a, b in zip(LAYER_WEIGHTS, features_a, features_b)]
    return per_layer, sum(per_layer)

setups = {
    "keras": keras_features,
    "spade": lambda x: torch_features(x, normalize=False),
    "torch": lambda x: torch_features(x, normalize=True),
}
results = {}
for name, features in setups.items():
    real_features = features(real)
    for pair, fake in pairs.items():
        results[name, pair] = weighted_l1(real_features, features(fake))

print(f"\nVGG loss on {len(paths)} validation images at {SIZE[0]}x{SIZE[1]} (weighted L1 per layer, then total)")
for pair in pairs:
    print(f"\n[{pair}]".ljust(10) + "".join(f"{layer:>10}" for layer in LAYERS) + f"{'total':>10}")
    for name in setups:
        per_layer, total = results[name, pair]
        print(f"{name:<9}" + "".join(f"{v:10.4f}" for v in per_layer) + f"{total:10.4f}")
    k = results["keras", pair][1]
    print(f"keras / spade = {k / results['spade', pair][1]:.1f}x,  keras / torch = {k / results['torch', pair][1]:.1f}x")
