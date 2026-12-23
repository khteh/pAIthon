# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "pillow", "h5py", "jax", "keras>=3", "torch", "torchvision"]
# ///
"""
One-off conversion: torchvision's ImageNet VGG19 (the network the official SPADE/GauGAN code uses for its VGG loss)
-> a Keras 3 weights file for keras.applications.VGG19(include_top=False).

Only the 16 convolution layers are converted: GauGAN's VGG loss uses the features up to relu5_1, and include_top=False
has no dense layers. PyTorch stores a convolution kernel as (out, in, height, width), Keras as (height, width, in, out),
so each kernel is transposed; biases are copied as they are. Both networks pad 3x3 convolutions by 1 ("same") and use
2x2 max-pooling, so the converted Keras model computes the same features. The script checks that before saving.

The converted network expects what the torchvision network expects: RGB, channels last. Fed images in [-1, 1] directly,
it reproduces the official SPADE VGG loss.

Self-contained: save it in any folder and run it with uv (the same dependencies as CompareVGGScale.py, so uv reuses that
environment):
    uv run ConvertVGG19TorchToKeras.py --out /usr/src/Python/pAIthon/models/vgg19_torchvision_notop.weights.h5
Load the result in Keras with:
    vgg = keras.applications.VGG19(weights=None, include_top=False); vgg.load_weights(path)
"""
import os, sys, argparse, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["KERAS_BACKEND"] = "jax"
import numpy
import keras, torch, torchvision

parser = argparse.ArgumentParser(description="Convert torchvision's ImageNet VGG19 to a Keras VGG19 (include_top=False) weights file.")
parser.add_argument("--out", required=True, help="output path, ending in .weights.h5")
args = parser.parse_args()
if not args.out.endswith(".weights.h5"):
    sys.exit("--out must end in .weights.h5 (Keras 3 weights files)")

# torchvision VGG19: features[i] for the 16 convolutions, in order
tv = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
tv_convs = [m for m in tv if isinstance(m, torch.nn.Conv2d)]

# Keras VGG19 without its dense layers, randomly initialised: block1_conv1 ... block5_conv4, the same 16 convolutions
kv = keras.applications.VGG19(weights=None, include_top=False)
kv_convs = [layer for layer in kv.layers if isinstance(layer, keras.layers.Conv2D)]
assert len(tv_convs) == len(kv_convs) == 16, (len(tv_convs), len(kv_convs))
for t, k in zip(tv_convs, kv_convs):
    kernel = t.weight.detach().numpy().transpose(2, 3, 1, 0)   # (out, in, h, w) -> (h, w, in, out)
    bias = t.bias.detach().numpy()
    assert kernel.shape == tuple(k.kernel.shape) and bias.shape == tuple(k.bias.shape), (k.name, kernel.shape, k.kernel.shape)
    k.set_weights([kernel, bias])

# Check: the five feature maps GauGAN's loss uses (relu1_1 ... relu5_1) agree between the two networks
keras_names = ["block1_conv1", "block2_conv1", "block3_conv1", "block4_conv1", "block5_conv1"]
keras_features = keras.Model(kv.input, [kv.get_layer(n).output for n in keras_names])
x = numpy.random.default_rng(0).uniform(-1, 1, (2, 128, 256, 3)).astype(numpy.float32)   # [-1, 1], like GauGAN's images
with torch.no_grad():
    h, start, torch_out = torch.from_numpy(x).permute(0, 3, 1, 2), 0, []
    for end in [2, 7, 12, 21, 30]:   # after relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
        h = tv[start:end](h); torch_out.append(h.permute(0, 2, 3, 1).numpy()); start = end
for name, a, b in zip(["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"], keras_features(x), torch_out):
    a = numpy.asarray(a)
    rel = numpy.abs(a - b).max() / max(numpy.abs(b).max(), 1e-12)
    print(f"{name}: max difference {numpy.abs(a - b).max():.2e} ({rel:.1e} of the largest feature)")
    if rel > 1e-4:
        sys.exit(f"The converted network does not match torchvision at {name}; nothing was saved.")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
kv.save_weights(args.out)
md5 = hashlib.md5(open(args.out, "rb").read()).hexdigest()
print(f"Saved {args.out} ({os.path.getsize(args.out) / 2**20:.1f} MiB, md5 {md5})")
