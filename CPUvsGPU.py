import os, timeit
os.environ.setdefault("KERAS_BACKEND", "jax")
import keras
from keras import ops
from utils.GPU import InitializeGPU
# https://colab.research.google.com/notebooks/gpu.ipynb#scrollTo=Y04m-jvKRDsJ
InitializeGPU()
# keras.device() places the ops on a device on any backend (JAX, TensorFlow, PyTorch), as tf.device() did on TensorFlow
try:
  gpus = keras.distribution.list_devices("gpu")
except RuntimeError: # JAX raises "Unknown backend: 'gpu' requested" when it has no GPU, where TensorFlow returns an empty list
  gpus = []
if not gpus:
  print(
      '\n\nThis error most likely means that this notebook is not '
      'configured to use a GPU.  Change this in Notebook Settings via the '
      'command palette (cmd/ctrl-shift-P) or the Edit menu.\n\n')
  raise SystemError('GPU device not found')
print(f'Found GPU at: {gpus[0]} (backend: {keras.config.backend()})')

def convolve(device:str):
  """
  A 32x7x7x3 convolution over random 100x100x100x3 images (batch x height x width x channel), on the given device.
  ops.convert_to_numpy() waits for the result: JAX (and TensorFlow on GPU) return before the device has finished, so without it timeit would only time the dispatch.
  """
  with keras.device(device):
    random_image = keras.random.normal((100, 100, 100, 3))
    net = keras.layers.Conv2D(32, 7)(random_image)
    return ops.convert_to_numpy(ops.sum(net))

def cpu():
  return convolve("cpu:0")

def gpu():
  return convolve("gpu:0")

# We run each op once to warm up; see: https://stackoverflow.com/a/45067900
cpu()
gpu()

# Run the op several times.
print('Time (s) to convolve 32x7x7x3 filter over random 100x100x100x3 images '
      '(batch x height x width x channel). Sum of ten runs.')
print('CPU (s):')
cpu_time = timeit.timeit('cpu()', number=10, setup="from __main__ import cpu")
print(cpu_time)
print('GPU (s):')
gpu_time = timeit.timeit('gpu()', number=10, setup="from __main__ import gpu")
print(gpu_time)
print('GPU speedup over CPU: {}x'.format(int(cpu_time/gpu_time)))
