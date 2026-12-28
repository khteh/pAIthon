"""GPU setup that follows the active Keras backend.

The public functions keep their names and signatures, so callers don't change.

* KERAS_BACKEND=tensorflow (default): behaviour is identical to the previous version.
* KERAS_BACKEND=jax: TensorFlow is kept for tf.data only, so its GPUs are hidden and
  JAX gets the device. JAX reads its memory settings when it first creates a device
  buffer (the first model or variable), not when keras is imported, so these
  functions must be called before any model is built. They warn if called too late.

On JAX, InitializeGPU() reserves 75% of GPU memory up front (see there). To override a setting, export it before running, e.g.
    XLA_PYTHON_CLIENT_PREALLOCATE=false python -m ...
"""
import os, subprocess, warnings
import keras

_BACKEND = keras.config.backend()


# ---------- helpers for the JAX backend ----------

def _jax_initialised() -> bool:
    """True once JAX has created its device backends; later env changes have no effect."""
    try:
        from jax._src import xla_bridge
        return bool(xla_bridge._backends)
    except Exception:  # private API: if it moves, assume not initialised yet
        return False


def _set_jax_env(name: str, value: str):
    if _jax_initialised():
        warnings.warn(f"{name}={value} ignored: JAX already initialised its devices. "
                      f"Call utils.GPU functions before building any model, or export {name} before running.")
        return
    os.environ[name] = value


def _hide_gpus_from_tensorflow():
    """TF only feeds tf.data under the JAX backend; stop it from claiming GPU memory."""
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
    except ImportError:
        pass
    except RuntimeError as e:  # TF already initialised its devices
        warnings.warn(f"Could not hide GPUs from TensorFlow ({e}). tf.data may hold GPU memory.")


def _gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return len([l for l in out.splitlines() if l.strip()])
    except Exception:
        return 0


def _total_gpu_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.split()[0])
    except Exception:
        return None


# ---------- public API ----------
def InitializeGPU():
    """
    2024-12-17 12:39:33.030218: I external/local_xla/xla/stream_executor/cuda/cuda_driver.cc:1193] failed to allocate 2.2KiB (2304 bytes) from device: RESOURCE_EXHAUSTED: : CUDA_ERROR_OUT_OF_MEMORY: out of memory
    https://stackoverflow.com/questions/39465503/cuda-error-out-of-memory-in-tensorflow
    https://stackoverflow.com/questions/34199233/how-to-prevent-tensorflow-from-allocating-the-totality-of-a-gpu-memory
    https://www.tensorflow.org/api_docs/python/tf/config/experimental/set_memory_growth
    https://www.tensorflow.org/guide/gpu
    https://docs.jax.dev/en/latest/gpu_memory_allocation.html
    https://raw.githubusercontent.com/NVIDIA/open-gpu-kernel-modules/main/src/common/sdk/nvidia/inc/nvstatuscodes.h
    """
    if _BACKEND == "jax":
        _hide_gpus_from_tensorflow()
        # Reserve GPU memory up front, JAX's default, instead of growing it on demand like TF memory growth. Grown on demand, the memory
        # fragments, and XLA can't get the large scratch buffers its fastest convolution algorithms need: it logs "ran out of memory
        # trying to allocate ..." and falls back to slower ones. TF is hidden from the GPU above, so nothing else in this process competes.
        # A value exported before running wins, e.g. XLA_PYTHON_CLIENT_PREALLOCATE=false when several GPU programs run at once.
        if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
            _set_jax_env("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
        if "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ:
            _set_jax_env("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")   # share of GPU memory reserved
        # Count GPUs without touching jax.devices(): that would initialise JAX and lock its
        # memory settings before a following SetMemoryLimit() call could apply.
        print(f"{_gpu_count()} GPUs available (JAX)")
    else:
        import tensorflow as tf
        #tf.config.set_visible_devices([], 'GPU')
        #tf.debugging.set_log_device_placement(True)
        gpus = tf.config.list_physical_devices('GPU')
        print(f"{len(gpus)} GPUs available")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        os.environ['TF_GPU_ALLOCATOR'] = "cuda_malloc_async"

def SetMemoryLimit(size: int):
    """Cap GPU memory at `size` MB."""
    if _BACKEND == "jax":
        total = _total_gpu_mb()
        if not total:
            warnings.warn("SetMemoryLimit: could not read GPU memory size; no limit set for JAX.")
            return
        fraction = min(size / total, 1.0)
        _set_jax_env("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        _set_jax_env("XLA_PYTHON_CLIENT_MEM_FRACTION", f"{fraction:.3f}")
        print(f"JAX GPU memory capped at {size} MB ({fraction:.1%} of {total} MB)")
    else:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        print(f"{len(gpus)} GPUs available")
        for gpu in gpus:
            tf.config.experimental.set_virtual_device_configuration(gpu,[tf.config.experimental.VirtualDeviceConfiguration(memory_limit=size)])

def UseCPU():
    """Run on CPU only."""
    if _BACKEND == "jax":
        _hide_gpus_from_tensorflow()
        if _jax_initialised():
            warnings.warn("UseCPU ignored: JAX already initialised its devices. Export JAX_PLATFORMS=cpu before running instead.")
            return
        import jax
        jax.config.update("jax_platforms", "cpu")
    else:
        import tensorflow as tf
        # Get a list of all physical devices
        physical_devices = tf.config.list_physical_devices()

        # Filter for CPU devices
        cpu_devices = [device for device in physical_devices if device.device_type == 'CPU']

        # Set only CPU devices as visible
        tf.config.set_visible_devices(cpu_devices)
