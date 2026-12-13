import sys, importlib.metadata as md

print(f"Python: {sys.version}")
import keras
print(f"Keras: {keras.__version__} (backend: {keras.config.backend()})")

for pkg, mod in (("TensorFlow", "tensorflow"), ("JAX", "jax")):
    try:
        m = __import__(mod)
        print(f"{pkg}: {m.__version__}")
    except ImportError:
        print(f"{pkg}: not installed")

try:
    print(f"tf-keras: {md.version("tf-keras")}")
except md.PackageNotFoundError:
    print("tf-keras: not installed")
