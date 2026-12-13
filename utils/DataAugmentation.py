import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Resizing, Rescaling, RandomFlip, RandomRotation, RandomTranslation, RandomZoom
# https://www.tensorflow.org/tutorials/images/data_augmentation

def ResizeRescale(ds, size: int):
    resize_rescale = Sequential([
        Resizing(size, size),
        Rescaling(1./255)
    ])
    return ds.map(lambda x, y: (resize_rescale(x, training = True), y), num_parallel_calls = tf.data.AUTOTUNE)

def data_augmenter(flip: bool = True, rotation: float = 0.2, translation: float = 0.2, zoom: float = 0.2, keep_aspect_ratio: bool = False):
    '''
    Create a Sequential model composed of 2 layers
    Arguments:
        flip -- randomly flip images horizontally. Turn this off when a mirrored image would belong to a different class, e.g. "turn left" vs "turn right" road signs.
        rotation -- maximum random rotation as a fraction of a full circle: 0.2 = up to ±72 degrees, 0.05 = up to ±18 degrees.
        translation -- maximum random shift, as a fraction of height and of width.
        zoom -- maximum random zoom in or out, as a fraction of the image size.
        keep_aspect_ratio -- True: zoom height and width by the same random amount, so shapes keep their proportions.
                             False: zoom each by its own random amount, which can also stretch or squash the image.
    Returns:
        tf.keras.Sequential
    datagen = ImageDataGenerator(
        rotation_range=40, #
        width_shift_range=0.2, #
        height_shift_range=0.2, #
        shear_range=0.2, # deprecated
        zoom_range=0.2, #
        horizontal_flip=True, #
        fill_mode='nearest' #)
    '''
    layers = [RandomFlip('horizontal')] if flip else []
    layers += [RandomRotation(rotation),
               RandomTranslation(translation, translation),
               RandomZoom(zoom, None if keep_aspect_ratio else zoom)] # width_factor=None: same zoom as the height
    return Sequential(layers, name = "data_augmentation")

def AugmentData(ds, augment=False, flip: bool = True, rotation: float = 0.2, translation: float = 0.2, zoom: float = 0.2, keep_aspect_ratio: bool = False):
    # Use data augmentation only on the training set.
    if augment:
        augmenter = data_augmenter(flip, rotation, translation, zoom, keep_aspect_ratio)
        # Apply the layers one at a time: each preprocessing layer works inside tf.data on any Keras backend, but calling the Sequential
        # model runs the backend's ops, and on JAX those fail on tf.data's TensorFlow tensors ("Cannot convert a symbolic tf.Tensor").
        # tf.data, the data is a TensorFlow symbolic tensor with no values yet, and JAX needs actual values.
        # It fails because Sequential doesn't know how to switch to TensorFlow inside tf.data, but each preprocessing layer does. 
        # Here are why:
        # 1. tf.data doesn't pass real data to the mapped function. ds.map(f) calls f once to build a TensorFlow graph, and runs that graph for every batch. 
        #    During that call, f gets placeholders with shapes but no values. In the test, the input was SymbolicTensor Tensor("args_0:0", shape=(None, 64, 64, 3), dtype=float32).
        # 2. Each preprocessing layer checks for this and switches backends. RandomRotation, RandomTranslation and RandomZoom inherit from Keras's DataLayer, whose __call__ begins:
        #    if (... and backend_utils.in_tf_graph() ...):
        #       # We're in a TF graph, e.g. a tf.data pipeline.
        #       self.backend.set_backend("tensorflow")
        #    So for that call, the layer uses TensorFlow ops, which can go into the graph, then switches back to JAX. That's why calling the layers one at a time works, whatever backend Keras uses.
        # 3. A Sequential model has no such check. It's a normal Keras Model, not a DataLayer, so it runs with the global backend, which is now JAX. 
        #    The first thing it does is convert its input with jax.numpy.asarray(...). JAX needs actual numbers, and a symbolic tensor has none until the graph runs, 
        #    So it raises: NotImplementedError: Cannot convert a symbolic tf.Tensor (args_0:0) to a numpy array.
        #    The DataLayer check is never reached, because the model fails before it calls its layers.
        def augment(x):
            for layer in augmenter.layers:
                x = layer(x, training = True)
            return x
        ds = ds.map(lambda x, y: (augment(x), y), num_parallel_calls = tf.data.AUTOTUNE)
    # Use buffered prefetching on all datasets.
    return ds.prefetch(buffer_size=tf.data.AUTOTUNE)