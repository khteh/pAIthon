import numpy
from keras import ops
from keras.applications import InceptionV3

def FrechetInceptionDistance(x, y) -> float:
    '''
    The Fréchet distance between the features of two sets of images, each (number of images, number of features).
    The same formula as frechet_distance in FrichetDistance.py: |mean_x - mean_y|^2 + trace(cov_x) + trace(cov_y) - 2 * trace(sqrt(cov_x @ cov_y))
    With fewer images (500) than features (2,048), the covariance matrices can't be inverted, and the matrix square root becomes slow and inaccurate.
    The last trace can be had without it: it's the sum of the singular values of X @ Y.T, a matrix of only 500 x 500,
    where X and Y are the features minus their mean, divided by sqrt(number of images - 1).
    '''
    x, y = numpy.asarray(x, numpy.float64), numpy.asarray(y, numpy.float64)
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    x_centred, y_centred = (x - mean_x) / numpy.sqrt(len(x) - 1), (y - mean_y) / numpy.sqrt(len(y) - 1)
    covariance_term = numpy.linalg.svd(x_centred @ y_centred.T, compute_uv=False).sum()
    return float(numpy.sum((mean_x - mean_y) ** 2) + numpy.sum(x_centred ** 2) + numpy.sum(y_centred ** 2) - 2 * covariance_term)

class InceptionFeatures():
    ''' Images (B, H, W, 3) in [-1, 1] -> features (B, 2048). Every image is resized to 299 x 299, the size InceptionV3 was trained with. '''
    def __init__(self):
        self._model = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3)) # ImageNet weights, downloaded once to ~/.keras/models

    def __call__(self, images):
        return self._model.predict_on_batch(ops.image.resize(images, (299, 299), interpolation="bilinear")) # compiled, unlike a plain call
