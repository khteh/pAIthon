import os
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
import argparse, numpy, h5py, tensorflow as tf, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from keras.utils import plot_model
from keras.preprocessing import image
from keras.losses import CategoricalCrossentropy
from keras.models import Sequential, load_model
from keras.layers import Input, Conv2D, ReLU, MaxPool2D, Dropout, Flatten, Dense, BatchNormalization, Normalization, GlobalAveragePooling2D
from keras.optimizers import Adam
from keras.callbacks import TerminateOnNaN
from keras.regularizers import l2
from utils.DataAugmentation import AugmentData
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback, CreateLearningRateScheduleCallback
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

class SignsLanguageDigits():
    """
    A convolution NN which differentiates among 6 sign language digits.
    """
    _input_shape = None
    _classes: int = None
    _X_train: numpy.array = None
    _Y_train: numpy.array = None
    _X_cv: numpy.array = None
    _Y_cv: numpy.array = None
    _X_test: numpy.array = None
    _Y_test: numpy.array = None
    _model = None
    _model_path:str = None
    _circuit_breaker = None
    _learning_rate_schedule = None
    _batch_size: int = None
    _learning_rate: float = None
    _train_dataset = None
    _validation_dataset = None
    _test_dataset = None
    _trained:bool = None
    _name:str = None
    _grayscale: bool = None
    def __init__(self, name:str, grayscale:bool, path, input_shape, batch_size:int, learning_rate:float):
        self._name = name
        self._grayscale = grayscale
        self._input_shape = input_shape
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        self._model_path = path
        self._PrepareData()
        # Early stopping watches validation LOSS, for this model and the two ResNet subclasses, which inherit it. With ~490 validation images,
        # accuracy moves in steps of ~0.2% and jumps around; loss changes smoothly and shows slow progress that accuracy hides.
        # With "val_accuracy", a ResNet152V2 RGB run stopped at epoch 47 while training accuracy and validation loss were still improving.
        # Patience 10 leaves the learning-rate schedule (TrainModel) room to act: it reduces after 5 epochs without an improvement of more
        # than 1e-4, while early stopping counts any improvement, so the learning rate can be halved several times before training stops.
        self._circuit_breaker = CreateCircuitBreakerCallback("val_loss", "min", 10)
        self._learning_rate_schedule = CreateLearningRateScheduleCallback()
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._model = load_model(self._model_path)
            self._trained = True

    def _ConvBlock(self, filters:int, name:str):
        """
        CONV2D 3x3 -> BN -> RELU -> CONV2D 3x3 -> BN -> RELU -> MAXPOOL 2x2 (halves height and width).
        use_bias=False: BatchNormalization right after the convolution has its own shift (beta), so a convolution bias would be redundant.
        """
        return [Conv2D(filters, (3,3), strides=(1,1), padding="same", use_bias=False, name=f"{name}_conv1"),
                BatchNormalization(axis=-1, name=f"{name}_bn1"),
                ReLU(name=f"{name}_relu1"),
                Conv2D(filters, (3,3), strides=(1,1), padding="same", use_bias=False, name=f"{name}_conv2"),
                BatchNormalization(axis=-1, name=f"{name}_bn2"),
                ReLU(name=f"{name}_relu2"),
                MaxPool2D((2,2), strides=(2,2), name=f"{name}_pool")]

    def BuildModel(self):
        """
        NOTE (Dec 2026): replaced the original course architecture, which only reached ~70% (RGB) / ~60% (grayscale):
            CONV2D(8, 4x4) -> BN -> RELU -> Dropout(0.3) -> MAXPOOL(8x8) -> CONV2D(16, 2x2) -> BN -> RELU -> Dropout(0.3) -> MAXPOOL(4x4) -> FLATTEN -> DENSE(l2=0.01)
        That model had only ~1,700 parameters and was UNDERFITTING (high bias): training accuracy was barely above validation accuracy (~73% vs ~70%).
        - The 8x8 max pool threw away most of the image right after the first layer (64x64 -> 8x8), so the network could not see finger shapes.
        - The two Dropout(0.3) and l2(0.01) are cures for overfitting (high variance). On an underfitting model they only made it worse:
          removing the two Dropouts alone raised test accuracy from ~70% to ~80%.
        - learning_rate=0.0001 was so slow that validation accuracy was still rising after 200 epochs.

        Current model: 3 blocks of CONV2D 3x3 x2 -> BN -> RELU -> MAXPOOL 2x2, with 16, 32, 64 filters (64x64 -> 32x32 -> 16x16 -> 8x8),
        -> GlobalAveragePooling2D -> Dropout(0.4) -> DENSE softmax. ~73k parameters. Measured: ~98% on validation and test (RGB) in ~50 epochs.
        - Small 3x3 kernels stacked in pairs see the same area as larger kernels with fewer parameters, and gentle 2x2 pooling keeps spatial detail.
        - GlobalAveragePooling2D averages each of the 64 feature maps to a single number, instead of Flatten's 8x8x64 = 4096 inputs to the Dense layer: far fewer weights to overfit.
        - Only ONE Dropout, at the end, where there are enough parameters to overfit. Add regularization only when training accuracy is well above validation accuracy.
        - Random rotation / translation / zoom: data augmentation of the training set, in the tf.data pipeline (_PrepareData). It hardly changes the test
          score here, because the test images come from the same two datasets, but it helps with your own photos (PredictSign), which are framed differently.

        Returns:
        model -- TF Keras model (object containing the information for the entire training process)
        """
        if not self._model:
            self._model = Sequential([
                    Input(shape=self._input_shape),
                    Normalization(axis=-1)] # Learns per-channel mean and variance from the training set: adapt() below. Data augmentation: _PrepareData
                    + self._ConvBlock(16, "B1") # 64x64 -> 32x32
                    + self._ConvBlock(32, "B2") # 32x32 -> 16x16
                    + self._ConvBlock(64, "B3") # 16x16 -> 8x8
                    + [GlobalAveragePooling2D(), # (8, 8, 64) -> (64,)
                    Dropout(0.4),
                    Dense(self._classes, name="FinalOutput", activation="softmax")
                ])
            # Without adapt(), Normalization keeps mean 0 and variance 1, i.e. does nothing. adapt() computes the training set's per-channel mean and variance.
            self._model.layers[0].adapt(self._X_train)
            self._model.compile(
                    loss=CategoricalCrossentropy(from_logits=False), # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to softmax activation which is typically used for multiclass classification
                    optimizer=Adam(learning_rate=self._learning_rate), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
                    metrics=['accuracy']
                )
            self._model.summary()
            plot_model(
                self._model,
                to_file=f"output/{self._name}.png",
                show_shapes=True,
                show_dtype=True,
                show_layer_names=True,
                rankdir="TB",
                expand_nested=True,
                show_layer_activations=True)
            
    def TrainModel(self, epochs:int, isGrayscale: bool, retrain: bool = False):
        if not self._trained or retrain:
            tensorboard = CreateTensorBoardCallback(self._name) # Create a new folder with current timestamp
            # Halve the learning rate whenever validation loss hasn't improved for 5 epochs (early stopping waits 15), so the weights settle
            # and the late-epoch swings in validation accuracy and loss shrink. See utils/TrainingUtils.CreateLearningRateScheduleCallback.
            # TerminateOnNaN: stop at the first batch whose loss is NaN. A random NaN late in ResNet-50 training otherwise wasted another 10 epochs
            # (until early stopping) with useless NaN weights. Early stopping still restores the best epoch's weights when training ends, so the
            # saved model is the last good one.
            callbacks=[tensorboard, self._circuit_breaker, self._learning_rate_schedule, TerminateOnNaN()]
            # setting shuffle=True:
            # Only when you pass the training data to fit() as in-memory arrays: NumPy arrays or tensors, as in model.fit(X_train, Y_train, ...). That's the only case where it does anything.
            # What it does: before each epoch, Keras shuffles the order of the training examples. It's already True by default, so you never need to write shuffle=True. You only write shuffle=False to turn it off. It never shuffles validation_data.
            # When it's ignored: if the training data is a tf.data.Dataset, a generator or a keras.utils.PyDataset, Keras ignores shuffle and warns about it. You saw that warning earlier in the GRU run:
            history = self._model.fit(self._train_dataset, epochs=epochs, shuffle=False, validation_data=self._validation_dataset, validation_freq=1, callbacks=callbacks) # shuffle=False: the training dataset is already shuffled. fit() defaults to shuffle=True, which Keras ignores for a tf.data.Dataset but warns about
            self._trained = True
            PlotModelHistory(f"{self._name} {'Grayscale' if isGrayscale else 'RGB'} Multi-class Classifier", history)
            if self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")
        #self._model.evaluate(self._X_test, self._Y_test)
        self._model.evaluate(self._test_dataset)
        self.Evaluate()

    def PredictSign(self, path:str, truth:int, grayscale:float = True):
        print(f"\n=== {self.PredictSign.__name__} ===")
        # keep_aspect_ratio=True: centre-crop to a square before resizing, so a 4:3 or 3:4 photo isn't squashed 1.33x along one axis.
        # The training images are square crops of hands, so keep the hand centred in your photo: the crop removes the edges of the longer side.
        img = image.load_img(path, target_size=(64, 64), keep_aspect_ratio=True)
        x = image.img_to_array(img)
        x = numpy.expand_dims(x, axis=0)
        if grayscale and x.shape[-1] == 3:
            x = tf.image.rgb_to_grayscale(x)
        elif not grayscale and x.shape[-1] == 1:
            x = self._convert_grayscale_to_rgb(x)
        x = self._PreprocessData(x)
        #print(f"Input image: {path}, shape: {x.shape} mean: {numpy.mean(x, axis=-1)}, min: {numpy.min(x, axis=-1)}, max: {numpy.max(x, axis=-1)}")
        prediction = self._model.predict(x)
        #print(f"Predictions: {prediction} sum: {numpy.sum(prediction)}")
        prediction = numpy.argmax(prediction)
        color = bcolors.OKGREEN if truth == prediction else bcolors.FAIL
        print(f"{color}Truth: {truth}, Class: {prediction}{bcolors.DEFAULT}")

    def Evaluate(self):
        """
        Evaluate the model based on test dataset.
        Caveat: The test dataset may have been proprocessed using framework-specific library. In this case, the preprocessed data needs to be reverse for matplotlib to show the original image.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        #print(f"X_test: {self._X_test.shape}, Y_test: {self._Y_test.shape}")
        fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
        # Use tight_layout with h_pad to adjust vertical padding
        # Adjust h_pad for more/less vertical space
        fig.tight_layout(pad=2.0, rect=[0, 0.03, 1, 0.95]) #[left, bottom, right, top]
        for i, ax in enumerate(axes.flat):
            # Select random indices
            index = rng.integers(self._X_test.shape[0], size=1)
            image = self._X_test[index] #[0, :, :, :] # Remove the first dimension (batch)
            #print(f"image {image.shape}: {numpy.mean(image)} [{numpy.min(image)}, {numpy.max(image)}]")
            gray, rgb = self._UnProcessData(image)
            #print(f"gray: {gray.shape}, gray mean: {numpy.mean(gray)}, [{numpy.min(gray)}, {numpy.max(gray)}]")
            #print(f"rgb: {rgb.shape}, rgb mean: {numpy.mean(rgb)}, [{numpy.min(rgb)}, {numpy.max(rgb)}]")
            # Display the image
            ax.imshow(rgb[0, :, :, :])
            
            # Predict using the Neural Network
            prediction = numpy.argmax(self._model.predict(image, verbose=0)) # Predict on the preprocessed image the model was trained on, not the display copy
            truth = numpy.argmax(self._Y_test[index])
            # Display the label above the image
            ax.set_title(f"{truth}, {prediction}", fontsize=20, pad=0, color = "green" if truth == prediction else "red")
            ax.set_axis_off()
        fig.suptitle("Label vs Prediction", fontsize=22, fontweight="bold")
        plt.show()

    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        self._classes = 10

        # This dataset only has 6 classes: [0:5] and is RGB. The Y is a single-value vector - SparseCategoricalCrossEntropy.
        train_dataset = h5py.File('data/SignsLanguage/train_signs.h5', "r")
        test_dataset = h5py.File('data/SignsLanguage/test_signs.h5', "r")
        _X_train = numpy.array(train_dataset["train_set_x"][:]) # (1080, 64, 64, 3)
        _Y_train = self._convert_labels_to_one_hot(numpy.array(train_dataset["train_set_y"][:])) # (1080,)

        _X_test = numpy.array(test_dataset["test_set_x"][:]) # (120, 64, 64, 3)
        _Y_test = self._convert_labels_to_one_hot(numpy.array(test_dataset["test_set_y"][:])) # (120,)

        if self._grayscale:
            _X_train = numpy.asarray([self._convert_rgb_to_grayscale(tf.convert_to_tensor(i)) for i in _X_train])
            _X_test = numpy.asarray([self._convert_rgb_to_grayscale(tf.convert_to_tensor(i)) for i in _X_test])

        # https://www.kaggle.com/datasets/ardamavi/sign-language-digits-dataset
        # This dataset only has 10 classes: [0:9] and is grayscale.  The Y is a one-hot vector - CategoricalCrossEntropy.
        X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
        Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
        X = X[..., numpy.newaxis] * 255 # Add a single grayacale channel. X.npy (Kaggle images) pixels are in [0, 1]; scale them to [0, 255] to match the h5 dataset in both grayscale and RGB modes
        if not self._grayscale and X.shape[-1] == 1:
            X = numpy.asarray([self._convert_grayscale_to_rgb(tf.convert_to_tensor(i)) for i in X])

        # Add the 2 sources of dataset before splitting them up to 3 datases - train/validation/test
        X_dataset = self._PreprocessData(numpy.concatenate((numpy.concatenate((_X_train, X), axis=0), _X_test), axis=0))
        Y_dataset = numpy.concatenate((numpy.concatenate((_Y_train, Y), axis=0), _Y_test), axis=0)
        # X1: (1080, 64, 64, 3), X2: (120, 64, 64, 3), X: (2062, 64, 64, 3), total: (3262, 64, 64, 3)
        print(f"X1: {_X_train.shape}, X2: {_X_test.shape}, X: {X.shape}, total: {X_dataset.shape}")
        #print(f"X mean: {numpy.mean(X_dataset, axis=-1)}, min: {numpy.min(X_dataset, axis=-1)}, max: {numpy.max(X_dataset, axis=-1)}")
        # Get 70% of the dataset as the training set. Put the remaining 30% in temporary variables: x_ and y_.
        self._X_train, x_, self._Y_train, y_ = train_test_split(X_dataset, Y_dataset, test_size=0.30, random_state=1)

        # Split the 30% subset above into two: one half for cross validation and the other for the test set
        self._X_cv, self._X_test, self._Y_cv, self._Y_test = train_test_split(x_, y_, test_size=0.50, random_state=1)

        # Delete temporary variables
        del x_, y_

        print(f"X_train: {self._X_train.shape}, Y_train: {self._Y_train.shape}, X_cv: {self._X_cv.shape}, Y_cv: {self._Y_cv.shape}, X_test: {self._X_test.shape}, Y_test: {self._Y_test.shape}")
        # X_train: (2283, 64, 64, 3), Y_train: (2283, 10), X_cv: (489, 64, 64, 3), Y_cv: (489, 10), X_test: (490, 64, 64, 3), Y_test: (490, 10)
        # Note: Using ResizeRescale results in high variance and low accuracy on test dataset. Do NOT use it in this usecase!
        # Data augmentation, for this model and the two ResNet subclasses, which inherit _PrepareData: each epoch, every training image is shown
        # randomly rotated (up to +/- 0.08 * 360 = ~29 degrees), shifted (up to 10% of height / width) and zoomed (up to 10%). No flips: a mirrored hand
        # could be a different sign. Only the training set is augmented; validation and test are not.
        # Done here, in tf.data on the CPU while the GPU trains, rather than as RandomRotation / RandomTranslation / RandomZoom layers in the models:
        # on the JAX backend those layers run in every training step and are much slower than TensorFlow's image transform op
        # (measured on CPU: 85.5 ms against 10.4 ms per batch of 32).
        self._train_dataset = AugmentData(tf.data.Dataset.from_tensor_slices((self._X_train, self._Y_train)).cache().shuffle(self._Y_train.shape[0], reshuffle_each_iteration=True).batch(self._batch_size),
                                          augment=True, flip=False, rotation=0.08, translation=0.1, zoom=0.1, keep_aspect_ratio=True) # AugmentData adds the prefetch after augmenting
        # keep_aspect_ratio=True: zoom height and width together, as the original RandomZoom(0.1) layers did. The images are square crops of hands,
        # and independent zooms would also stretch or squash the hands, which none of the training, validation or test images show.
        # the validation shuffle does nothing useful:
        #Condition	        This file	                                                                                        Effect of order
        #Loss	            CategoricalCrossentropy: each image is scored only against its own label	                        None
        #Metric	            accuracy: correct or not, per image	                                                                None
        #Use in fit()	    validation_data=self._validation_dataset with no validation_steps, so all 489 images every epoch	None: always averaged over the whole set
        #Subset taken	    no .take()	                                                                                        None
        #Last batch	        no drop_remainder, so the last partial batch is kept	                                            None: no image left out
        #BatchNormalization	uses its stored moving averages during validation	                                                None: batch grouping doesn't matter
        self._validation_dataset = tf.data.Dataset.from_tensor_slices((self._X_cv, self._Y_cv)).cache().batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._test_dataset = tf.data.Dataset.from_tensor_slices((self._X_test, self._Y_test)).cache().batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        print (f"number of training examples = {self._X_train.shape[0]}")
        print (f"number of test examples = {self._X_test.shape[0]}")
        print (f"X_train shape: {self._X_train.shape}")
        print (f"Y_train shape: {self._Y_train.shape}")
        print (f"X_cv shape: {self._X_cv.shape}")
        print (f"Y_cv shape: {self._Y_cv.shape}")
        print (f"X_test shape: {self._X_test.shape}")
        print (f"Y_test shape: {self._Y_test.shape}")
        print(f"Class#: {self._classes}")

    def _PreprocessData(self, data):
        """
        Scales pixel values from [0, 255] to [0, 1]. Subclasses override this with their own preprocessing, e.g. ResNet's preprocess_input.
        """
        return numpy.asarray(data, dtype=numpy.float32) / 255.0

    def _UnProcessData(self, data):
        """
        Reverses _PreprocessData for display. Returns (gray, rgb), both with pixel values in [0, 1].
        """
        data = numpy.asarray(data, dtype=numpy.float32)
        if data.shape[-1] == 1:
            gray = data
            rgb = numpy.repeat(data, 3, axis=-1)
        else:
            rgb = data
            gray = numpy.asarray(self._convert_rgb_to_grayscale(data))
        return gray, rgb

    def _convert_grayscale_to_rgb(self, image):
        # image is a 2D or 3D tensor (height, width, 1)
        # Replicate the single channel across 3 channels
        return tf.image.grayscale_to_rgb(image)

    def _convert_rgb_to_grayscale(self, image):
        # image is a 2D or 3D tensor (height, width, 3)
        return tf.image.rgb_to_grayscale(image)

    def _convert_labels_to_one_hot(self, data):
        # numpy.eye(): Return a 2-D array with ones on the diagonal and zeros elsewhere.
        return numpy.eye(self._classes)[data.reshape(-1)]

def ExamineRGBDataset():
    print(f"\n=== {ExamineRGBDataset.__name__} ===")
    train_dataset = h5py.File('data/SignsLanguage/train_signs.h5', "r")
    test_dataset = h5py.File('data/SignsLanguage/test_signs.h5', "r")
    X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
    Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
    X = X[..., numpy.newaxis]
    #X_rgb = [] #numpy.asarray([tf.image.grayscale_to_rgb(i) for i in X]) # numpy.apply_along_axis(tf.image.grayscale_to_rgb, axis=0, arr = X)
    X_rgb = numpy.asarray([tf.image.grayscale_to_rgb(tf.convert_to_tensor(i)) for i in X])

    _X_train = numpy.array(train_dataset["train_set_x"][:]) # (1080, 64, 64, 3)
    _Y_train = numpy.array(train_dataset["train_set_y"][:]) # (1080,)
    _X_test = numpy.array(test_dataset["test_set_x"][:]) # (120, 64, 64, 3)
    _Y_test = numpy.array(test_dataset["test_set_y"][:]) # (120,)
    # _X_train: (1080, 64, 64, 3), Y_train1: (1080,), X_test1: (120, 64, 64, 3), Y_test1: (120,), X: (2062, 64, 64), Y: (2062, 10)
    print(f"_X_train: {_X_train.shape}, Y_train1: {_Y_train.shape}, X_test1: {_X_test.shape}, Y_test1: {_Y_test.shape}, X: {X.shape}, Y: {Y.shape}, X_rgb: {X_rgb.shape}")
    _Y_train2 = numpy.eye(10)[_Y_train.reshape(-1)]
    _Y_test2 = numpy.eye(10)[_Y_test.reshape(-1)]
    print(f"Y_train2: {_Y_train2.shape}, Y_test2: {_Y_test2.shape}") # Y_train2: (1080, 10), Y_test2: (120, 10)
    print("Y_train1[:10]:")
    print(_Y_train[:10])
    print("Y_train2[:10]:")
    print(_Y_train2[:10])

def ExamineGrayscaleDataset():
    print(f"\n=== {ExamineGrayscaleDataset.__name__} ===")
    train_dataset = h5py.File('data/SignsLanguage/train_signs.h5', "r")
    test_dataset = h5py.File('data/SignsLanguage/test_signs.h5', "r")
    X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
    Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
    X = X[..., numpy.newaxis]

    _X_train = numpy.array(train_dataset["train_set_x"][:]) # (1080, 64, 64, 3)
    _Y_train = numpy.array(train_dataset["train_set_y"][:]) # (1080,)
    _X_test = numpy.array(test_dataset["test_set_x"][:]) # (120, 64, 64, 3)
    _Y_test = numpy.array(test_dataset["test_set_y"][:]) # (120,)
    _X_train = numpy.asarray([tf.image.rgb_to_grayscale(tf.convert_to_tensor(i)) for i in _X_train])
    _X_test = numpy.asarray([tf.image.rgb_to_grayscale(tf.convert_to_tensor(i)) for i in _X_test])
    # _X_train: (1080, 64, 64, 3), Y_train1: (1080,), X_test1: (120, 64, 64, 3), Y_test1: (120,), X: (2062, 64, 64), Y: (2062, 10)
    print(f"_X_train: {_X_train.shape}, Y_train1: {_Y_train.shape}, X_test1: {_X_test.shape}, Y_test1: {_Y_test.shape}, X: {X.shape}, Y: {Y.shape}")
    _Y_train2 = numpy.eye(10)[_Y_train.reshape(-1)]
    _Y_test2 = numpy.eye(10)[_Y_test.reshape(-1)]
    print(f"Y_train2: {_Y_train2.shape}, Y_test2: {_Y_test2.shape}") # Y_train2: (1080, 10), Y_test2: (120, 10)
    print("Y_train1[:10]:")
    print(_Y_train[:10])
    print("Y_train2[:10]:")
    print(_Y_train2[:10])

def ShowGrayscaleDataset():
    print(f"\n=== {ShowGrayscaleDataset.__name__} ===")
    X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
    Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
    fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
    # Use tight_layout with h_pad to adjust vertical padding
    # Adjust h_pad for more/less vertical space
    fig.tight_layout(h_pad=2.0, rect=[0, 0.03, 1, 0.92]) #[left, bottom, right, top]
    for i, ax in enumerate(axes.flat):
        # Select random indices
        index = rng.integers(X.shape[0]) # A single random image index in [0, 2062)
        input = X[index]

        #print(f"X: {numpy.mean(input)} [{numpy.min(input)}, {numpy.max(input)}]")
        #print(f"X: {numpy.mean(input_reshaped)} [{numpy.min(input_reshaped)}, {numpy.max(input_reshaped)}]")
        # Display the image
        ax.imshow(input)
        ax.set_axis_off()
    fig.suptitle("Grayscale Dataset", fontsize=22, fontweight="bold")
    plt.show()

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Signs Language multi-class classifier')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    parser.add_argument('-g', '--grayscale', action='store_true', help='Use grayscale model')
    args = parser.parse_args()
    InitializeGPU()
    ExamineRGBDataset()
    ExamineGrayscaleDataset()
    ShowGrayscaleDataset()
    model = f"models/SignsLanguageDigits_{'grayscale' if args.grayscale else 'RGB'}.keras"
    print(f"model: {model}")
    signs = SignsLanguageDigits("SignsLanguageDigits", args.grayscale, model , (64, 64, 1 if args.grayscale else 3), 32, 0.001) # learning rate was 0.0001: too slow, still improving after 200 epochs
    signs.BuildModel()
    signs.TrainModel(200, args.grayscale, args.retrain) # Converges in ~30-60 epochs; the circuit breaker stops earlier if validation accuracy stops improving
    signs.PredictSign("images/Classification/my_handsign0.jpg", 2, args.grayscale)
    signs.PredictSign("images/Classification/my_handsign1.jpg", 1, args.grayscale)
    signs.PredictSign("images/Classification/my_handsign2.jpg", 3, args.grayscale)
    signs.PredictSign("images/Classification/my_handsign3.jpg", 5, args.grayscale)
    signs.PredictSign("images/Classification/my_handsign4.jpg", 5, args.grayscale)