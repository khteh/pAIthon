import argparse, h5py, numpy, tensorflow as tf, matplotlib.pyplot as plt
from types import SimpleNamespace
from tensorflow.keras.utils import plot_model
from tensorflow.keras.applications import ResNet152V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Input, Add, Dense, Dropout, Activation, GlobalAveragePooling2D, Flatten, Conv2D, AveragePooling2D, MaxPooling2D, BatchNormalization, Normalization
from tensorflow.keras.layers import RandomRotation, RandomTranslation, RandomZoom, Resizing
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.regularizers import l2
from tensorflow.keras.initializers import random_uniform, glorot_uniform, constant, identity
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateLearningRateScheduleCallback, CreateTensorBoardCallback
from tensorflow.keras.callbacks import TerminateOnNaN
from .SignsLanguageDigits import SignsLanguageDigits
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

class ResNet152V2SignsLanguageDigits(SignsLanguageDigits):
    """
    https://github.com/fchollet/deep-learning-models/blob/master/resnet50.py
    Very deep "plain" networks don't work in practice because vanishing gradients make them hard to train.
    Skip connections help address the Vanishing Gradient problem. They also make it easy for a ResNet block to learn an identity function.
    There are two main types of blocks: The identity block and the convolutional block.
    Very deep Residual Networks are built by stacking these blocks together.
    """
    _image_size:int = None# ResNet152V2 input size: the 64x64 images are upscaled to this. See BuildModel
    _num_layers_to_tune:int = None # Phase 2 unfreezes this many of the base model's top layers. The later layers hold the most task-specific features.
    _head_epochs:int = None # Phase 1 epochs: train only the new layers on top of the frozen base model
    def __init__(self, name:str, grayscale:bool, path, input_shape, batch_size:int, learning_rate:float, image_size:int, head_epochs:int, num_layers_to_tune:int):
        super().__init__(name, grayscale, path, input_shape, batch_size, learning_rate)
        self._image_size = image_size
        self._head_epochs = head_epochs
        self._num_layers_to_tune = num_layers_to_tune
    def BuildModel(self):
        """
        The details of this ResNet-50 model are:
        - Zero-padding pads the input with a pad of (3,3)
        - Stage 1:
            - The 2D Convolution has 64 filters of shape (7,7) and uses a stride of (2,2). 
            - BatchNorm is applied to the 'channels' axis of the input.
            - MaxPooling uses a (3,3) window and a (2,2) stride.
        - Stage 2:
            - The convolutional block uses three sets of filters of size [64,64,256], "f" is 3, and "s" is 1.
            - The 2 identity blocks use three sets of filters of size [64,64,256], and "f" is 3.
        - Stage 3:
            - The convolutional block uses three sets of filters of size [128,128,512], "f" is 3 and "s" is 2.
            - The 3 identity blocks use three sets of filters of size [128,128,512] and "f" is 3.
        - Stage 4:
            - The convolutional block uses three sets of filters of size [256, 256, 1024], "f" is 3 and "s" is 2.
            - The 5 identity blocks use three sets of filters of size [256, 256, 1024] and "f" is 3.
        - Stage 5:
            - The convolutional block uses three sets of filters of size [512, 512, 2048], "f" is 3 and "s" is 2.
            - The 2 identity blocks use three sets of filters of size [512, 512, 2048] and "f" is 3.
        - The 2D Average Pooling uses a window (pool_size) of shape (2,2).
        - The 'flatten' layer doesn't have any hyperparameters.
        - The Fully Connected (Dense) layer reduces its input to the number of classes using a softmax activation.

        Stage-wise implementation of the architecture of the popular ResNet50:
        CONV2D -> BATCHNORM -> RELU -> MAXPOOL -> CONVBLOCK -> IDBLOCK*2 -> CONVBLOCK -> IDBLOCK*3
        -> CONVBLOCK -> IDBLOCK*5 -> CONVBLOCK -> IDBLOCK*2 -> AVGPOOL -> FLATTEN -> DENSE 

        Arguments:
        input_shape -- shape of the images of the dataset
        classes -- integer, number of classes

        Returns:
        model -- a Model() instance in Keras

        NOTE (Dec 2026): accuracy was only ~75%. Changes, all part of the standard Keras transfer-learning recipe
        (https://keras.io/guides/transfer_learning/):
        1. Learning rate: main passed 0.00001 and compile() multiplied it by 0.1, so Adam trained at 0.000001. The new Dense output layer starts
           from random weights and barely moved in 100 epochs. Now 0.001 for the new layers, then 0.0001 (learning_rate / 10) for fine-tuning (TrainModel).
        2. Two training phases (TrainModel) instead of one:
           Phase 1: the whole pretrained ResNet152V2 is frozen; only the new layers on top are trained, with a normal learning rate.
           Phase 2: unfreeze the top num_layers_to_tune layers (constructor argument, 20) and continue with a 10x smaller learning rate.
           Previously the top 30 layers were trainable from the start, while the new output layer was still random. Its large, random
           gradients flow back into those pretrained layers and damage the ImageNet features before the output layer has learned anything.
        3. BatchNormalization stays in inference mode: the base model is called with training=False, and its BatchNormalization layers are
           never unfrozen. Otherwise, when they are unfrozen, they replace the mean/variance learned on ImageNet with statistics from our
           small batches of 32, which throws the pretrained layers off.
        """
        if not self._model:
            inputs = Input(shape=self._input_shape)
            # NOTE (Dec 2026): two additions, after test accuracy of 0.9020 (RGB) / 0.8816 (grayscale), behind the small CNN's 0.9755 / 0.9898.
            # With both at 128x128: 0.9224 / 0.9592. Then at 224x224, with phase 2 at learning_rate / 10 and early stopping on val_loss: 0.9959 / 0.9918.
            # 1. Data augmentation, the same settings as the small CNN (SignsLanguageDigits) and ResNet-50 (Resnet50_SignsLanguageDigits).
            #    On ResNet-50 it raised grayscale test accuracy from 0.8898 to 0.9857. Even phase 1 overfitted without it: each image reaches the output
            #    layer as 2,048 numbers, more than the ~1,600 training images, so a single Dense layer could fit the training set almost perfectly.
            #    Active only during fit(); they do nothing during evaluate() and predict(). Applied at 64x64, before resizing: cheaper.
            x = RandomRotation(0.08)(inputs) # up to +/- 0.08 * 360 = ~29 degrees
            x = RandomTranslation(0.1, 0.1)(x) # up to 10% of height / width
            x = RandomZoom(0.1)(x)
            # 2. Upscale the 64x64 images to image_size (constructor argument, 224) before the pretrained network. ResNet152V2 shrinks its input 32x,
            #    so 64x64 ended as a 2x2 grid of features; at 128x128 it's 4x4, at 224x224 7x7. The ImageNet features were learned on 224x224 photos,
            #    where hands and fingers span many more pixels. Upscaling adds no new detail, but it lets the pretrained filters see shapes at the scale
            #    they learned. Costs about (image_size / 64)^2 the GPU memory and time per step: ~4x at 128, ~12x at 224. If that runs out of
            #    GPU memory, lower the batch size to 16.
            #    The model's input stays 64x64, so the data pipeline, Evaluate() and PredictSign() are unchanged.
            x = Resizing(self._image_size, self._image_size)(x) # bilinear interpolation
            base_model = ResNet152V2(input_shape = (self._image_size, self._image_size, 3), include_top=False)
            print("Number of layers in the base model: ", len(base_model.layers))
            base_model.trainable = False # Phase 1: freeze the entire pretrained model. TrainModel() unfreezes its top layers in phase 2
            # training=False: run the base model in inference mode, so its BatchNormalization layers use their ImageNet mean/variance
            # even after layers are unfrozen in phase 2. (Calling the base model as one layer also lets TrainModel() find it by name.)
            x = base_model(x, training=False)
            # add the new Multi-class classification layers
            # use global avg pooling to summarize the info in each channel
            x = GlobalAveragePooling2D(name="AveragePooling")(x)
            x = BatchNormalization()(x)
            # include dropout with probability of 0.2 to avoid overfitting
            x = Dropout(0.2, name="FinalDropout")(x)
            outputs = Dense(self._classes, name="FinalOutput", activation="softmax", kernel_initializer = glorot_uniform(seed=0), kernel_regularizer=l2(0.01))(x) # Decrease to fix high bias; Increase to fix high variance.
            # Create model
            self._model = Model(inputs, outputs)
            self._model.name = self._name
            self._model.compile(
                    loss=CategoricalCrossentropy(from_logits=False), # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to softmax activation which is typically used for multiclass classification
                    optimizer=Adam(learning_rate=self._learning_rate), # Phase 1: only the new layers train, so a normal learning rate (0.001) is safe. Phase 2 recompiles with learning_rate / 10 (TrainModel)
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
        """
        Two-phase transfer learning, the standard Keras recipe (https://keras.io/guides/transfer_learning/). See also the NOTEs in BuildModel.

        Phase 1 (up to head_epochs = 10 epochs): the whole pretrained ResNet152V2 is frozen and only the new layers on top train, at learning_rate (0.001).
                These layers start from random weights and have a long way to go, so they need big steps.
                Originally, the top 30 pretrained layers were trainable from the first step. The random output layer then sent large, meaningless
                updates back into them and damaged the ImageNet features before it had learned anything.
        Phase 2 (the remaining epochs): the top num_layers_to_tune = 20 layers of the base model are unfrozen, except BatchNormalization, and training
                continues at learning_rate / 10 (0.0001). The top layers of ResNet152V2 learned their features from ~1.2 million ImageNet images:
                the smaller steps nudge them towards hand signs instead of replacing them.
                Of those 20 layers, only 5 are convolutions with weights to train: 5 are BatchNormalization (kept frozen), the rest are activations,
                padding, pooling and additions, which have no weights.
                Epoch numbers carry on from phase 1, and one plot covers both phases.
        BatchNormalization keeps its ImageNet statistics: the base model runs with training=False, and its BatchNormalization layers are never unfrozen.
                Otherwise they'd re-learn their statistics from our small batches of 32, which throws the pretrained layers off.
        Early stopping (the circuit breaker, on val_loss) applies to each phase separately.

        Why the phase 2 step size matters with Adam: Adam scales each update so that each weight moves by roughly the learning rate per step,
        however big or small the gradient is. So the learning rate sets how far each pretrained weight can drift:

        Learning rate	Max drift per weight per epoch (72 steps)
        0.001	        ~0.07
        0.0001	        ~0.007
        0.00001	        ~0.0007

        Convolution weights in a trained network are typically only a few hundredths in size. At 0.001, the pretrained weights could be pushed as far
        as their own size in a single epoch: in effect retrained from ~2,300 images, losing what ImageNet taught them.
        Phase 2 first used 0.00001 (learning_rate / 100), the value the Keras transfer-learning guide uses. The learning curves showed phase 2
        working but climbing slowly, so it was raised to 0.0001 (learning_rate / 10). Together with 224x224 input and early stopping on val_loss,
        test accuracy went from 0.9224 (RGB) / 0.9592 (grayscale) to 0.9959 / 0.9918.

        How to tell from the phase 2 curves whether the learning rate is right:
        1. Validation accuracy barely changes in phase 2: the steps are too small. Raise it.
        2. Validation accuracy drops, or training accuracy shoots up while validation falls: it's too large, or fine-tuning is overfitting.
           Go smaller, or unfreeze fewer layers (num_layers_to_tune).
        """
        if not self._trained or retrain:
            # TerminateOnNaN: stop at the first batch whose loss is NaN. A random NaN (seen late in ResNet-50 training) otherwise wasted another 10 epochs
            # (until early stopping) with useless NaN weights. Early stopping still restores the best epoch's weights when training ends, so the
            # saved model is the last good one.
            callbacks = [CreateTensorBoardCallback(self._name), self._circuit_breaker, CreateLearningRateScheduleCallback(), TerminateOnNaN()] # used by both phases
            base_model = self._model.get_layer("resnet152v2")
            # Phase 1
            print(f"\n=== Phase 1: train the new layers, base model frozen, learning rate {self._learning_rate} ===")
            history1 = self._model.fit(self._train_dataset, epochs=self._head_epochs, shuffle=False, validation_data=self._validation_dataset, callbacks=callbacks)
            # Phase 2
            base_model.trainable = True
            fine_tune_at = len(base_model.layers) - self._num_layers_to_tune
            for i, layer in enumerate(base_model.layers):
                # Freeze everything below fine_tune_at, and every BatchNormalization layer: keep its ImageNet statistics (see BuildModel)
                layer.trainable = i >= fine_tune_at and not isinstance(layer, BatchNormalization)
            print(f"Layers to fine-tune: {[layer.name for layer in base_model.layers if layer.trainable]}")
            # Changing trainable takes effect only after compile(). Recompiling keeps the weights learned in phase 1.
            self._model.compile(
                    loss=CategoricalCrossentropy(from_logits=False),
                    optimizer=Adam(learning_rate=self._learning_rate / 10),
                    metrics=['accuracy']
                )
            done = len(history1.history["loss"])
            print(f"\n=== Phase 2: fine-tune the top {self._num_layers_to_tune} layers of the base model, learning rate {self._learning_rate / 10} ===")
            # initial_epoch: continue the epoch numbering from phase 1, so the progress bar and TensorBoard show one continuous run
            history2 = self._model.fit(self._train_dataset, epochs=done + epochs - self._head_epochs, initial_epoch=done, shuffle=False, validation_data=self._validation_dataset, callbacks=callbacks)
            self._trained = True
            # One plot for both phases: join the per-epoch lists of the two runs
            history = SimpleNamespace(history={k: history1.history[k] + history2.history.get(k, []) for k in history1.history})
            PlotModelHistory(f"{self._name} {'Grayscale' if isGrayscale else 'RGB'} Multi-class Classifier", history)
            if self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")
        self._model.evaluate(self._test_dataset)
        self.Evaluate()

    def _PreprocessData(self, data):
        """
        Each Keras Application expects a specific kind of input preprocessing. 
        For ResNet, call keras.applications.resnet_v2.preprocess_input on your inputs before passing them to the model. 
        resnet_v2.preprocess_input will scale input pixels between -1 and 1.
        
        data: A floating point numpy.array or a backend-native tensor, 3D or 4D with 3 color channels, with values in the range [0, 255]. 
              The preprocessed data are written over the input data if the data types are compatible. To avoid this behaviour, numpy.copy(x) can be used.

        Returns: Preprocessed array with type float32. The inputs pixel values are scaled between -1 and 1, sample-wise.

        NOTE (Dec 2026): grayscale (-g) images have 1 channel, but ResNet152V2's ImageNet weights expect 3 (its first convolution's
        kernels are 7x7x3). Grayscale images are now turned into 3 identical channels (R = G = B) here, so grayscale works with the
        pretrained model. The model's input is always 64x64x3 (see __main__); _UnProcessData already reverses this for display.
        (Was: assert 3 == data.shape[-1], so -g failed.)
        """
        print(f"\n=== {self._PreprocessData.__name__} ===")
        if data.shape[-1] == 1:
            data = numpy.repeat(numpy.asarray(data, dtype=numpy.float32), 3, axis=-1) # (..., 64, 64, 1) -> (..., 64, 64, 3)
        assert 3 == data.shape[-1], f"Expected 1 (grayscale) or 3 (RGB) channels, got {data.shape[-1]}"
        return preprocess_input(data)

    def _undo_resnetv2_preprocess_np(self, data):
        # https://github.com/keras-team/keras/issues/21829
        out = (data + 1.0) * 127.5
        return numpy.clip(out, 0, 255).astype(numpy.uint8)

    def _undo_grayscale_to_rgb_np(self, data_rgb):
        gray = data_rgb[..., 0]   # works because R=G=B
        return numpy.expand_dims(gray, axis=-1)

    def _UnProcessData(self, data):
        rgb = self._undo_resnetv2_preprocess_np(data)
        gray = self._undo_grayscale_to_rgb_np(rgb)
        return gray, rgb
    
    def ShowGrayscaleDataset(self):
        print(f"\n=== {self.ShowGrayscaleDataset.__name__} ===")
        X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
        Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
        X = X[..., numpy.newaxis] # Add a single grayacale channel
        print(f"X: {X.shape}, Y_test: {Y.shape}, X mean: {numpy.mean(X)}, [{numpy.min(X)}, {numpy.max(X)}]")
        fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
        # Use tight_layout with h_pad to adjust vertical padding
        # Adjust h_pad for more/less vertical space
        fig.tight_layout(h_pad=2.0, rect=[0, 0.03, 1, 0.95]) #[left, bottom, right, top]
        for i, ax in enumerate(axes.flat):
            # Select random indices
            index = rng.integers(X.shape[0], size=1)
            image = X[index][0, :, :, :] # Remove the first dimension (batch)
            #print(f"X: {numpy.mean(input)} [{numpy.min(input)}, {numpy.max(input)}]")
            print(f"image {image.shape}: mean: {numpy.mean(image)} [{numpy.min(image)}, {numpy.max(image)}]")
            # Display the image
            ax.imshow(image)
            ax.set_axis_off()
        fig.suptitle("Grayscale Dataset", fontsize=22, fontweight="bold")
        plt.show()
        return numpy.mean(X), numpy.min(X), numpy.max(X)
       
    def ShowGrayscaleConvertedToRGBDataset(self):
        print(f"\n=== {self.ShowGrayscaleConvertedToRGBDataset.__name__} ===")
        X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
        X = X[..., numpy.newaxis] # Add a single grayacale channel
        X = numpy.asarray([self._convert_grayscale_to_rgb(tf.convert_to_tensor(i)) for i in X])
        Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
        print(f"X: {X.shape}, Y_test: {Y.shape}, X mean: {numpy.mean(X)}, [{numpy.min(X)}, {numpy.max(X)}]")
        fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
        # Use tight_layout with h_pad to adjust vertical padding
        # Adjust h_pad for more/less vertical space
        fig.tight_layout(pad=2.0, rect=[0, 0.03, 1, 0.95]) #[left, bottom, right, top]
        for i, ax in enumerate(axes.flat):
            # Select random indices
            index = rng.integers(X.shape[0], size=1)
            image = X[index][0, :, :, :] # Remove the first dimension (batch)
            print(f"image {image.shape}: mean: {numpy.mean(image)} [{numpy.min(image)}, {numpy.max(image)}]")
            # Display the image
            ax.imshow(image)
            ax.set_axis_off()
        fig.suptitle("Grayscale Processed Dataset", fontsize=22, fontweight="bold")
        plt.show()
        return numpy.mean(X), numpy.min(X), numpy.max(X)

    def ShowGrayscaleConvertedToRGBProcessedDataset(self):
        print(f"\n=== {self.ShowGrayscaleConvertedToRGBProcessedDataset.__name__} ===")
        X = numpy.load("data/SignsLanguage/X.npy") # (2062, 64, 64)
        Y = numpy.load("data/SignsLanguage/Y.npy") # (2062, 10)
        X = X[..., numpy.newaxis] # Add a single grayacale channel
        X_rgb1 = numpy.asarray([self._convert_grayscale_to_rgb(tf.convert_to_tensor(i)) for i in X])
        print(f"X_rgb1: {X_rgb1.shape}, Y_test: {Y.shape}, X_rgb1 mean: {numpy.mean(X_rgb1)}, [{numpy.min(X_rgb1)}, {numpy.max(X_rgb1)}]")
        X_rgb = numpy.asarray([self._convert_grayscale_to_rgb(tf.convert_to_tensor(i)) for i in X]) * 255 # fit it again in the RGB scale , once it is done you can then directly apply the linear function
        print(f"X_rgb: {X_rgb.shape}, Y_test: {Y.shape}, X_rgb mean: {numpy.mean(X_rgb)}, [{numpy.min(X_rgb)}, {numpy.max(X_rgb)}]")
        X = self._PreprocessData(X_rgb)
        print(f"X: {X.shape}, Y_test: {Y.shape}, X mean: {numpy.mean(X)} [{numpy.min(X)},{numpy.max(X)}]")
        gray, rgb = self._UnProcessData(X)
        print(f"gray: {gray.shape}, gray mean: {numpy.mean(gray)}, [{numpy.min(gray)}, {numpy.max(gray)}]")
        print(f"rgb: {rgb.shape}, rgb mean: {numpy.mean(rgb)}, [{numpy.min(rgb)}, {numpy.max(rgb)}]")
        fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
        # Use tight_layout with h_pad to adjust vertical padding
        # Adjust h_pad for more/less vertical space
        fig.tight_layout(pad=2.0, rect=[0, 0.03, 1, 0.95]) #[left, bottom, right, top]
        for i, ax in enumerate(axes.flat):
            # Select random indices
            index = rng.integers(rgb.shape[0], size=1)
            image = rgb[index][0, :, :, :] # Remove the first dimension (batch)
            print(f"image {image.shape}: mean: {numpy.mean(image)} [{numpy.min(image)}, {numpy.max(image)}]")
            # Display the image
            ax.imshow(image)
            ax.set_axis_off()
        fig.suptitle("Grayscale RGB Processed Dataset", fontsize=22, fontweight="bold")
        plt.show()
        return numpy.mean(rgb), numpy.min(rgb), numpy.max(rgb)

    def ShowRGBProcessedDataset(self):
        print(f"\n=== {self.ShowRGBProcessedDataset.__name__} ===")
        # This dataset only has 6 classes: [0:5] and is RGB. The Y is a single-value vector - SparseCategoricalCrossEntropy.
        train_dataset = h5py.File('data/SignsLanguage/train_signs.h5', "r")
        test_dataset = h5py.File('data/SignsLanguage/test_signs.h5', "r")
        X_train = numpy.array(train_dataset["train_set_x"][:]) # (1080, 64, 64, 3)
        Y_train = self._convert_labels_to_one_hot(numpy.array(train_dataset["train_set_y"][:])) # (1080,)

        X_test = numpy.array(test_dataset["test_set_x"][:]) # (120, 64, 64, 3)
        Y_test = self._convert_labels_to_one_hot(numpy.array(test_dataset["test_set_y"][:])) # (120,)

        print(f"_X_train: {X_train.shape}, Y_train: {Y_train.shape}, X_train mean: {numpy.mean(X_train)}, [{numpy.min(X_train)}, {numpy.max(X_train)}]")
        X = self._PreprocessData(X_train)
        print(f"X: {X.shape}, X mean: {numpy.mean(X)} [{numpy.min(X)},{numpy.max(X)}]")
        gray, rgb = self._UnProcessData(X)
        print(f"gray: {gray.shape}, gray mean: {numpy.mean(gray)}, [{numpy.min(gray)}, {numpy.max(gray)}]")
        print(f"rgb: {rgb.shape}, rgb mean: {numpy.mean(rgb)}, [{numpy.min(rgb)}, {numpy.max(rgb)}]")

        fig, axes = plt.subplots(5, 5, constrained_layout=True, figsize=(20, 20)) # figsize = (width, height)
        # Use tight_layout with h_pad to adjust vertical padding
        # Adjust h_pad for more/less vertical space
        fig.tight_layout(pad=2.0, rect=[0, 0.03, 1, 0.95]) #[left, bottom, right, top]
        for i, ax in enumerate(axes.flat):
            # Select random indices
            index = rng.integers(rgb.shape[0], size=1)
            image = rgb[index][0, :, :, :] # Remove the first dimension (batch)
            print(f"image {image.shape}: mean: {numpy.mean(image)} [{numpy.min(image)}, {numpy.max(image)}]")
            # Display the image
            ax.imshow(image)
            ax.set_axis_off()
        fig.suptitle("Grayscale RGB Processed Dataset", fontsize=22, fontweight="bold")
        plt.show()
        return numpy.mean(rgb), numpy.min(rgb), numpy.max(rgb)

def DataProcessingTests():
    print(f"\n=== {DataProcessingTests.__name__} ===")
    model = f"models/ResNet152V2SignsLanguageDigits_{'grayscale' if args.grayscale else 'RGB'}.keras"
    signs = ResNet152V2SignsLanguageDigits("ResNet152V2SignsLanguageDigits", args.grayscale, model, (64, 64, 3), 32, 0.001, 224, 10, 20) # Same arguments as __main__. (Was missing the last three: TypeError)
    mean, min, max = signs.ShowGrayscaleDataset()
    assert 0.0 == min
    assert 1.0 == max
    mean, min, max = signs.ShowGrayscaleConvertedToRGBDataset()
    assert 0.0 == min
    assert 1.0 == max
    mean, min, max = signs.ShowGrayscaleConvertedToRGBProcessedDataset()
    assert min >= 0.0, f"min: {min}"
    assert max <= 255.0, f"max: {max}"
    assert mean >= min and mean <= max, f"mean: {mean}"
    mean, min, max = signs.ShowRGBProcessedDataset()
    assert min >= 0.0, f"min: {min}"
    assert max <= 255.0, f"max: {max}"
    assert mean >= min and mean <= max, f"mean: {mean}"

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Resnet Signs Language multi-class classifier')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    parser.add_argument('-g', '--grayscale', action='store_true', help='Use grayscale model')
    args = parser.parse_args()
    # Must run BEFORE anything touches the GPU, i.e. before ResNet152V2SignsLanguageDigits(...): its constructor already runs TensorFlow ops (_PrepareData).
    # Once TensorFlow has initialized the GPU, set_memory_growth() can no longer be changed ("Physical devices cannot be modified after being initialized").
    # Without memory growth, TensorFlow tries to reserve most of the GPU memory up front, and fails with CUDA_ERROR_OUT_OF_MEMORY when another process
    # (another training run, Jupyter, the desktop) is already using some of it. With it, TensorFlow allocates only what the model needs, as it needs it.
    InitializeGPU()
    model = f"models/ResNet152V2SignsLanguageDigits_{'grayscale' if args.grayscale else 'RGB'}.keras"
    signs = ResNet152V2SignsLanguageDigits("ResNet152V2SignsLanguageDigits", args.grayscale, model, (64, 64, 3), 32, 0.001, 224, 10, 20)
    # Arguments: input (64, 64, 3): always 3 channels, also with -g: _PreprocessData repeats the grayscale channel, since the ImageNet weights need RGB input.
    #            batch size 32; learning_rate 0.001 for phase 1, / 10 = 0.0001 for phase 2 (originally 0.00001 x 0.1 in compile(): far too small);
    #            image_size 224 (upscaled from 64, see BuildModel); head_epochs 10 (phase 1); num_layers_to_tune 20 (phase 2). See TrainModel
    #DataProcessingTests()
    signs.BuildModel()
    #InitializeGPU()
    signs.TrainModel(200, args.grayscale, args.retrain)
    #signs.Evaluate()
    signs.PredictSign("images/my_handsign0.jpg", 2, args.grayscale)
    signs.PredictSign("images/my_handsign1.jpg", 1, args.grayscale)
    signs.PredictSign("images/my_handsign2.jpg", 3, args.grayscale)
    signs.PredictSign("images/my_handsign3.jpg", 5, args.grayscale)
    signs.PredictSign("images/my_handsign4.jpg", 5, args.grayscale)