import os
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
import keras
import argparse, numpy, pandas as pd, imageio.v3 as iio
import matplotlib.pyplot as plt
import tensorflow as tf # Only for the tf.data input pipeline
from pathlib import Path
from keras.models import load_model
from keras.utils import plot_model, array_to_img
from keras import Model
from keras.layers import concatenate, Input, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, BatchNormalization, Normalization
from keras.losses import SparseCategoricalCrossentropy
from keras.optimizers import Adam
from keras.callbacks import TerminateOnNaN
from keras.metrics import MeanIoU
from utils.GPU import InitializeGPU, SetMemoryLimit
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback, CreateLearningRateScheduleCallback
"""
data:
19M	CameraMask
507M CameraRGB
"""
class ImageSegmentationUNet():
    """
    U-Net, a type of CNN designed for quick, precise image segmentation, and using it to predict a label for every single pixel in an image - in this case, an image from a self-driving car dataset. 
    This type of image classification is called semantic image segmentation. It's similar to object detection in that both ask the question: "What objects are in this image and where in the image are those objects located?," 
    but where object detection labels objects with bounding boxes that may include pixels that aren't part of the object, semantic image segmentation allows you to predict a precise mask for each object in the image by labeling each pixel in the image with its corresponding class. 
    The word “semantic” here refers to what's being shown, so for example the “Car” class is indicated below by the dark blue mask, and "Person" is indicated with a red mask.

    The "depth" of a U-Net is equal to the number of down-convolutions it uses including the very bottom of the U.
    """
    _path:str = None
    _input_shape = None
    _n_filters: int = None
    _n_classes: int = None
    _buffer_size: int = None
    _batch_size: int = None
    _train_dataset = None
    _val_dataset = None
    _learning_rate: float = None
    _model: Model = None
    _normalization: Normalization = None
    _circuit_breaker = None
    _learning_rate_schedule = None
    def __init__(self, path:str, input_shape, n_filters:int, n_classes: int, buffer_size:int, batch_size:int, learning_rate:float):
        self._path = path
        self._input_shape = input_shape
        self._n_filters = n_filters
        self._n_classes = n_classes
        self._buffer_size = buffer_size
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._normalization = Normalization(axis=-1)
        self._circuit_breaker = CreateCircuitBreakerCallback("val_mean_iou", "max", 10)
        self._PrepareData()
        if self._path and len(self._path) and Path(self._path).exists() and Path(self._path).is_file():
            print(f"Using saved model {self._path}...")
            self._model = load_model(self._path)

    def Encoder(self, inputs=None, n_filters=32, dropout_prob=0, max_pooling=True):
        """
        Convolutional downsampling block
        The encoder is a stack of various Encoders:
        Each Encoder() is composed of 2 Conv2D layers with ReLU activations. We will apply Dropout, and MaxPooling2D to some Encoders, as you will verify in the following sections, specifically to the last two blocks of the downsampling.
        The #filters is specified for each depth and each layer within it as filters(i) = 32 * 2^i. i is the current depth. So for depth 0, filters(0) = 32.
        For layer-1 of depth-0, the #filters is filters(i) = 32 * 2^i * 2. i is the current depth. So for depth 0, layer 1: filters(i) = 32 * 2 = 64. Notice that the '*2' factor only applies to layer-1 but not layer-0.

        The function will return two tensors:

        next_layer: That will go into the next block.
        skip_connection: That will go into the corresponding decoding block.
        Note: If max_pooling=True, the next_layer will be the output of the MaxPooling2D layer, but the skip_connection will be the output of the previously applied layer(Conv2D or Dropout, depending on the case). Else, both results will be identical.
        
        Arguments:
            inputs -- Input tensor
            n_filters -- Number of filters for the convolutional layers
            dropout_prob -- Dropout probability
            max_pooling -- Use MaxPooling2D to reduce the spatial dimensions of the output volume
        Returns: 
            next_layer, skip_connection --  Next layer and skip connection outputs
        """
        conv = Conv2D(n_filters, # Number of filters
                    3,   # Kernel size   
                    activation="relu",
                    padding="same",
                    kernel_initializer='he_normal')(inputs)
        conv = BatchNormalization(axis=-1)(conv)
        conv = Conv2D(n_filters, # Number of filters
                    3,   # Kernel size
                    activation="relu",
                    padding="same",
                    # set 'kernel_initializer' same as above
                    kernel_initializer='he_normal')(conv)
        conv = BatchNormalization(axis=-1)(conv)
        
        # if dropout_prob > 0 add a dropout layer, with the variable dropout_prob as parameter
        if dropout_prob > 0:
            conv = Dropout(dropout_prob)(conv)
            
        # if max_pooling is True add a MaxPooling2D with 2x2 pool_size
        next_layer = MaxPooling2D(2)(conv) if max_pooling else conv
        skip_connection = conv
        return next_layer, skip_connection

    def Decoder(self, expansive_input, contractive_input, n_filters=32):
        """
        Convolutional upsampling block
        
        Arguments:
            expansive_input -- Input tensor from previous layer
            contractive_input -- Input tensor from previous skip layer
            n_filters -- Number of filters for the convolutional layers
        Returns: 
            conv -- Tensor output
        """
        up = Conv2DTranspose(
                    n_filters,    # number of filters
                    3,    # Kernel size
                    strides=(2,2),
                    padding="same")(expansive_input)
        
        # Merge the previous output and the contractive_input
        merge = concatenate([up, contractive_input], axis=-1)
        conv = Conv2D(n_filters,   # Number of filters
                    3,     # Kernel size
                    activation="relu",
                    padding="same",
                    kernel_initializer='he_normal')(merge)
        conv = BatchNormalization(axis=-1)(conv)
        conv = Conv2D(n_filters,  # Number of filters
                    3,   # Kernel size
                    activation="relu",
                    padding="same",
                    # set 'kernel_initializer' same as above
                    kernel_initializer='he_normal')(conv)
        conv = BatchNormalization(axis=-1)(conv)
        return conv

    def BuildTrainModel(self, epochs: int, retrain:bool = False):
        """
        UNet model
        IoU (intersection over union) measures how well a predicted region overlaps the true region of one class, and mean IoU averages that score over all classes.
        for example, in one image the true "car" region covers 100 pixels, and the model predicts "car" for 120 pixels, of which 80 really are car:
                                                        Pixels
        Intersection: predicted car and really car	    80
        Union: predicted car, or really car, or both	100 + 120 − 80 = 140
        IoU for "car"	                                80 / 140 ≈ 0.57

        In terms of pixel counts for one class:

        IoU = TP / (TP + FP + FN)

        TP: pixels correctly predicted as that class
        FP: pixels wrongly predicted as that class
        FN: pixels of that class the model missed

        Here TP is the pixels correctly predicted as that class, FP the pixels wrongly predicted as it, and FN the pixels of that class the model missed. 
        IoU is 1 for a perfect match and 0 for no overlap. It punishes both kinds of error: predicting too much (FP) and too little (FN).
        Mean IoU computes that score for each class, then takes a plain average. Each class counts equally, however many pixels it covers:
        
        mean IoU = (IoU₁ + IoU₂ + … + IoU_C) / C

        That's why it's stricter than pixel accuracy. Road and sky cover most pixels, so getting them right gives about 0.98 accuracy even if a pole or sign is mostly wrong. 
        In mean IoU, that pole has the same weight as the road, so getting it wrong pulls the average down. 
        The model's 0.98 pixel accuracy and 0.785 mean IoU differ for this reason: the small classes are good, but not as good as the large ones.

        How Keras computes it (keras.metrics.MeanIoU):
        1. It counts, for every pixel in every batch of the epoch, which class was true and which was predicted, and accumulates those counts in a 23 × 23 table (a confusion matrix). 
           The table is reset at the start of each epoch.
        2. At the end, it computes each class's IoU from the table. The diagonal is the TP. The rest of a class's row is its FN, and the rest of its column is its FP.
        3. It averages over the classes that appear at all, in the true masks or in the predictions. A class absent from both has no IoU, and is skipped rather than counted as 0 or 1.

        So the score is over all pixels of the epoch, not an average of per-image scores.

        How this model uses it:
        - As a metric, not the loss. The loss is SparseCategoricalCrossentropy. Mean IoU can't be the loss, because it depends on which class has the highest score (argmax), which has no useful gradient. 
          The 3D U-Net's soft Dice loss is a differentiable relative of IoU, which is why it can be used for training.
        - Its settings: MeanIoU(num_classes=23, sparse_y_true=True, sparse_y_pred=False). The true masks hold class IDs, and sparse_y_pred=False tells it to take the highest of the 23 scores as each pixel's predicted class.
          sparse_y_pred=False due to the shape of the model output layer. 
          sparse_y_pred=True is for models whose output is already class IDs, for example one with the argmax built into its last layer. This model isn't one, because the loss needs the raw scores to train.
        - It decides when training stops: early stopping watches val_mean_iou (mode max, patience 25), and keeps the weights of the epoch with the highest value. The cosine learning-rate schedule doesn't use it.        

        Arguments:
            input_shape -- Input shape 
            n_filters -- Number of filters for the convolutional layers
            n_classes -- Number of output classes
        Returns: 
            model -- keras.Model
        """
        print(f"\n=== {self.BuildTrainModel.__name__} ===")
        new_model = not self._model
        if not self._model:
            inputs = Input(self._input_shape)
            normalized = self._normalization(inputs) # Keep inputs as the Input: Model(inputs=...) below must start from it
            # Contracting Path (encoding)
            # Add a Encoder with the inputs of the unet_ model and n_filters
            cblock1 = self.Encoder(normalized, self._n_filters)
            # Chain the first element, [0], of the output of each block to be the input of the next Encoder. 
            # Double the number of filters at each new step
            cblock2 = self.Encoder(cblock1[0], self._n_filters * 2)
            cblock3 = self.Encoder(cblock2[0], self._n_filters * 4)
            cblock4 = self.Encoder(cblock3[0], self._n_filters * 8, dropout_prob=0.3) # Include a dropout_prob of 0.3 for this layer
            # Include a dropout_prob of 0.3 for this layer, and avoid the max_pooling layer
            cblock5 = self.Encoder(cblock4[0], self._n_filters * 16, dropout_prob=0.3, max_pooling=False)
            
            # Expanding Path (decoding)
            # Add the first Decoder.
            # Use the cblock5[0] as expansive_input and cblock4[1] as contractive_input and n_filters * 8
            ublock6 = self.Decoder(cblock5[0], cblock4[1],  self._n_filters * 8)
            # Chain the output of the previous block as expansive_input and the corresponding contractive block output.
            # Note that you must use the second element, [1], of the contractive block i.e before the maxpooling layer. 
            # At each step, use half the number of filters of the previous block 
            ublock7 = self.Decoder(ublock6, cblock3[1],  self._n_filters * 4)
            ublock8 = self.Decoder(ublock7, cblock2[1],  self._n_filters * 2)
            ublock9 = self.Decoder(ublock8, cblock1[1],  self._n_filters)

            conv9 = Conv2D(self._n_filters,
                        3,
                        activation='relu',
                        padding='same',
                        # set 'kernel_initializer' same as above exercises
                        kernel_initializer='he_normal')(ublock9)
            conv9 = BatchNormalization(axis=-1)(conv9)
            # Add a Conv2D layer with n_classes filter, kernel size of 1 and a 'same' padding
            conv10 = Conv2D(self._n_classes, 1, padding="same")(conv9)
            # A standard U-Net ends with the 1 × 1 convolution. It outputs the 23 class scores (logits) directly, and the loss (SparseCategoricalCrossentropy(from_logits=True)) is designed to take exactly those raw scores.
            self._model = Model(inputs=inputs, outputs=conv10)
            # In semantic segmentation, you need as many masks as you have object classes. In the dataset you're using, each pixel in every mask has been assigned a single integer probability that it belongs to a certain class, from 0 to num_classes-1. The correct class is the layer with the higher probability.
            # This is different from categorical crossentropy, where the labels should be one-hot encoded (just 0s and 1s). Here, you'll use sparse categorical crossentropy as your loss function, to perform pixel-wise multiclass prediction. Sparse categorical crossentropy is more efficient than other loss functions when you're dealing with lots of classes.
            self._model.compile(optimizer=Adam(self._learning_rate, clipnorm=1.0),
                        loss=SparseCategoricalCrossentropy(from_logits=True),
                        # accuracy: share of pixels classified correctly, dominated by large classes such as road and sky.
                        # mean_iou: overlap of predicted and true pixels (intersection over union), computed per class and averaged, so small classes count as much as large ones.
                        # sparse_y_true: the masks hold class ids. sparse_y_pred=False: the model outputs 23 scores per pixel, and MeanIoU takes the highest-scoring class.
                        metrics=['accuracy', MeanIoU(num_classes=self._n_classes, sparse_y_true=True, sparse_y_pred=False, name="mean_iou")])
        self._model.summary()
        plot_model(
            self._model,
            dpi=1000,
            to_file="output/ImageSegmentationUNetModel.png",
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="LR", # rankdir argument passed to PyDot, a string specifying the format of the plot: "TB" creates a vertical plot; "LR" creates a horizontal plot.
            expand_nested=True,
            show_layer_activations=True)
        if new_model or retrain:
            tensorboard = CreateTensorBoardCallback("ImageSegmentationUNet") # Create a new folder with current timestamp
            # A fixed cosine decay from the starting learning rate down to 1e-5 over epochs. "plateau" on val_loss cut the learning rate to its minimum
            # around epoch 45 while mean IoU could still improve, and on val_mean_iou it kept the rate high until training collapsed (epoch 79).
            # Created here, not in __init__, because it needs the number of epochs.
            self._learning_rate_schedule = CreateLearningRateScheduleCallback(min_lr=1e-5, strategy="cosine", initial_lr=self._learning_rate, epochs=epochs)
            # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
            history = self._model.fit(self._train_dataset, epochs=epochs, shuffle=False, validation_data = self._val_dataset, validation_freq=1, callbacks=[tensorboard, self._circuit_breaker, self._learning_rate_schedule, TerminateOnNaN()]) # Use kwargs. Otherwise, the epochs will be treated as the labels and will hit error since this is using tf.data.Dataset which includes BOTH X and Y.
            PlotModelHistory("ImageSegmentation UNet", history)
            if self._path:
                self._model.save(self._path)
                print(f"Model saved to {self._path}.")

    def _display(self, images):
        titles = ['Input Image', 'True Mask', 'Predicted Mask']
        fig, axes = plt.subplots(len(images), len(titles), constrained_layout=True, figsize=(15, 20)) # figsize = (width, height). constrained_layout arranges the subplots, so no tight_layout() call: the two conflict
        for i in range(len(images)):
            for j in range(len(titles)):
                axes[i][j].title.set_text(titles[j])
                if j == 0:
                    axes[i][j].imshow(array_to_img(images[i][j]))
                else:
                    # Masks: a fixed colour scale over all class ids, so each class has the same colour in every row and in both masks.
                    # array_to_img would stretch each mask to its own range, so colours could differ between rows.
                    #
                    # 1. images[i][j] is one mask: the true mask (j == 1) or the predicted mask (j == 2) for row i. Its shape is (96, 128, 1), height × width × one channel holding the class ID.
                    # 2. numpy.asarray(...) turns it into a NumPy array. The true mask comes from the tf.data pipeline as a TensorFlow tensor; the predicted mask from _create_mask() is already a NumPy array. asarray handles both, and doesn't copy data that's already NumPy.
                    # 3. numpy.squeeze(..., axis=-1) removes the last axis, which has size 1: (96, 128, 1) → (96, 128).
                    # The last step(3) is needed for the colour scale. imshow treats a 2D array (height, width) as one value per pixel and maps it through cmap, vmin and vmax. 
                    # A 3D array is read as an image with colour channels, and Matplotlib won't apply a colour map to it. axis=-1 makes it remove only that one axis. It would raise an error instead of silently squeezing something else if the shape were unexpected.
                    axes[i][j].imshow(numpy.squeeze(numpy.asarray(images[i][j]), axis=-1), cmap="viridis", vmin=0, vmax=self._n_classes - 1, interpolation="nearest")
                axes[i][j].axis('off')
        plt.savefig(f"output/ImageSegmentationUNet.png")
        #plt.show()
        plt.close()

    def _create_mask(self, pred_mask):
        pred_mask = numpy.argmax(pred_mask, axis=-1)
        pred_mask = pred_mask[..., numpy.newaxis]
        return pred_mask[0]            

    def show_predictions(self, image, mask, num=1):
        """
        Displays the first image of each of the num batches of the validation set: images the model didn't train on.
        """
        print(f"\n=== {self.show_predictions.__name__} ===")
        images = []
        if image is not None and mask is not None:
            images.append([image, mask, self._create_mask(self._model.predict(numpy.expand_dims(image, axis=0)))])
        else:
            for image, mask in self._val_dataset.take(num):
                pred_mask = self._model.predict(image)
                # pred_mask holds 23 logits per pixel. The predicted class is the highest-scoring one, so compare that with the true class in mask
                pixel_accuracy = numpy.mean(numpy.argmax(pred_mask, axis=-1) == numpy.squeeze(numpy.asarray(mask), axis=-1))
                print(f"{image.shape[0]} images of {image.shape[1]}x{image.shape[2]} pixels: pixel accuracy {pixel_accuracy:.3f} (share of pixels whose predicted class matches the true mask)")
                images.append([image[0], mask[0], self._create_mask(pred_mask)])
        self._display(images)

    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        image_path = './data/CameraRGB/'
        mask_path = './data/CameraMask/'
        image_list_orig = os.listdir(image_path)
        image_list = [image_path+i for i in image_list_orig]
        mask_list = [mask_path+i for i in image_list_orig]
        print(f"image_list: {len(image_list)}, maks_list: {len(mask_list)}") # 1060
        image_filenames = tf.constant(image_list)
        masks_filenames = tf.constant(mask_list)
        training_dataset = tf.data.Dataset.from_tensor_slices((image_filenames[:-100], masks_filenames[:-100]))
        validation_dataset = tf.data.Dataset.from_tensor_slices((image_filenames[-100:], masks_filenames[-100:]))

        training_image_ds = training_dataset.map(self._process_path)
        processed_training_image_ds = training_image_ds.map(self._preprocess)

        validation_image_ds = validation_dataset.map(self._process_path)
        processed_validation_image_ds = validation_image_ds.map(self._preprocess)
        
        print(f"processed_training_image_ds: {processed_training_image_ds.element_spec}, processed_validation_image_ds: {processed_validation_image_ds.element_spec}")
        cached_training_ds = processed_training_image_ds.cache()
        # Adapt on the training images without augmentation: the normalisation should describe the real images, not the random variations of them.
        # Reading all of cached_training_ds here also fills the cache. Otherwise fit() is the first to read it, and it reads only one batch first
        # to check the shapes: TensorFlow then discards the partial cache and warns "The calling iterator did not fully read the dataset being cached".
        self._normalization.adapt(cached_training_ds.batch(self._batch_size).map(lambda x, y: x)) # https://sebastianraschka.com/faq/docs/scale-training-test.html
        # Augment after cache(): each epoch draws new random flips and zooms from the cached images. Training data only: validation measures the model on the images as they are.
        #self._train_dataset = cached_training_ds.shuffle(self._buffer_size, reshuffle_each_iteration=True).map(self._augment, num_parallel_calls=tf.data.AUTOTUNE).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._train_dataset = cached_training_ds.shuffle(self._buffer_size, reshuffle_each_iteration=True).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._val_dataset = processed_validation_image_ds.cache().batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE) # No shuffle: the loss and accuracy are per pixel, so the order doesn't affect them

        print(f"Training dataset: {self._train_dataset.element_spec}, validation dataset: {self._val_dataset.element_spec}")
        #mask = np.array([max(mask[i, j]) for i in range(mask.shape[0]) for j in range(mask.shape[1])]).reshape(img.shape[0], img.shape[1])
        """
        N = 2
        img = iio.imread(image_list[N])
        mask = iio.imread(mask_list[N])
        fig, axes = plt.subplots(1, 2, constrained_layout=True, figsize=(14, 10)) # figsize = (width, height)
        fig.tight_layout(pad=0.1,rect=[0, 0, 1, 0.98]) #[left, bottom, right, top]
        axes[0].imshow(img)
        axes[0].set_title('Image')
        axes[1].imshow(mask[:, :, 0])
        axes[1].set_title('Segmentation')
        axes[0].grid(False)
        axes[1].grid(False)
        axes[0].set_axis_off()
        axes[1].set_axis_off()
        plt.show()
        """

    def _process_path(self, image_path, mask_path):
        img = tf.io.read_file(image_path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)

        mask = tf.io.read_file(mask_path)
        mask = tf.image.decode_png(mask, channels=3)
        mask = tf.math.reduce_max(mask, axis=-1, keepdims=True)
        return img, mask

    def _augment(self, image, mask):
        """
        Random variations of a training image, applied to the image and its mask together so that every pixel keeps its label:
        - a horizontal flip, half the time: street scenes look as natural mirrored
        - a zoom of up to 15%: enlarge, then cut a random 96 x 128 window out of the result, which also shifts the scene a little
        The image and mask are stacked into one tensor first, so that both get exactly the same flip and crop.
        Nearest-neighbour resizing keeps the mask's class ids exact (no blending of two ids into a third), as in _preprocess().
        """
        height, width = self._input_shape[0], self._input_shape[1]
        combined = tf.concat([image, tf.cast(mask, image.dtype)], axis=-1) # (height, width, 3 colour channels + 1 class id)
        combined = tf.image.random_flip_left_right(combined)
        scale = tf.random.uniform([], 1.0, 1.15)
        zoomed_size = (tf.cast(tf.round(height * scale), tf.int32), tf.cast(tf.round(width * scale), tf.int32))
        combined = tf.image.resize(combined, zoomed_size, method="nearest")
        combined = tf.image.random_crop(combined, (height, width, combined.shape[-1]))
        return combined[..., :-1], tf.cast(combined[..., -1:], mask.dtype)

    def _preprocess(self, image, mask):
        input_image = tf.image.resize(image, (96, 128), method='nearest')
        input_mask = tf.image.resize(mask, (96, 128), method='nearest')
        return input_image, input_mask

if __name__ == "__main__":
    img_height = 96
    img_width = 128
    num_channels = 3
    # Set EPOCHS to the length you want the decay to take, not a generous upper limit. The schedule stretches its decay over all of EPOCHS. 
    # With your current 300, the rate is still about 0.00075 at epoch 100. That's where early stopping will probably end the run, while the rate is still high enough for collapses. 
    # With EPOCHS = 150, it's already down to about 0.0005 by epoch 75 and reaches 0.00001 by the end. I'd try 150.
    # Raised to 300 for augmented data as the model takes longer to learn.
    # Comparing the two good setups:
    #	                            No augmentation, 	                    Augmentation, 
    #                               rate 0.001, 150 epochs, patience=10     rate 0.0005, 300 epochs, patience=25
    # Best validation Mean IoU	    about 0.79	                            about 0.785
    # Gap (training − validation)	about +0.10	                            about 0
    # Epochs until done	            about 85	                            300
    # Collapses	                    none in that run	                    1 (epoch 34), recovered    
    EPOCHS = 150
    BUFFER_SIZE = 500
    BATCH_SIZE = 32
    CLASSES = 23
    FILTERS = 32
    InitializeGPU()
    # Fixed seed: the same starting weights, data shuffling and dropout in every run, so that runs differ only by the settings you change.
    # Without it, two runs with the same settings ended at 0.77 and 0.685 validation mean IoU. Must run before the data pipeline and the model are created.
    keras.utils.set_random_seed(1)
    # https://docs.python.org/3/library/argparse.html
    # 'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    parser = argparse.ArgumentParser(description='ImageSegmentation UNet')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    unet = ImageSegmentationUNet("models/ImageSegmentationUNet.keras", (img_height, img_width, num_channels), FILTERS, CLASSES, BUFFER_SIZE, BATCH_SIZE, 0.001) # This is the default learning_rate value. The model accuracy drops drastically when I used 0.01
    unet.BuildTrainModel(EPOCHS, args.retrain)
    unet. show_predictions(None, None, 10)