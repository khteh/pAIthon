import argparse,cv2, os, sys, numpy as np, tensorflow as tf
from pathlib import Path
from utils.GPU import InitializeGPU
from tensorflow.keras import regularizers, models
from tensorflow.keras.models import load_model
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, Input, BatchNormalization, Rescaling
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
from utils.DataAugmentation import AugmentData
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback
from utils.TrainingMetricsPlot import PlotModelHistory
from numpy.random import Generator, PCG64DXSM
# https://cs50.harvard.edu/ai/projects/5/traffic/
# https://www.tensorflow.org/install/pip
# $ uv run python -m CS50.traffic.traffic data/gtsrb/
# $ uv run python -m CS50.traffic.traffic data/gtsrb/ -r   # retrain even if a saved model exists
# $ uv run check50 --local ai50/projects/2024/x/traffic
EPOCHS = 100
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
VALIDATION_SIZE = 0.15 # Fraction of each class's tracks used for validation
TEST_SIZE = 0.15 # Fraction of each class's tracks used for testing. The rest (70%) is for training.
SPLIT_SEED = 1 # Makes the split reproducible
BATCH_SIZE = 32

def main(data_dir, model_path, retrain:bool = False):
    print(f"TF v{tf.version.VERSION}")
    # Get image arrays and labels for all image files
    X_train, Y_train, X_test, Y_test, train_dataset, validation_dataset, test_dataset = prepare_data(data_dir)

    new_model: bool = True
    if model_path and len(model_path) and Path(model_path).exists() and Path(model_path).is_file():
        print(f"Using saved model {model_path}...")
        model = load_model(model_path)
        new_model = False
    else:
        # Get a compiled neural network
        model = build_model()
        # Fit model on training data

    # Display the model's architecture
    print("Model Summary:")
    model.summary()
    plot_model(
        model,
        to_file="output/TrafficLightsClassification.png",
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        rankdir="TB", # rankdir argument passed to PyDot, a string specifying the format of the plot: "TB" creates a vertical plot; "LR" creates a horizontal plot.
        expand_nested=True,
        show_layer_activations=True)

    # Epochs and batches
    # In the fit statement above, the number of epochs was set to 10. This specifies that the entire data set should be applied during training 10 times. During training, you see output describing the progress of training that looks like this:
    # Epoch 1/10
    # 6250/6250 [==============================] - 6s 910us/step - loss: 0.1782
    # The first line, Epoch 1/10, describes which epoch the model is currently running. For efficiency, the training data set is broken into 'batches'. The default size of a batch in Tensorflow is 32. 
    # So, for example, if there are 200000 examples in our data set, there will be 6250 batches. The notation on the 2nd line 6250/6250 [==== is describing which batch has been executed.
    # Or, epochs = how many steps of a learning algorithm like gradient descent to run
    if new_model or retrain:
        circuit_breaker = CreateCircuitBreakerCallback("val_accuracy", "max", 10) # If 10 doesn't make sense, don't use it.
        tensorboard = CreateTensorBoardCallback("TrafficLightClassification") # Create a new folder with current timestamp
        history = model.fit(train_dataset, epochs=EPOCHS, shuffle=True, validation_data=validation_dataset, validation_freq=1, callbacks=[tensorboard, circuit_breaker]) # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
        PlotModelHistory("Traffic Lights Classification", history)
        # Save model to file
        #filename = sys.argv[2]
        model.save(model_path)
        print(f"Model saved to {model_path}.")

    # Evaluate neural network performance
    train_loss, train_accuracy = model.evaluate(X_train,  Y_train, verbose=2)
    test_loss, test_accuracy = model.evaluate(X_test,  Y_test, verbose=2)
    print(f'Training accuracy: {train_accuracy:.4f}, loss: {train_loss:.4f}')
    print(f'Testing accuracy: {test_accuracy:.4f}, loss: {test_loss:.4f}')

    # Predict using linear activation with from_logits=True
    # This produces linear regression output (z). NOT g(z).
    #logits = model.predict(x_test)
    #f_x = tf.nn.softmax(logits) # g(z)

def prepare_data(data_dir):
    """
    Load image data from directory `data_dir`.
    Records each image's track, the physical sign it shows, taken from the filename: 00012_00029.ppm is frame 29 of track 12 in that class's folder.

    Assume `data_dir` has one directory named after each category, numbered 0 through NUM_CATEGORIES - 1. Inside each category directory will be some number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """
    print(f"\n=== {prepare_data.__name__} ===")
    images = []
    labels = []
    tracks = [] # The physical sign each image shows. See split_by_track()
    if os.path.isdir(os.fsdecode(data_dir)):
        for p in os.listdir(data_dir):
            dir = os.path.join(data_dir, os.fsdecode(p))
            #print(f"Processing {dir}...")
            if os.path.isdir(dir):
                category = os.fsdecode(p)
                #print(f"category: {category}")
                for f in os.listdir(dir):
                    if f.endswith(".ppm"):
                        file = os.path.join(dir, f)
                        #print(f"file: {file}")
                        img = cv2.imread(file)   # reads an image in the BGR format
                        img = cv2.resize(img, dsize=(IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_CUBIC)
                        #img = cv2.resize(img, dsize=(IMG_WIDTH, IMG_HEIGHT))
                        assert img.shape == (IMG_WIDTH, IMG_HEIGHT, 3)
                        assert img.ndim == 3
                        labels.append(category)
                        images.append(img)
                        tracks.append(f"{category}/{f.split('_')[0]}") # 00012_00029.ppm -> track 00012 of this category
            else:
                raise Exception(f"data_dir {p} not a valid directory!")
    else:
        raise Exception(f"data_dir {data_dir} not a valid directory!")
    print(f"{len(images)} images; {len(labels)} labels") # 26640 images; 26640 labels
    # Split into training (70%), validation (15%) and test (15%) sets by track, so that frames of the same physical sign never appear in more than one set
    labels = np.array(labels, dtype=int)
    images = np.array(images)
    train_idx, cv_idx, test_idx = split_by_track(labels, np.array(tracks), VALIDATION_SIZE, TEST_SIZE, SPLIT_SEED)
    Y = tf.keras.utils.to_categorical(labels, NUM_CATEGORIES)
    X_train, Y_train = images[train_idx], Y[train_idx]
    X_cv, Y_cv = images[cv_idx], Y[cv_idx]
    X_test, Y_test = images[test_idx], Y[test_idx]
    print(f"X_train: {X_train.shape}, Y_train: {Y_train.shape}, X_cv: {X_cv.shape}, Y_cv: {Y_cv.shape}, X_test: {X_test.shape}, Y_test: {Y_test.shape}")
    for name, idx in (("train", train_idx), ("validation", cv_idx), ("test", test_idx)):
        print(f"{name}: {len(set(np.array(tracks)[idx]))} tracks, {len(np.unique(labels[idx]))}/{NUM_CATEGORIES} classes")
    # Note: Using ResizeRescale results in high variance and low accuracy on test dataset. Do NOT use it in this usecase!
    # cache → shuffle → batch → augment → prefetch.
    # Each training batch is randomly rotated by up to ±18°, shifted by up to 20% and zoomed by up to 20%, with no mirroring.
    # Validation and test images are never augmented, so they're scored on unchanged images.
    train_dataset = AugmentData(tf.data.Dataset.from_tensor_slices((X_train, Y_train)).cache().shuffle(Y_train.shape[0], reshuffle_each_iteration=True).batch(BATCH_SIZE), augment=True, flip=False, rotation=0.05) # AugmentData adds the prefetch after augmenting. No flips: a mirrored "turn left" sign is a "turn right" sign. Rotation up to ±18 degrees.
    validation_dataset = tf.data.Dataset.from_tensor_slices((X_cv, Y_cv)).cache().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE) # No shuffle: the order doesn't affect validation loss or accuracy
    test_dataset = tf.data.Dataset.from_tensor_slices((X_test, Y_test)).cache().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)
    print (f"number of training examples = {X_train.shape[0]}")
    print (f"number of test examples = {X_test.shape[0]}")
    print (f"X_train shape: {X_train.shape}")
    print (f"Y_train shape: {Y_train.shape}")
    print (f"X_cv shape: {X_cv.shape}")
    print (f"Y_cv shape: {Y_cv.shape}")
    print (f"X_test shape: {X_test.shape}")
    print (f"Y_test shape: {Y_test.shape}")
    return X_train, Y_train, X_test, Y_test, train_dataset, validation_dataset, test_dataset

def split_by_track(labels, tracks, validation_size: float, test_size: float, seed: int):
    """
    Splits the image indices into training, validation and test sets by track, separately for each class.

    They nest inside each other, from biggest to smallest:

    Class → track → frame

    Term	What it is	                                                                                                                                                            In your folders
    Class	A type of sign, like "speed limit 30" or "stop". There are 43 classes. This is what the model predicts.	                                                                A folder: data/gtsrb/0/, data/gtsrb/1/, … data/gtsrb/42/
    Track	One physical sign by the road, filmed as the car drove towards it. A class has many tracks: different "speed limit 30" signs in different places, lighting and weather.	The first part of the filename: 00000_…, 00001_…, 00002_…
    Frame	One photo from that drive-by. Each track has 30 frames, taken as the sign got closer, so they're almost identical.	                                                    The second part of the filename: …_00000.ppm to …_00029.ppm

    So data/gtsrb/1/00007_00012.ppm means: class 1 (speed limit 30), the 8th physical sign filmed (track 7), photo number 13 of that sign (frame 12).

    Why tracks matter for the split:

    Frames are the individual images the model trains on. But frames from the same track are near copies of each other.
    Split (by track): each track goes into one set, whole. All 30 frames of track 7 go into training, or all into validation, or all into test. The test set then contains only signs the model has never seen, which is what will happen on a real road.

    GTSRB images come in tracks: 30 consecutive frames of the same physical sign, filmed as the car approached it (files 00000_00000.ppm to 00000_00029.ppm are one track).
    Frames in a track are nearly identical. Splitting individual images at random puts frames of the same sign in both the training and test sets,
    so the model is tested on signs it has effectively already seen and the test accuracy is too optimistic.
    Keeping every track whole within one set means validation and test accuracy measure performance on signs the model has never seen.

    shuffles each class's tracks and puts whole tracks into training (70%), validation (15%) or test (15%). Frames of the same sign never end up in two sets.
    It splits within each class, so every class appears in every set. A class with 3 or more tracks always gets at least one track in validation and one in test.
    The split is reproducible: SPLIT_SEED = 1 gives the same split on every run.
    The fractions are now constants at the top of the file: VALIDATION_SIZE = 0.15 and TEST_SIZE = 0.15. The old TEST_SIZE = 0.4 was never used, and I removed it.
    It prints how many tracks and classes ended up in each set, so you can check the split on your real data.

    The split is done per class (stratified) so that every class has tracks in every set. Rare classes have only a handful of tracks,
    so each set gets at least one track of a class whenever the class has 3 or more tracks.

    How the 70/15/15 is done
    The split happens separately for each class. For example, if class 1 has 20 tracks:
    class 1 folder: 20 tracks × 30 frames = 600 images
    shuffle the 20 tracks, then deal them out:
        3 tracks (15%)  →  test        →  90 images
        3 tracks (15%)  →  validation  →  90 images
    14 tracks (70%)  →  training    → 420 images

    Returns (train_indices, validation_indices, test_indices).
    """
    rng = Generator(PCG64DXSM(seed))
    train_idx, cv_idx, test_idx = [], [], []
    for c in np.unique(labels):
        class_idx = np.where(labels == c)[0]
        class_tracks = np.unique(tracks[class_idx])
        rng.shuffle(class_tracks)
        n = len(class_tracks)
        n_test = max(1, round(n * test_size)) if n >= 3 else 0
        n_cv = max(1, round(n * validation_size)) if n >= 3 else 0
        test_tracks = set(class_tracks[:n_test])
        cv_tracks = set(class_tracks[n_test:n_test + n_cv])
        for i in class_idx:
            if tracks[i] in test_tracks:
                test_idx.append(i)
            elif tracks[i] in cv_tracks:
                cv_idx.append(i)
            else:
                train_idx.append(i)
    return np.array(train_idx), np.array(cv_idx), np.array(test_idx)

def build_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.

    In TensorFlow Keras, the from_logits argument in cross-entropy loss functions determines how the input predictions are interpreted. When from_logits=True, the loss function expects raw, unscaled output values (logits) from the model's last layer. 
    These logits are then internally converted into probabilities using the sigmoid or softmax function before calculating the cross-entropy loss. Conversely, when from_logits=False, the loss function assumes that the input predictions are already probabilities, typically obtained by applying a sigmoid or softmax activation function in the model's output layer.
    Using from_logits=True can offer numerical stability and potentially improve training, as it avoids the repeated application of the sigmoid or softmax function, which can lead to precision errors. 
    It is crucial to match the from_logits setting with the model's output activation to ensure correct loss calculation and effective training.
    More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
    In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
    logit = z. from_logits=True gives Tensorflow more flexibility in terms of how to compute this and whether or not it wants to compute g(z) explicitly. TensorFlow will compute z as an intermediate value, but it can rearrange terms to make this become computed more accurately with a little but less numerical roundoff error.
    L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
    L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
                              Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
                              Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
    L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
                              Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
                              Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
    """
    model = models.Sequential([
                # Shapes below exclude the batch dimension. Params = number of learned weights.
                # Conv2D output size: N = floor((N_in + 2p - f) / s) + 1. padding="same" with stride s = 1 uses p = (f - 1) / 2 = 1 for f = 3, so N = N_in.
                # MaxPooling2D 2x2 (stride 2, padding "valid"): N = floor((N_in - 2) / 2) + 1 = floor(N_in / 2).
                # Conv2D params: (f * f * Nc_in + 1 bias) * filters. BatchNormalization params: 4 per channel (gamma, beta, moving mean, moving variance); half are trainable.
                Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3)),  # Output: 30x30x3
                Rescaling(1./255),                        # Input: 30x30x3, pixels in [0, 255] -> Output: 30x30x3, pixels in [0, 1]. Params: 0

                # Block 1: learns low-level features such as edges and colour blobs
                # Conv2D: 32 filters, each 3x3x3, s = 1, p = 1. Input: 30x30x3
                # N = floor((30 + 2 - 3) / 1) + 1 = 30; Nc = 32 filters. Output: 30x30x32
                # Params: (3 * 3 * 3 + 1) * 32 = 896
                Conv2D(32, (3, 3), activation="relu", padding="same"),
                BatchNormalization(axis=-1),              # Input: 30x30x32 -> Output: 30x30x32. Params: 4 * 32 = 128 (64 trainable). Stabilizes and speeds up training.
                MaxPooling2D((2, 2)),                     # Input: 30x30x32 -> Output: floor(30 / 2) = 15 -> 15x15x32. Params: 0

                # Block 2: combines edges into shapes such as sign outlines
                # Conv2D: 64 filters, each 3x3x32, s = 1, p = 1. Input: 15x15x32
                # N = floor((15 + 2 - 3) / 1) + 1 = 15; Nc = 64 filters. Output: 15x15x64
                # Params: (3 * 3 * 32 + 1) * 64 = 18,496
                Conv2D(64, (3, 3), activation="relu", padding="same"),
                BatchNormalization(axis=-1),              # Input: 15x15x64 -> Output: 15x15x64. Params: 4 * 64 = 256 (128 trainable)
                MaxPooling2D((2, 2)),                     # Input: 15x15x64 -> Output: floor(15 / 2) = 7 -> 7x7x64. Params: 0

                # Block 3: combines shapes into sign-specific patterns such as digits, arrows and symbols
                # Conv2D: 128 filters, each 3x3x64, s = 1, p = 1. Input: 7x7x64
                # N = floor((7 + 2 - 3) / 1) + 1 = 7; Nc = 128 filters. Output: 7x7x128
                # Params: (3 * 3 * 64 + 1) * 128 = 73,856
                Conv2D(128, (3, 3), activation="relu", padding="same"),
                BatchNormalization(axis=-1),              # Input: 7x7x128 -> Output: 7x7x128. Params: 4 * 128 = 512 (256 trainable)
                MaxPooling2D((2, 2)),                     # Input: 7x7x128 -> Output: floor(7 / 2) = 3 -> 3x3x128. Params: 0

                # Classifier
                Flatten(),                                # Input: 3x3x128 -> Output: 3 * 3 * 128 = 1,152. Params: 0
                Dense(128, activation="relu", name="L1", kernel_regularizer=l2(0.001)), # Input: 1,152 -> Output: 128. Params: 1,152 * 128 + 128 = 147,584. Decrease the L2 factor to fix high bias; increase it to fix high variance.
                Dropout(0.5),                             # Input: 128 -> Output: 128. Randomly zeroes 50% of the units during training only. Params: 0
                Dense(NUM_CATEGORIES, activation="softmax", name="L2") # Input: 128 -> Output: 43 (NUM_CATEGORIES) class probabilities. Params: 128 * 43 + 43 = 5,547
                # Total params: 247,275 (246,827 trainable)
            ])
    """
    SparseCategorialCrossentropy or CategoricalCrossEntropy
    Tensorflow has two potential formats for target values and the selection of the loss defines which is expected.

    SparseCategorialCrossentropy: expects the target to be an integer corresponding to the index. For example, if there are 10 potential target values, y would be between 0 and 9.
    CategoricalCrossEntropy: Expects the target value of an example to be one-hot encoded where the value at the target index is 1 while the other N-1 entries are zero. An example with 10 potential target values, where the target is 2 would be [0,0,1,0,0,0,0,0,0,0].    
    """
    model.compile(optimizer=Adam(0.001), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
                loss=CategoricalCrossentropy(from_logits=False),  # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to softmax activation which is typically used for multiclass classification. CategoricalCrossEntropy is used here as the labels are provided as integers representing each class.
                metrics=['accuracy'])
    return model
"""
Only executes when this file is run as a script
Does NOT execute when this file is imported as a module
__name__ stores the name of a module when it is loaded. It is set to either the string of "__main__" if it's in the top-level or the module's name if it is being imported.
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Traffic sign classification')
    parser.add_argument('data_dir', help='Directory with one sub-directory of images per category, e.g. data/gtsrb/')
    parser.add_argument('model', nargs='?', default="models/traffic_lights.keras", help='Path to load the trained model from and save it to (default: %(default)s)')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model even if a saved model exists')
    args = parser.parse_args()
    InitializeGPU()
    main(args.data_dir, args.model, args.retrain)
