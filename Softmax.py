import os
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
import numpy, keras
from keras.models import Sequential
from keras.layers import Dense
from sklearn.datasets import make_blobs
from keras.regularizers import l2
from keras.losses import SparseCategoricalCrossentropy
from keras.optimizers import Adam
from keras.utils import plot_model
from Activations import softmax
from utils.TrainingMetricsPlot import PlotModelHistory
"""
L(y^, y) = -sum(yi * log(y^i)) for all #classes.
This reduces to L(y^, y) = -yi * log(y^i) for the specific class labelled as true in the traiing dataset.
So, y^i output from Softmax activation has to be big to make L small.
J(W,b) = sum(L(y^, y)) / m

SparseCategorialCrossentropy or CategoricalCrossEntropy
Keras has two potential formats for target values and the selection of the loss defines which is expected.

SparseCategorialCrossentropy: expects the target/label to be an integer corresponding to the index. For example, if there are 10 potential target values, y would be between 0 and 9.
CategoricalCrossEntropy: Expects the target/label value of an example to be one-hot encoded where the value at the target index is 1 while the other N-1 entries are zero. An example with 10 potential target values, where the target is 2 would be [0,0,1,0,0,0,0,0,0,0].    
"""
def PrepareData():
    # make  dataset for example
    coordinates = [[-5, 2], [-2, -2], [1, 2], [5, -2]]
    X_train, y_train = make_blobs(n_samples=2000, centers=coordinates, cluster_std=1.0,random_state=30)
    # show classes in data set
    print(f"unique classes {numpy.unique(y_train)}")
    # show how classes are represented
    print(f"class representation {y_train[:10]}")
    # show shapes of our dataset
    print(f"shape of X_train: {X_train.shape}, shape of y_train: {y_train.shape}")    
    return X_train, y_train

def NNSoftmax(X_train, y_train):
    """
    L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
    L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
                              Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
                              Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
    L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
                              Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
                              Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
    """
    print(f"\n=== {NNSoftmax.__name__} ===")
    model = Sequential(
        [
            Dense(25, activation = 'relu', kernel_regularizer=l2(0.01)), # Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
            Dense(15, activation = 'relu', kernel_regularizer=l2(0.01)),
            Dense(4, activation = 'softmax')   # The softmax turns the 4 outputs into probabilities, as SparseCategoricalCrossentropy() (from_logits=False) expects
        ],
        name="NNSoftmax"
    )
    model.compile(
        # from_logits=False: the outputs must already be probabilities
        loss=SparseCategoricalCrossentropy(), # Cross-entropy loss: -log(f(X)[y]), the log of the probability given to the true class y. Keras clips the probabilities to [1e-7, 1 - 1e-7] before the log
        optimizer=Adam(0.001), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
    )
    history = model.fit(
        X_train, y_train,
        epochs=10
    )
    _plot(model, history, "Softmax in the output layer")
    # Because the softmax is integrated into the output layer, the output is a vector of probabilities.
    p_nonpreferred = model.predict(X_train)
    print(f"two example output vectors:\n {p_nonpreferred[:2]}")
    print("largest value", numpy.max(p_nonpreferred), "smallest value", numpy.min(p_nonpreferred))
    # To select the most likely category, the softmax is not required. One can find the index of the largest output using np.argmax().
    for i in range(5):
        print( f"{p_nonpreferred[i]}, category: {numpy.argmax(p_nonpreferred[i])}")

def NNStableSoftmax(X_train, y_train):
    """
    More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
    In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
    L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
    L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
                              Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
                              Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
    L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
                              Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
                              Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
    """
    print(f"\n=== {NNStableSoftmax.__name__} ===")
    preferred_model = Sequential(
        [ 
            Dense(25, activation = 'relu', kernel_regularizer=l2(0.01)), # Decrease to fix high bias; Increase to fix high variance.
            Dense(15, activation = 'relu', kernel_regularizer=l2(0.01)),
            Dense(4, activation = 'linear') # Linear activation ("pass-through") if not specified
        ],
        name="NNStableSoftmax"
    )
    preferred_model.compile(
        # from_logits=True: the outputs are raw scores.
        loss=SparseCategoricalCrossentropy(from_logits=True),  # Cross-entropy loss: -log(softmax(z)[y]), computed from the logits z with log_softmax, without forming the probabilities first
        optimizer=Adam(0.001), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
    )
    history = preferred_model.fit(
        X_train,y_train,
        epochs=10
    )
    _plot(preferred_model, history, "Softmax in the loss (logits)")
    # Notice that in this model, the outputs are not probabilities, but can range from large negative numbers to large positive numbers. The output must be sent through a softmax when performing a prediction that expects a probability. 
    p_preferred = preferred_model.predict(X_train)
    print(f"two example output vectors:\n {p_preferred[:2]}")
    print("largest value", numpy.max(p_preferred), "smallest value", numpy.min(p_preferred))
    
    # The output predictions are NOT probabilities! If probabilities are the desired output, the output should be processed by a softmax.
    sm_preferred = keras.ops.convert_to_numpy(keras.ops.softmax(p_preferred))
    print(f"two example output vectors:\n {sm_preferred[:2]}")
    print("largest value", numpy.max(sm_preferred), "smallest value", numpy.min(sm_preferred))
    # To select the most likely category, the softmax is not required. One can find the index of the largest output using np.argmax().
    for i in range(5):
        print( f"{p_preferred[i]}, category: {numpy.argmax(p_preferred[i])}")

def _plot(model, history, title: str):
    """The model diagram and the training history, in output/Softmax_<model name>.png and output/Softmax_<model name>_history.png"""
    os.makedirs("output", exist_ok=True) # plot_model() doesn't create the folder
    plot_model(
        model,
        to_file=f"output/Softmax_{model.name}.png",
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        rankdir="TB",
        show_layer_activations=True)
    PlotModelHistory(title, history, f"output/Softmax_{model.name}_history.png")

def SoftmaxTests():
    v = numpy.array([333, 444, 555, 666, 777, 888, 999]).astype('float64')
    print(f"\n")
    print(f"softmax(v): {softmax(v)}")
    print(f"softmax(v - max(v)): {softmax(v - numpy.max(v))}")
    # Activations.softmax() subtracts max(v) itself, to avoid overflow in exp(), so both calls compute exactly the same thing
    assert (softmax(v) == softmax(v - numpy.max(v))).all()

if __name__ == "__main__":
    X_train, y_train = PrepareData()
    NNSoftmax(X_train, y_train)
    NNStableSoftmax(X_train, y_train)
    SoftmaxTests()