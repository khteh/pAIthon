"""
Candidate models for ModelEvaluationSelection. Each candidate is one model together with its own preprocessing, behind the same interface:
    name:       shown in the results table
    fit(X, y):  fit the preprocessing and the model, on the training set
    predict(X): predictions for X: target values for regression, probabilities of class 1 for binary classification
X and y are the unscaled data. The preprocessing is fitted in fit() only, so the CV and test sets are always transformed with what was learned
from the training set.

The Keras backend is set by the entry script, before this module is imported.
"""
import keras
from keras import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.regularizers import l2
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

class PolynomialRegression():
    """
    Linear regression on polynomial features of degree `degree`: x, x^2, ..., x^degree for one input feature.
    The features are z-scored before the regression. In exact arithmetic the predictions would be the same without it, but at higher degrees the
    features differ by many orders of magnitude (x up to about 3,650 gives x^10 near 10^35), and the least-squares solver loses precision.
    """
    def __init__(self, degree: int):
        self.name = f"Polynomial degree {degree}"
        self.degree = degree
        # A pipeline runs its steps in order. fit() fits each step on the training data; predict() only applies them.
        self._pipeline = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), LinearRegression())

    def fit(self, X, y):
        self._pipeline.fit(X, y)

    def predict(self, X):
        return self._pipeline.predict(X)

class NeuralNetwork():
    """
    A Keras model with its input scaler and, optionally, a target scaler.
    scale_targets: z-score the targets for training, and scale the predictions back. For regression with targets far from 0: without it, the
        networks often couldn't grow their weights enough to reach targets of about 430 to 910 (see RegressionModelSelection.NeuralNetworkRegressionModelSelection).
    from_logits: the model's output is a logit (linear output layer, trained with BinaryCrossentropy(from_logits=True)). predict() then applies the
        sigmoid, and returns probabilities of class 1.
    """
    def __init__(self, model: keras.Model, loss, epochs: int, learning_rate: float, scale_targets: bool = False, from_logits: bool = False):
        self.name = model.name
        self._model = model
        self._loss = loss
        self._epochs = epochs
        self._learning_rate = learning_rate
        self._from_logits = from_logits
        self._x_scaler = StandardScaler()
        self._y_scaler = StandardScaler() if scale_targets else None

    def fit(self, X, y):
        X = self._x_scaler.fit_transform(X)
        if self._y_scaler:
            y = self._y_scaler.fit_transform(y)
        self._model.compile(
            loss=self._loss,
            optimizer=Adam(learning_rate=self._learning_rate), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
        )
        self._model.fit(X, y, epochs=self._epochs,
                        shuffle=True, # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
                        verbose=0)

    def predict(self, X):
        yhat = self._model.predict(self._x_scaler.transform(X), verbose=0)
        if self._y_scaler:
            yhat = self._y_scaler.inverse_transform(yhat)
        if self._from_logits:
            yhat = keras.ops.convert_to_numpy(keras.ops.sigmoid(yhat))
        return yhat

def BuildNeuralNetworks(l2_lambda: float, model_3_activation: str = "leaky_relu", seed: int = 20) -> list[Sequential]:
    """
    The 3 network architectures compared in the regression and classification model selections. Each has a single linear output.
    l2_lambda: L2 regularization strength of the hidden layers. Decrease to fix high bias; increase to fix high variance.
        For regression with scaled targets, 0.1 was too strong: the models stalled at training MSE 90-190, and one collapsed to predicting the mean.
    model_3_activation: activation of model 3's hidden layers. With plain "relu", the 4 units of its narrow layer sometimes all died (output 0 for
        every input), and the regression model only predicted the training mean (training MSE 9702.85). It happened in 1 of 10 seeds on CPU, and on
        GPU with seed 20. "leaky_relu" lets a small gradient through for negative inputs, so a unit can't die.
    seed: seeds Python, NumPy and the backend, so that the initial weights, and the training that follows in the same order, are repeatable.
    """
    keras.utils.set_random_seed(seed)
    model_1 = Sequential(
        [
            Dense(25, activation = 'relu', kernel_regularizer=l2(l2_lambda)), # Densely connected, or fully connected
            Dense(15, activation = 'relu', kernel_regularizer=l2(l2_lambda)),
            Dense(1, activation = 'linear')
        ],
        name='model_1'
    )

    model_2 = Sequential(
        [
            Dense(20, activation = 'relu', kernel_regularizer=l2(l2_lambda)),
            Dense(12, activation = 'relu', kernel_regularizer=l2(l2_lambda)),
            Dense(12, activation = 'relu', kernel_regularizer=l2(l2_lambda)),
            Dense(20, activation = 'relu', kernel_regularizer=l2(l2_lambda)),
            Dense(1, activation = 'linear')
        ],
        name='model_2'
    )

    model_3 = Sequential(
        [
            Dense(32, activation = model_3_activation, kernel_regularizer=l2(l2_lambda)),
            Dense(16, activation = model_3_activation, kernel_regularizer=l2(l2_lambda)),
            Dense(8, activation = model_3_activation, kernel_regularizer=l2(l2_lambda)),
            Dense(4, activation = model_3_activation, kernel_regularizer=l2(l2_lambda)),
            Dense(12, activation = model_3_activation, kernel_regularizer=l2(l2_lambda)),
            Dense(1, activation = 'linear')
        ],
        name='model_3'
    )
    return [model_1, model_2, model_3]
