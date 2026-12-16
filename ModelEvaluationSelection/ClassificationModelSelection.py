import os
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
import numpy
from keras.losses import BinaryCrossentropy
from utils.GPU import InitializeGPU
from utils.Plots import plot_bc_dataset
from utils.ConfusionMatrix import ConfusionMatrix
from ModelEvaluationSelection.ModelEvaluationSelection import ModelEvaluationSelection
from ModelEvaluationSelection.Candidates import NeuralNetwork, BuildNeuralNetworks

class ClassificationModelSelection(ModelEvaluationSelection):
    """
    Model evaluation and selection for binary classification with the 3 networks of Candidates.BuildNeuralNetworks().
    The error is the fraction of misclassified examples: a prediction is 1 when the predicted probability of class 1 is at least the threshold.
    To predict 1 only if very confident, use a high threshold. This results in high precision, low recall.
    To predict 1 even when in doubt, use a low threshold. This results in low precision, high recall.
    """
    _error_name = "Classification Error"
    _threshold: float = None
    _epochs: int = None
    _learning_rate: float = None

    def __init__(self, path: str, threshold: float = 0.5, epochs: int = 200, learning_rate: float = 0.01, **kwargs):
        self._threshold = threshold
        self._epochs = epochs
        self._learning_rate = learning_rate
        super().__init__(path, **kwargs)

    def _plot_dataset(self, x, y):
        plot_bc_dataset(x, y, "x1 vs. x2", path=self._plot_path("dataset"))

    def _add_candidates(self):
        super()._add_candidates()
        InitializeGPU() # Before the first model is built: JAX reads its memory settings when it first creates a device buffer
        # The models output logits. BinaryCrossentropy(from_logits=True) is the logistic loss, -ylog(f(X)) - (1 - y)log(1 - f(X)), with f the sigmoid
        # of the logit, computed in a numerically stable way. The candidates' predict() applies the sigmoid, and returns probabilities.
        # l2(0.1) and relu: the settings of the module before the merge, kept until they are tuned for classification
        self._candidates += [NeuralNetwork(model, BinaryCrossentropy(from_logits=True), self._epochs, self._learning_rate, from_logits=True)
                             for model in BuildNeuralNetworks(l2_lambda=0.1, model_3_activation="relu")]

    def _classify(self, probabilities):
        """1 where the probability of class 1 is at least the threshold, else 0"""
        return numpy.where(probabilities >= self._threshold, 1, 0)

    def _error(self, y, yhat) -> float:
        """The fraction of misclassified examples. yhat: the predicted probabilities of class 1."""
        return numpy.mean(self._classify(yhat) != y)

    def TestDataSetPerformance(self):
        """The test error of the selected model, and its confusion matrix on the test set."""
        probabilities = super().TestDataSetPerformance()
        ConfusionMatrix(self._Y_test.reshape([1,-1]), self._classify(probabilities).reshape([1,-1]), "Binary Classification", path=self._plot_path("confusion_matrix"))
        return probabilities

if __name__ == "__main__":
    model = ClassificationModelSelection('./data/data_w3_ex2.csv', threshold=0.5, epochs=200, learning_rate=0.01)
    model.ModelSelection()
    model.TestDataSetPerformance()
