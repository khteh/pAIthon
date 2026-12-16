import os
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
import argparse, numpy
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error
from utils.GPU import InitializeGPU
from utils.Plots import plot_train_cv_test, plot_train_cv_mses, plot_dataset
from ModelEvaluationSelection.ModelEvaluationSelection import ModelEvaluationSelection
from ModelEvaluationSelection.Candidates import PolynomialRegression, NeuralNetwork, BuildNeuralNetworks

class RegressionModelEvaluationSelection(ModelEvaluationSelection):
    """
    Model evaluation and selection for regression: the error is the mean squared error (MSE) divided by 2.
    """
    _error_name = "MSE"

    def _error(self, y, yhat) -> float:
        """
        Recall the equation for calculating the mean squared error (MSE):
            J(W,b) = sum((f_w_b(X) - y) ** 2) / 2 * m
        Scikit-learn's mean_squared_error() only divides by m and not 2*m, where m is the number of examples. Dividing by 2m is the convention of
        Course 1 of this Specialization (cost function lectures), but the calculations still work whether or not you include it. Thus, to match the
        equation above, use the scikit-learn function then divide by 2.
        """
        return mean_squared_error(y, yhat) / 2

    def _plot_dataset(self, x, y):
        # Data set plot to show which points were used as training, cross validation, or test data.
        plot_train_cv_test(self._X_train, self._Y_train, self._X_cv, self._Y_cv, self._X_test, self._Y_test, title="Input vs. Target", path=self._plot_path("dataset"))

class PolynomialRegressionModelSelection(RegressionModelEvaluationSelection):
    """
    Linear regression on polynomial features of degree 1 to max_degree.
                                                                                Training MSE	CV MSE	Test MSE
    Linear model (EvaluateLinearModel())	                                    406.19	        551.78	—
    Degree-2 polynomial (EvaluateLinearModel() after AddPolynomialFeatures())	49.11	        87.70	—
    Best degree from ModelSelection(): degree 6 (TestDataSetPerformance())	    47.15	        79.22	101.50
    """
    _max_degree: int = None
    # The course walkthrough (LinearModelWalkthrough()): one model at a time, with the scaling done by hand
    _scaler: StandardScaler = None
    _linear_model: LinearRegression = None
    _X_train_scaled = None
    _X_cv_scaled = None

    def __init__(self, path: str, max_degree: int = 10, **kwargs):
        self._max_degree = max_degree
        super().__init__(path, **kwargs)

    def _add_candidates(self):
        """
        Automate the steps of model selection by iterating the polynomial degree from 1 to max_degree. Each degree is one candidate, with its own
        PolynomialFeatures and StandardScaler fitted on the training set. A plot shows the training and CV MSEs vs. degree.
        """
        super()._add_candidates()
        self._candidates += [PolynomialRegression(degree) for degree in range(1, self._max_degree + 1)]

    def _plot_errors(self):
        # Only the polynomial candidates: in RegressionModelSelection, the list also holds the networks
        polynomial = [i for i, c in enumerate(self._candidates) if isinstance(c, PolynomialRegression)]
        degrees = [self._candidates[i].degree for i in polynomial]
        plot_train_cv_mses(degrees, [self._train_errors[i] for i in polynomial], [self._cv_errors[i] for i in polynomial], title="Degree of polynomial vs. Train and CV MSEs", path=self._plot_path("polynomial_mses"))

    def LinearModelWalkthrough(self):
        """
        The course's step-by-step evaluation of a linear model, and then of a degree-2 polynomial model, with the scaling done by hand.
        ModelSelection() does the same for every degree from 1 to max_degree, with each candidate's preprocessing in a scikit-learn pipeline.
        """
        print(f"\n=== {self.LinearModelWalkthrough.__name__} ===")
        self._X_train_scaled = self.ScaleData(self._X_train, fit=True)
        # Plot the results
        plot_dataset(x=self._X_train_scaled, y=self._Y_train, title="Scaled Input vs. Target", path=self._plot_path("scaled_dataset"))
        self._X_cv_scaled = self.ScaleData(self._X_cv)
        self.TrainModel()
        linear_mse = self.EvaluateLinearModel()

        self.AddPolynomialFeatures()
        self.TrainModel()
        poly_mse = self.EvaluateLinearModel()
        if linear_mse <= poly_mse:
            print(">>> Linear model is the right choice <<<")
        else:
            print(">>> Polynomial model is the right choice <<<")

    def ScaleData(self, data, fit: bool = False):
        """
        StandardScaler from scikitlearn computes the z-score of your inputs. As a refresher, the z-score is given by the equation:
            z = (x - 𝜇) / sigma
        where 𝜇 is the mean of the feature values and sigma is the standard deviation.
        z-score data with the training set's mean and standard deviation. Call with fit=True for the training set only, then without it
        for the cross-validation and test sets. Fitting each set on its own scales them differently from the data the model learned from.
        """
        if fit:
            # Compute the mean and standard deviation of the training set then transform it
            self._scaler = StandardScaler()
            scaled_data = self._scaler.fit_transform(data)
        else:
            scaled_data = self._scaler.transform(data)
        print(f"data: {data.shape}, scaled_data: {scaled_data.shape}, mean_: {self._scaler.mean_.shape} {self._scaler.mean_} {self._scaler.mean_.squeeze()}")
        print(f"Computed mean of the data: {self._scaler.mean_.squeeze()}") # :.2f does NOT work for list, i.e, when mean_.shape is > 1
        print(f"Computed standard deviation of the data: {self._scaler.scale_.squeeze()}")
        return scaled_data

    def TrainModel(self):
        """
        Create a linear or polynomial regression model using the input data
        """
        # Train the model
        self._linear_model = LinearRegression()
        self._linear_model.fit(self._X_train_scaled, self._Y_train)

    def EvaluateLinearModel(self) -> float:
        """
        To evaluate the performance of your model, you will measure the error for the training and cross validation sets, with the MSE of _error().
        We also included a for-loop implementation so you can check that it's equal.
        Another thing to take note: Since you trained the model on scaled values (i.e. using the z-score), you should also feed in the scaled training set instead of its raw values.
        """
        print(f"\n=== {self.EvaluateLinearModel.__name__} ===")
        # Firstly, evaluate model against the training data set
        # Feed the scaled training set and get the predictions
        yhat = self._linear_model.predict(self._X_train_scaled)

        # Use scikit-learn's utility function and divide by 2
        print(f"Training MSE (using sklearn function): {self._error(self._Y_train, yhat)}")

        # for-loop implementation
        total_squared_error = 0

        for i in range(len(yhat)):
            squared_error_i  = (yhat[i] - self._Y_train[i])**2
            total_squared_error += squared_error_i

        train_mse = total_squared_error / (2*len(yhat))
        print(f"Training MSE (for-loop implementation): {train_mse.squeeze()}") # Remove axes of length one from mse.

        # Secondly, evaluate model against cross-validation data set
        """
        As with the training set, you will also want to scale the cross validation set. An important thing to note when using the z-score is you have to use the mean and standard deviation of the training set when scaling the cross validation set.
        This is to ensure that your input features are transformed as expected by the model. One way to gain intuition is with this scenario:

        Say that your training set has an input feature equal to 500 which is scaled down to 0.5 using the z-score.
        After training, your model is able to accurately map this scaled input x=0.5 to the target output y=300.
        Now let's say that you deployed this model and one of your users fed it a sample equal to 500.
        If you get this input sample's z-score using any other values of the mean and standard deviation, then it might not be scaled to 0.5 and your model will most likely make a wrong prediction (i.e. not equal to y=300).
        You will scale the cross validation set below by using the same StandardScaler you used earlier but only calling its transform() method instead of fit_transform().
        """
        # Feed the scaled cross validation set
        yhat = self._linear_model.predict(self._X_cv_scaled)

        # Use scikit-learn's utility function and divide by 2
        cv_mse = self._error(self._Y_cv, yhat)
        print(f"Cross validation MSE: {cv_mse}")
        return cv_mse

    def AddPolynomialFeatures(self, degree: int = 2, include_bias: bool = False):
        """
        From the graphs earlier, you may have noticed that the target y rises more sharply at smaller values of x compared to higher ones. A straight line might not be the best choice because the target y seems to flatten out as x increases.
        Now that you have these values of the training and cross validation MSE from the linear model, you can try adding polynomial features to see if you can get a better performance. The code will mostly be the same but with a few extra preprocessing steps.
        First, you will generate the polynomial features from your training set. The code below demonstrates how to do this using the PolynomialFeatures class. It will create a new input feature which has the squared values of the input x (i.e. degree=2).
        """
        print(f"\n=== {self.AddPolynomialFeatures.__name__} ===")
        # Instantiate the class to make polynomial features
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)

        # Compute the number of features and transform the training set
        X_train_mapped = poly.fit_transform(self._X_train)

        # Preview the first 5 elements of the new training set. Left column is `x` and right column is `x^2`
        # Note: The `e+<number>` in the output denotes how many places the decimal point should
        # be moved. For example, `3.24e+03` is equal to `3240`
        print(X_train_mapped[:5])

        # Scale the inputs as before to narrow down the range of values: compute the mean and standard deviation of the training set then transform it
        self._X_train_scaled = self.ScaleData(X_train_mapped, fit=True)

        # Preview the first 5 elements of the scaled training set.
        print(self._X_train_scaled[:5])

        # Add the polynomial features to the cross validation set
        X_cv_mapped = poly.transform(self._X_cv)

        # Scale the cross validation set using the mean and standard deviation of the training set
        self._X_cv_scaled = self.ScaleData(X_cv_mapped)

class NeuralNetworkRegressionModelSelection(RegressionModelEvaluationSelection):
    """
    The 3 networks of Candidates.BuildNeuralNetworks(), trained on z-scored inputs and targets. Neural networks can learn non-linear relationships,
    so the input is x alone, without polynomial features.
    RESULTS (Keras 3 + JAX, GPU, seed 20, before the merge into ModelEvaluationSelection/):
    Model 1: Training MSE: 48.31, CV MSE: 86.15
    Model 2: Training MSE: 49.79, CV MSE: 91.13
    Model 3: Training MSE: 48.14, CV MSE: 91.33
    Test MSE of model 1, the one with the lowest CV MSE: 103.48
    Before the fixes, CV MSE was up to 14 times the training MSE: the CV and test sets were scaled with their own mean and standard deviation,
    and with unscaled targets and l2(0.1), the models were often no better than a straight line (training MSE 406.19).
    The targets are z-scored too: unscaled, they run from about 430 to 910. With 30 training examples (one batch per epoch, so 300 Adam steps at
    learning rate 0.01), the networks often couldn't grow their weights enough to reach that range, whatever the L2 strength, including none.
    """
    _epochs: int = None
    _learning_rate: float = None

    def __init__(self, path: str, epochs: int = 300, learning_rate: float = 0.01, **kwargs):
        self._epochs = epochs
        self._learning_rate = learning_rate
        super().__init__(path, **kwargs)

    def _add_candidates(self):
        super()._add_candidates()
        InitializeGPU() # Before the first model is built: JAX reads its memory settings when it first creates a device buffer
        self._candidates += [NeuralNetwork(model, "mse", self._epochs, self._learning_rate, scale_targets=True) for model in BuildNeuralNetworks(l2_lambda=0.01)]

class RegressionModelSelection(NeuralNetworkRegressionModelSelection, PolynomialRegressionModelSelection):
    """
    The polynomial regressions and the networks in a single model selection: one table, one choice by CV MSE, and one test MSE for the selected model.
    Its method resolution order is RegressionModelSelection, NeuralNetworkRegressionModelSelection, PolynomialRegressionModelSelection,
    RegressionModelEvaluationSelection, ModelEvaluationSelection:
    - __init__(): each class takes its own arguments (epochs and learning_rate, then max_degree) and passes the rest on.
    - _add_candidates(): each class calls super() first, so PolynomialRegressionModelSelection adds the polynomial degrees, and then
      NeuralNetworkRegressionModelSelection adds the networks.

    >>> [c.__name__ for c in RegressionModelSelection.__mro__]
    ['RegressionModelSelection', 'NeuralNetworkRegressionModelSelection', 'PolynomialRegressionModelSelection',
    'RegressionModelEvaluationSelection', 'ModelEvaluationSelection', 'object']

    Here's the call trace when the base __init__ runs self._add_candidates() on a RegressionModelSelection object:

    Step	Running	                                What happens
    1	    self._add_candidates()	                RegressionModelSelection defines none (its body is pass), so Python takes the next class in the MRO that does: NeuralNetworkRegressionModelSelection
    2	    NN's super()._add_candidates()	        The next class after NN in this object's MRO is PolynomialRegressionModelSelection, not NN's declared parent
    3	    Polynomial's super()._add_candidates()	Next: RegressionModelEvaluationSelection, which defines none, then ModelEvaluationSelection: pass returns
    4	    back in Polynomial	                    appends degrees 1–10 → list: [deg 1 … deg 10]
    5	    back in NN	                            InitializeGPU(), appends model_1–3 → list: [deg 1 … deg 10, model_1, model_2, model_3]

    Step 2 is the surprising part. In NeuralNetworkRegressionModelSelection, super() doesn't always mean its declared parent, RegressionModelEvaluationSelection. It means "the next class in the MRO of whatever object this is":

    For a plain NeuralNetworkRegressionModelSelection object, that's RegressionModelEvaluationSelection, so only the networks are added.
    For a RegressionModelSelection object, it's PolynomialRegressionModelSelection, so the polynomials get added too.

    That's how the combined class gets all 13 candidates with no code of its own.    
    """
    pass

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    """
    parser = argparse.ArgumentParser(description='Regression model evaluation and selection')
    parser.add_argument('-m', '--models', choices=["all", "polynomial", "nn"], default="all", help='Candidates: the polynomial regressions, the neural networks, or both (default)')
    parser.add_argument('-w', '--walkthrough', action='store_true', help="Run the course's step-by-step linear and degree-2 polynomial evaluation first (with --models all or polynomial)")
    args = parser.parse_args()

    path = './data/data_w3_ex1.csv'
    if args.models == "all":
        selection = RegressionModelSelection(path, max_degree=10, epochs=300, learning_rate=0.01)
    elif args.models == "polynomial":
        selection = PolynomialRegressionModelSelection(path, max_degree=10)
    else:
        selection = NeuralNetworkRegressionModelSelection(path, epochs=300, learning_rate=0.01)
    if args.walkthrough and isinstance(selection, PolynomialRegressionModelSelection):
        selection.LinearModelWalkthrough()
    selection.ModelSelection()
    selection.TestDataSetPerformance()
