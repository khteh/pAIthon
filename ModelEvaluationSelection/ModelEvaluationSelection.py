import numpy, tabulate
from sklearn.model_selection import train_test_split
# reduce display precision on numpy arrays
numpy.set_printoptions(precision=2)

class ModelEvaluationSelection():
    """
    Base class for model evaluation and selection with a training, a cross-validation (CV) and a test set:
    1. The data set is split 60/20/20 into the three sets.
    2. ModelSelection() trains every candidate model on the training set, and scores it on the training and CV sets.
    3. The candidate with the lowest CV error is selected.
    4. TestDataSetPerformance() scores only the selected candidate on the test set, once. The test error is then an unbiased estimate of how the
       selected model does on new data. Choosing between models by their test errors would turn the test set into a second CV set, and its
       error would no longer be that estimate.

    Subclasses:
    - add their candidates in _add_candidates(). Each candidate has a name, fit(X, y) and predict(X) on the unscaled data, and does its own
      preprocessing (see Candidates.py), fitted on the training set only.
    - define the error in _error(): lower is better.
    - may plot the data set in _plot_dataset(), and the errors in _plot_errors().
    """
    _X_train = None
    _X_cv = None
    _X_test = None

    _Y_train = None
    _Y_cv = None
    _Y_test = None

    _candidates: list = None
    _train_errors: list[float] = None
    _cv_errors: list[float] = None

    _model = None # The selected candidate: the one with the lowest CV error
    _train_error: float = None
    _cv_error: float = None
    _test_error: float = None

    _error_name: str = "Error" # Shown in the results table, e.g. "MSE"

    def __init__(self, path: str):
        self._prepare_data(path)
        self._candidates = []
        self._add_candidates()

    def _prepare_data(self, path: str):
        print(f"\n=== {self._prepare_data.__name__} ===")
        # Load the dataset from the text file
        data = numpy.loadtxt(path, delimiter=',')

        # Split the inputs and outputs into separate arrays: the input features are all the columns but the last, and the target is the last column.
        # data[:, -1:] keeps the targets 2-D, (m, 1), because the commands later will require it.
        x = data[:, :-1]
        y = data[:, -1:]
        print(f"the shape of the inputs x is: {x.shape}")
        print(f"the shape of the targets y is: {y.shape}")

        # Get 60% of the dataset as the training set. Put the remaining 40% in temporary variables: x_ and y_.
        self._X_train, x_, self._Y_train, y_ = train_test_split(x, y, test_size=0.40, random_state=1)

        # Split the 40% subset above into two: one half for cross validation and the other for the test set
        self._X_cv, self._X_test, self._Y_cv, self._Y_test = train_test_split(x_, y_, test_size=0.50, random_state=1)

        # Delete temporary variables
        del x_, y_

        print(f"the shape of the training set (input) is: {self._X_train.shape}")
        print(f"the shape of the training set (target) is: {self._Y_train.shape}\n")
        print(f"the shape of the cross validation set (input) is: {self._X_cv.shape}")
        print(f"the shape of the cross validation set (target) is: {self._Y_cv.shape}\n")
        print(f"the shape of the test set (input) is: {self._X_test.shape}")
        print(f"the shape of the test set (target) is: {self._Y_test.shape}")
        self._plot_dataset(x, y)

    def _plot_path(self, plot: str) -> str:
        """output/<class name>_<plot>.png, where the subclasses save their plots: each class saves its own files."""
        return f"output/{type(self).__name__}_{plot}.png"

    def _plot_dataset(self, x, y):
        """Plot the data set. Nothing by default."""
        pass

    def _add_candidates(self):
        """
        Append the candidate models to self._candidates. Nothing by default.
        A subclass calls super()._add_candidates() first, then appends its own. A class with several base classes, such as
        RegressionModelSelection, then gets the candidates of all of them, in its method resolution order.
        """
        pass

    def _error(self, y, yhat) -> float:
        """The error of predictions yhat against targets y. Lower is better."""
        raise NotImplementedError(f"{type(self).__name__} must define _error()")

    def _plot_errors(self):
        """Plot the training and CV errors of the candidates. Nothing by default."""
        pass

    def ModelSelection(self):
        """
        Train every candidate on the training set, score it on the training and CV sets, and select the one with the lowest CV error.
        """
        print(f"\n=== {self.ModelSelection.__name__} ===")
        assert self._candidates, f"{type(self).__name__} has no candidates: add them in _add_candidates()"
        self._train_errors = []
        self._cv_errors = []
        for candidate in self._candidates:
            print(f"Training {candidate.name}...")
            candidate.fit(self._X_train, self._Y_train)
            self._train_errors.append(self._error(self._Y_train, candidate.predict(self._X_train)))
            self._cv_errors.append(self._error(self._Y_cv, candidate.predict(self._X_cv)))

        best = int(numpy.argmin(self._cv_errors))
        self._model = self._candidates[best]
        self._train_error = self._train_errors[best]
        self._cv_error = self._cv_errors[best]

        rows = [[c.name, train, cv, "<--" if i == best else ""]
                for i, (c, train, cv) in enumerate(zip(self._candidates, self._train_errors, self._cv_errors))]
        print("\nRESULTS:")
        print(tabulate.tabulate(rows, headers=["Model", f"Training {self._error_name}", f"CV {self._error_name}", "Selected"], tablefmt="psql", floatfmt=".4f"))
        print(f"The model with the lowest CV {self._error_name} is {self._model.name}")
        self._plot_errors()

    def TestDataSetPerformance(self):
        """
        Obtain and publish the generalization error by computing the test set's error, for the selected candidate only.
        The candidate transforms the test set the same way as the training and CV sets: with the preprocessing fitted on the training set.
        """
        print(f"\n=== {self.TestDataSetPerformance.__name__} ===")
        assert self._model, "Run ModelSelection() first"
        yhat = self._model.predict(self._X_test)
        self._test_error = self._error(self._Y_test, yhat)
        print(f"Selected model: {self._model.name}")
        print(f"Training {self._error_name}: {self._train_error:.4f}")
        print(f"Cross Validation {self._error_name}: {self._cv_error:.4f}")
        print(f"Test {self._error_name}: {self._test_error:.4f}")
        return yhat
