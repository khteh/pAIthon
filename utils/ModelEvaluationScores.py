# Model evaluation using scoring parameter
import textwrap, numpy, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.base import clone
from utils.FigureUtils import SaveOrShow

def KFoldCrossValidation(model, X, Y, k, title="Model Evaluation Scores", path: str = None):
    r"""
    K-fold cross-validation is a statistical technique used to evaluate how well a machine learning model generalizes to unseen data. 
    It is particularly valuable for getting a robust estimate of model performance when you have a limited amount of data.
    
    How It Works:
    The process follows these core steps:
    (1) Split: The entire dataset is divided into \(k\) equal-sized subsets, known as "folds".
    (2 Iterate: The model is trained and tested \(k\) times. 
        In each iteration:One fold is reserved as the testing (validation) set.The remaining \(k-1\) folds are used as the training set.
    (3) Aggregate: After \(k\) iterations, the performance scores (e.g., accuracy, MSE) from each fold are averaged to provide a single, more reliable performance metric.
    
    Why Use It?
    Maximizes Data: Every data point is used for both training and testing at some point in the process.
    Reduces Bias/Variance: By averaging results across multiple splits, it reduces the risk that your performance score is just a result of a "lucky" or "unlucky" random train-test split.
    Reliable Evaluation: It provides a more comprehensive assessment of how the model will perform on completely new data compared to a simple one-time holdout split.

    Common Variations:
    Stratified K-Fold: Ensures each fold has the same proportion of class labels as the original dataset. This is essential for imbalanced classification tasks.
    Repeated K-Fold: The \(k\)-fold process is repeated multiple times with different random shuffles to further stabilize performance estimates.
    Leave-One-Out (LOOCV): An extreme case where \(k\) equals the total number of samples (\(n\)). Each sample is used as a test set exactly once.
    
    Choosing \(K\):
    A common choice is \(k=10\) (or sometimes \(k=5\)), as these values are generally found to provide a good balance between computational cost and reliable performance estimates. 
    Higher values of \(k\) increase computational time because the model must be trained more times.    

    path: if given, the bar chart of the scores is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    NOTE (Dec 2026): the bar chart used to be neither shown nor saved, so it stayed open and popped up at the next plt.show() elsewhere.
    """
    print(f"\n=== {KFoldCrossValidation.__name__} {type(model).__name__} (k:{k}) ===")
    # NOTE (Dec 2026): cross_val_score() refits a fresh copy of the model on each fold with fit(X, y) only - it passes no eval_set. An XGBoost model built with
    # early_stopping_rounds then fails on every fold: "ValueError: Must have at least 1 validation dataset for early stopping."
    # Turn early stopping off and train each fold with the number of trees that early stopping chose for the original model (best_iteration + 1), so the folds
    # evaluate the same model configuration that was selected. The model passed in is not changed: clone() makes an unfitted copy with the same hyperparameters.

    # cross_val_score(model, X, Y, cv=cv, ...), a sklearn function, makes the copies and calls fit() on them internally.
    # It doesn't know because it's written to work with any sklearn-compatible model. The only thing it can rely on is that every model has fit(X, y). 
    # eval_set is an extra that XGBoost adds to its own fit(), and sklearn has no general way to know a model needs validation data. 
    # sklearn's own boosting models avoid the problem by splitting a validation set off inside fit() (validation_fraction), so fit(X, y) is all they need.    
    if getattr(model, "early_stopping_rounds", None) is not None:
        params = {"early_stopping_rounds": None}
        best_iteration = getattr(model, "best_iteration", None) # Raises AttributeError (-> None) if the model has not been fitted with early stopping
        if best_iteration is not None:
            params["n_estimators"] = best_iteration + 1
        model = clone(model).set_params(**params)
        print(f"Early stopping disabled for cross-validation: {params}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(model, X, Y, cv=cv, scoring=None) # scoring=None uses model's default scoring evaluation metric, i.e., accuracy for classification, R^2 for regression
    cv_acc = numpy.mean(cv_acc)
    print(f"Cross-validation accuracy: {cv_acc * 100:.2f}%")
    cv_precision = cross_val_score(model, X, Y, cv=cv, scoring="precision") # scoring=None uses model's default scoring evaluation metric, i.e., accuracy for classification, R^2 for regression
    cv_precision = numpy.mean(cv_precision)
    print(f"Cross-validation precision: {cv_precision}")
    cv_recall = cross_val_score(model, X, Y, cv=cv, scoring="recall") # scoring=None uses model's default scoring evaluation metric, i.e., accuracy for classification, R^2 for regression
    cv_recall = numpy.mean(cv_recall)
    print(f"Cross-validation recall: {cv_recall}")
    cv_f1 = cross_val_score(model, X, Y, cv=cv, scoring="f1") # scoring=None uses model's default scoring evaluation metric, i.e., accuracy for classification, R^2 for regression
    cv_f1 = numpy.mean(cv_f1)
    print(f"Cross-validation F1: {cv_f1}")
    # Visualize the metrics
    metrics = pd.DataFrame({
        "Accuracy": cv_acc,
        "Precision": cv_precision,
        "Recall": cv_recall,
        "F1": cv_f1
    }, index=[0])
    # rot=0: the metric names are short, so keep them horizontal; pandas rotates bar labels 90 degrees by default, which cut them off at the bottom of the figure.
    ax = metrics.T.plot.bar(legend=False, rot=0, figsize=(9, 6))
    ax.set_title(textwrap.fill(title, width=50), fontsize=18, fontweight="bold")
    ax.set_ylim(0, 1.05) # A little headroom for the value labels above bars close to 1
    ax.set_ylabel("Score", fontsize=15)
    ax.tick_params(axis="both", labelsize=14)
    ax.bar_label(ax.containers[0], fmt="%.3f", fontsize=13) # Show each score on top of its bar
    ax.figure.tight_layout() # Make room for the title and the axis labels
    SaveOrShow(ax.figure, path)
