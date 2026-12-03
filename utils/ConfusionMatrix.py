import textwrap, numpy, pandas, seaborn, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def ConfusionMatrix(truths, predictions, title: str = "Confusion Matrix"):
    """
    Show confusion matrix using:
    (1) Pandas' crosstab
    (2) Seaborn heatmap

    truths, predictions: the true and predicted labels, as 1-D arrays, pandas Series, or arrays of shape (1, N).
    title: shown above the heatmap.
    Returns the confusion matrix as a pandas DataFrame (rows: truths, columns: predictions).
    """
    # Accept 1-D or (1, N) input and flatten both to 1-D, so that crosstab counts each sample once
    truths = numpy.asarray(truths).ravel()
    predictions = numpy.asarray(predictions).ravel()
    assert truths.shape == predictions.shape, f"truths {truths.shape} and predictions {predictions.shape} must have the same number of samples"
    print(f"{title}:")
    matrix = pandas.crosstab(truths, predictions, rownames=["Truths"], colnames=["Predictions"])
    print(matrix)
    # constrained layout keeps the title, the axis labels and the colour bar inside the figure
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * matrix.shape[1] + 5), max(7, 1.0 * matrix.shape[0] + 5)), layout="constrained")
    seaborn.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax, annot_kws={"fontsize": 18}) # fmt="d": show counts as integers
    ax.set_title(textwrap.fill(title, width=40), fontsize=18, fontweight="bold") # Wrap long titles onto several lines so they fit the figure width
    ax.set_xlabel(ax.get_xlabel(), fontsize=15, labelpad=10)
    ax.set_ylabel(ax.get_ylabel(), fontsize=15, labelpad=10)
    ax.tick_params(labelsize=14)
    ax.collections[0].colorbar.ax.tick_params(labelsize=12)
    # Keep short class labels horizontal; angle long ones so they don't overlap
    long_labels = max(len(str(c)) for c in matrix.columns) > 6
    plt.setp(ax.get_xticklabels(), rotation=45 if long_labels else 0, ha="right" if long_labels else "center")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.show()
    return matrix

def PlotConfusionMatrix(truths, predictions, title: str = "Confusion Matrix", display_labels=None):
    """
    Plot a confusion matrix with sklearn.metrics.ConfusionMatrixDisplay, with readable text and the title above the plot.

    truths, predictions: the true and predicted labels, as 1-D arrays, pandas Series, or arrays of shape (1, N).
    title: shown above the plot. Long titles wrap onto several lines.
    display_labels: names for the classes, in the order of their values, e.g. ["No Disease", "Disease"] for labels 0 and 1.
                    Defaults to the label values themselves.
    Returns the ConfusionMatrixDisplay.
    """
    # ConfusionMatrixDisplay needs 1-D labels: a (1, N) array is treated as multi-label data and rejected
    truths = numpy.asarray(truths).ravel()
    predictions = numpy.asarray(predictions).ravel()
    # Draw on our own, larger figure: constrained layout keeps the title and the y-axis label inside the figure
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    display = ConfusionMatrixDisplay.from_predictions(truths, predictions, display_labels=display_labels, ax=ax, cmap="Blues", text_kw={"fontsize": 18})
    ax.set_title(textwrap.fill(title, width=40), fontsize=18, fontweight="bold")
    ax.set_xlabel(ax.get_xlabel(), fontsize=15, labelpad=10)
    ax.set_ylabel(ax.get_ylabel(), fontsize=15, labelpad=10)
    ax.tick_params(labelsize=14)
    display.im_.colorbar.ax.tick_params(labelsize=12)
    plt.show()
    return display
