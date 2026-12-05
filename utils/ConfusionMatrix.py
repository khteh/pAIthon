import textwrap, numpy, pandas, seaborn, matplotlib.pyplot as plt
from utils.FigureUtils import SaveOrShow

def ConfusionMatrix(truths, predictions, title: str = "Confusion Matrix", display_labels=None, path: str = None):
    """
    Count and plot a confusion matrix: pandas' crosstab of the true and predicted labels, drawn as a seaborn heatmap.

    NOTE (Dec 2026): merged with PlotConfusionMatrix(), which drew the same counts with sklearn.metrics.ConfusionMatrixDisplay.
    The two images differed only in their axis titles and class labels. This version keeps crosstab, which works for labels of
    any type (bool, int, str), and adds PlotConfusionMatrix()'s class names, shown as "name (raw value)", e.g. "Disease (1)".

    truths, predictions: the true and predicted labels, as 1-D arrays, pandas Series, or arrays of shape (1, N).
    title: shown above the heatmap. Long titles wrap onto several lines.
    display_labels: names for the classes, shown as "name (raw value)" on both axes. Either
        - a list, in the sorted order of the label values, e.g. ["No Disease", "Disease"] for labels 0 and 1 (or False and True); or
        - a dict from label value to name, e.g. {0: "No Disease", 1: "Disease"}. Values it doesn't list are shown as the raw value only.
        None: the raw label values only.
    path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    Returns the confusion matrix as a pandas DataFrame indexed by the raw label values (rows: truths, columns: predictions).
    """
    # Accept 1-D or (1, N) input and flatten both to 1-D, so that crosstab counts each sample once
    truths = numpy.asarray(truths).ravel()
    predictions = numpy.asarray(predictions).ravel()
    assert truths.shape == predictions.shape, f"truths {truths.shape} and predictions {predictions.shape} must have the same number of samples"
    matrix = pandas.crosstab(truths, predictions, rownames=["Truths"], colnames=["Predictions"])
    # crosstab only has a row / column for values that occur. Use every label seen in either array on both axes, so the matrix
    # is square with the same order on both axes even when, e.g., the model never predicts one class (its column is then all 0).
    labels = sorted(set(matrix.index) | set(matrix.columns))
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
    matrix.index.name, matrix.columns.name = "Truths", "Predictions"
    if display_labels is None:
        names = {}
    elif isinstance(display_labels, dict):
        names = display_labels
    else:
        assert len(display_labels) == len(labels), f"display_labels {list(display_labels)} must name each of the {len(labels)} labels {labels}, in this order"
        names = dict(zip(labels, display_labels))
    tick_labels = [f"{names[v]} ({v})" if v in names else str(v) for v in labels]
    shown = pandas.DataFrame(matrix.to_numpy(), index=pandas.Index(tick_labels, name="Truths"), columns=pandas.Index(tick_labels, name="Predictions"))
    print(f"{title}:")
    print(shown)
    # constrained layout keeps the title, the axis labels and the colour bar inside the figure
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(labels) + 5), max(7, 1.0 * len(labels) + 5)), layout="constrained")
    seaborn.heatmap(shown, annot=True, fmt="d", cmap="Blues", ax=ax, annot_kws={"fontsize": 18}) # fmt="d": show counts as integers
    ax.set_title(textwrap.fill(title, width=40), fontsize=18, fontweight="bold") # Wrap long titles onto several lines so they fit the figure width
    ax.set_xlabel(ax.get_xlabel(), fontsize=15, labelpad=10)
    ax.set_ylabel(ax.get_ylabel(), fontsize=15, labelpad=10)
    ax.tick_params(labelsize=14)
    ax.collections[0].colorbar.ax.tick_params(labelsize=12)
    # Keep class labels horizontal while they fit side by side; angle them when many or long labels would overlap
    long_labels = max(len(t) for t in tick_labels) * len(tick_labels) > 40
    plt.setp(ax.get_xticklabels(), rotation=45 if long_labels else 0, ha="right" if long_labels else "center")
    plt.setp(ax.get_yticklabels(), rotation=0)
    SaveOrShow(fig, path)
    return matrix
