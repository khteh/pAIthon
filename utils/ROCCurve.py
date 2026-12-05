import textwrap, matplotlib.pyplot as plt
from sklearn.metrics import auc, RocCurveDisplay
from utils.FigureUtils import SaveOrShow

def plot_roc_curve(tpr, fpr, title, path: str = None):
    """
    Plot an ROC curve given the true-positive and false-positive rates of a model.
    sklearn.metrics.RocCurveDisplay provides this functionality: see PlotROCCurve() below.
    path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    """
    fig = plt.figure(figsize=(12, 10)) # (width, height)
    # Plot ROC curve
    plt.plot(fpr, tpr, color="red", label="ROC")
    # Plot a line with no predictive power (baseline)
    plt.plot([0, 1], [0, 1], color="blue", linestyle="--", label="Guessing")
    # Customize the plot
    plt.xlabel("False-Positive Rate (fpr)", fontsize=22)
    plt.ylabel("True-Positive Rate (tpr)", fontsize=22)
    # Wrap long titles onto several lines so they fit the figure width instead of being cut off at both ends
    plt.title(textwrap.fill(f"ROC curve of {title}", width=50), fontsize=22, fontweight="bold")
    plt.legend(fontsize='x-large')
    plt.tight_layout() # Keep the title and axis labels inside the figure
    SaveOrShow(fig, path)

def PlotROCCurve(fpr, tpr, title: str, roc_auc: float = None, path: str = None):
    """
    Plot an ROC curve with sklearn.metrics.RocCurveDisplay, with the title above the plot.

    fpr, tpr: false-positive and true-positive rates, e.g. from sklearn.metrics.roc_curve()
    title: model name. The plot title is "{title} ROC Curve", and the legend shows "{title} (AUC = ...)"
    roc_auc: area under the curve. Computed from fpr and tpr when not given.
    path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    Returns the RocCurveDisplay.
    """
    if roc_auc is None:
        roc_auc = auc(fpr, tpr)
    # name= only labels the curve in the legend. Keep it short and put the full title above the plot instead.
    display = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, name=title)
    # Draw on our own figure. constrained_layout keeps the title, the axis labels and the legend inside the figure.
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    display.plot(ax=ax, plot_chance_level=True) # Also draw the diagonal line of a model that guesses at random
    ax.set_title(textwrap.fill(f"{title} ROC Curve", width=35), fontsize=18, fontweight="bold") # Wrap long titles so they fit the figure width
    ax.set_xlabel(ax.get_xlabel(), fontsize=14)
    ax.set_ylabel(ax.get_ylabel(), fontsize=14)
    ax.tick_params(labelsize=12)
    # Move the legend out of the axes, below the plot, so it never covers the curve
    ax.get_legend().remove()
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", fontsize=12, frameon=False)
    SaveOrShow(fig, path)
    return display
