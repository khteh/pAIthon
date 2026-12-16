import textwrap
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from utils.FigureUtils import SaveOrShow
#plt.style.use('./deeplearning.mplstyle')
"""
tight_layout:
The rect parameter defines a rectangle in normalized figure coordinates (left, bottom, right, top) into which the entire subplots area (including labels) will be fit. 
This allows you to specify a custom region within the figure for tight_layout to operate within, leaving space for elements outside this rectangle, such as a main title or a figure-level legend. 
The default value for rect is (0, 0, 1, 1), meaning the entire figure area.
"""
def plot_dataset(x, y, title, path: str = None):
    """Scatter plot of y vs. x. path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow."""
    fig = plt.figure(figsize=(12, 10)) # (width, height)
    plt.scatter(x, y, marker='x', c='r', s=100)
    plt.title(title, fontsize=22, fontweight="bold", y=1.05)
    plt.xlabel("X", fontsize=22)
    plt.ylabel("Y", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    SaveOrShow(fig, path)
    return fig

def plot_train_cv_test(x_train, y_train, x_cv, y_cv, x_test, y_test, title, path: str = None):
    """Scatter plot of the training, cross-validation and test sets, in different markers. path: see plot_dataset()."""
    fig = plt.figure(figsize=(12, 10)) # (width, height)
    plt.scatter(x_train, y_train, marker='x', c='r', label='Training', s=100)
    plt.scatter(x_cv, y_cv, marker='o', c='b', label='Cross Validation', s=100)
    plt.scatter(x_test, y_test, marker='^', c='g', label='Test', s=100)
    plt.title(title, fontsize=22, fontweight="bold", y=1.05)
    plt.xlabel("X", fontsize=22) 
    plt.ylabel("Y", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)    
    plt.legend(fontsize='x-large')
    SaveOrShow(fig, path)
    return fig

def plot_train_cv_mses(degrees, train_mses, cv_mses, title, path: str = None):
    """
    Training and CV MSEs vs. polynomial degree. degrees: the degree of each pair of MSEs, in the same order. path: see plot_dataset().
    NOTE (Dec 2026): this function used to set degrees = range(1,11) itself, ignoring the argument, so any number of degrees other than 10 failed.
    """
    fig = plt.figure(figsize=(12, 10)) # (width, height)
    plt.plot(degrees, train_mses, marker='o', c='r', label='Training MSEs')
    plt.plot(degrees, cv_mses, marker='o', c='b', label='CV MSEs')
    plt.title(title, fontsize=22, fontweight="bold", y=1.05)
    plt.xlabel("Degree", fontsize=22)
    plt.ylabel("MSE", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)    
    plt.legend(fontsize='x-large')
    SaveOrShow(fig, path)
    return fig

def plot_bc_dataset(x, y, title, path: str = None):
    """
    Plot binary classification dataset: x2 vs. x1, with a red x for y=1 and a blue o for y=0. path: see plot_dataset().
    """
    fig = plt.figure(figsize=(12, 10)) # (width, height)
    for i in range(len(y)):
        marker = 'x' if y[i] == 1 else 'o'
        c = 'r' if y[i] == 1 else 'b'
        plt.scatter(x[i,0], x[i,1], marker=marker, c=c, s=100)
    plt.title(title, fontsize=22, fontweight="bold", y=1.05)
    plt.xlabel("X1", fontsize=22)
    plt.ylabel("X2", fontsize=22)
    y_0 = mlines.Line2D([], [], color='r', marker='x', markersize=12, linestyle='None', label='y=1')
    y_1 = mlines.Line2D([], [], color='b', marker='o', markersize=12, linestyle='None', label='y=0')
    plt.legend(handles=[y_0, y_1], fontsize='x-large')
    SaveOrShow(fig, path)
    return fig

def PlotHistogram(data, title: str, xlabel: str, ylabel: str = "Count", bins="auto", figsize=(10, 7), path: str = None):
    """
    Plot a histogram with a title that always fits inside the figure.

    data: the values to plot (a 1-D array, list or pandas Series).
    title: shown above the plot. Long titles wrap onto several lines instead of running past both edges.
    xlabel, ylabel: axis labels.
    bins: number of bins, bin edges, or a strategy name such as "auto" (see matplotlib.pyplot.hist).
    figsize: (width, height) in inches.
    path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    Returns the figure.
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained") # constrained layout keeps the title and the axis labels inside the figure
    ax.hist(data, bins=bins, edgecolor="white")
    ax.set_title(textwrap.fill(title, width=45), fontsize=18, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.tick_params(labelsize=12)
    SaveOrShow(fig, path)
    return fig
