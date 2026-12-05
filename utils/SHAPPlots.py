import os, textwrap, numpy, pandas as pd, shap, matplotlib.pyplot as plt
from pathlib import Path
from joblib import Parallel, delayed
from matplotlib.lines import Line2D

def _SaveOrShow(fig, path: str = None):
    """
    Save fig to path without showing it. Called at the end of each SHAP plot function. (Showing is commented out below.)
    Saving: the folder is created if needed, and the figure is closed afterwards, so no window opens and memory is freed.
    bbox_inches="tight": the saved image includes everything drawn, such as long titles and SHAP's colour bars, and no extra margin.
    """
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"Saved {path}")
    else:
        # plt.show() # Commented out: it blocks until the window is closed, so a run stopped at every plot. Pass path (a name to the
        # model's constructor) to keep the plot; without one, it's discarded. Uncomment to look at plots interactively again.
        plt.close(fig)

def SHAPForcePlot(base_value, shap_values, feature_names, title: str, figsize=(20, 5), path: str = None):
    """
    Draw a SHAP force plot (shap.force_plot with matplotlib=True) for one prediction, with a title and without wasted space.

    shap.force_plot() draws the f(x) and "base value" labels above the top of its axes (y = 0.25 to 0.43, while the axes end at y = 0.15),
    so they are cut off at the top edge of the figure, and it leaves the axes running down to y = -0.5 although the feature labels end near y = -0.2,
    which leaves a large empty space below the plot. This sets the y-range to fit what is actually drawn, and adds the title above it.

    base_value: the explainer's expected_value (for the class being explained).
    shap_values: the SHAP values of one sample, shape (n_features,).
    feature_names: names of the features, in the same order as shap_values.
    title: shown above the plot. Long titles wrap onto several lines.
    figsize: (width, height) in inches.
    path: if given, the figure is saved to this file, e.g. "output/<name>_RandomForest_force.png", and not shown. See _SaveOrShow.
    """
    shap.force_plot(base_value, shap_values, feature_names=feature_names, matplotlib=True, figsize=figsize, show=False)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_ylim(-0.3, 0.5) # Include the f(x) / base value labels above the bar and trim the empty space below the feature labels
    fig.suptitle(textwrap.fill(title, width=100), fontsize=18, fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.05) # Room for the title above the axis numbers
    _SaveOrShow(fig, path)
    return fig

def SHAPDependencePlot(feature, shap_values, features, title: str, interaction_index="auto", figsize=(10, 7), ylabel: str = None, interaction_labels: dict = None, path: str = None, interaction_name: str = None):
    """
    Draw a SHAP dependence plot (shap.dependence_plot) with a title and without clipped labels or wasted space.

    shap.dependence_plot() draws on a small default figure with fixed margins, so the y-axis label touches the left edge
    and the colour bar leaves a wide empty band on the right. This draws it on our own figure with constrained layout instead.

    feature: the feature to plot on the x-axis (name or index).
    shap_values: SHAP values of all the samples, shape (n_samples, n_features).
    features: the samples, as a DataFrame (or an array, with feature names) matching shap_values.
    title: shown above the plot. Long titles wrap onto several lines.
    interaction_index: the feature used to colour the points; "auto" lets SHAP pick the strongest interaction, None disables colouring.
    figsize: (width, height) in inches.
    ylabel: y-axis label. Default: SHAP's "SHAP value for <feature>". Use it to say what the SHAP values are in, e.g. a probability.
    interaction_labels: for a categorical colouring feature, its codes and their names, e.g. {1.0: "Male", 2.0: "Female"}.
        NOTE (Dec 2026): shap.dependence_plot() always colours by a continuous colour bar. For a feature with a few coded values,
        such as Sex coded 1 and 2, that bar shows meaningless in-between values (1.5) and no names. With interaction_labels, each
        category gets its own colour and a named legend entry instead. Values not listed are drawn grey as "Other".
        Requires features to be a DataFrame, and interaction_index a column name.
    path: if given, the figure is saved to this file and not shown. See _SaveOrShow.
    interaction_name: legend title for interaction_labels, e.g. "Gender" for the column Sex_M. Default: the column name.
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained") # constrained layout keeps the axis labels, the title and the colour bar inside the figure
    if interaction_labels and isinstance(features, pd.DataFrame) and interaction_index in features.columns:
        _CategoricalDependencePlot(ax, feature, shap_values, features, interaction_index, interaction_labels, interaction_name or interaction_index)
    else:
        shap.dependence_plot(feature, shap_values, features, interaction_index=interaction_index, ax=ax, show=False)
    ax.set_title(textwrap.fill(title, width=60), fontsize=16, fontweight="bold")
    if ylabel:
        ax.set_ylabel(textwrap.fill(ylabel, width=45))
    ax.xaxis.label.set_fontsize(14)
    ax.yaxis.label.set_fontsize(14)
    ax.tick_params(labelsize=12)
    _SaveOrShow(fig, path)
    return fig

# SHAP's own blue and red (shap.plots.colors), then more colours for features with more than 2 categories
_CATEGORY_COLOURS = ["#008bfb", "#ff0051", "#7c4dff", "#00b894", "#fdcb6e", "#e17055"]

def _CategoricalDependencePlot(ax, feature, shap_values, features, interaction_index, interaction_labels: dict, legend_title: str):
    """
    The dependence plot of SHAPDependencePlot(), coloured by a categorical feature with a named legend instead of a colour bar.
    Looks like shap.dependence_plot(): the same dot size, colours, axis labels and no top/right frame.
    """
    x = features[feature].to_numpy()
    y = numpy.asarray(shap_values)[:, features.columns.get_loc(feature)]
    codes = features[interaction_index].to_numpy()
    colours = numpy.full(len(codes), "#999999", dtype=object) # grey: a value not in interaction_labels
    handles = []
    for (value, label), colour in zip(interaction_labels.items(), _CATEGORY_COLOURS):
        match = numpy.isclose(codes.astype(float), float(value))
        colours[match] = colour
        handles.append(Line2D([], [], marker="o", linestyle="", color=colour, label=f"{label} ({match.sum()})"))
    other = colours == "#999999"
    if other.any():
        handles.append(Line2D([], [], marker="o", linestyle="", color="#999999", label=f"Other ({other.sum()})"))
    # Draw all the points in one random order, so neither category is always drawn on top of the other where they overlap
    order = numpy.random.default_rng(0).permutation(len(x))
    ax.scatter(x[order], y[order], c=list(colours[order]), s=16, linewidth=0, rasterized=len(x) > 500)
    ax.legend(handles=handles, title=legend_title, fontsize=12, title_fontsize=12)
    ax.set_xlabel(feature)
    ax.set_ylabel(f"SHAP value for\n{feature}")
    ax.spines[["top", "right"]].set_visible(False)

def SHAPSummaryPlot(shap_values, features, title: str, max_display: int = 20, path: str = None):
    """
    Draw a SHAP summary (beeswarm) plot (shap.summary_plot) with a title.

    shap.summary_plot() accepts a title argument but ignores it for this plot, so the title is added to the figure after it is drawn.

    shap_values: SHAP values of all the samples, shape (n_samples, n_features).
    features: the samples, as a DataFrame (or an array, with feature names) matching shap_values.
    title: shown above the plot. Long titles wrap onto several lines.
    max_display: how many of the most important features to show.
    path: if given, the figure is saved to this file and not shown. See _SaveOrShow.
    """
    shap.summary_plot(shap_values, features, max_display=max_display, show=False) # SHAP sizes the figure to the number of features shown
    fig = plt.gcf()
    fig.axes[0].set_title(textwrap.fill(title, width=50), fontsize=16, fontweight="bold")
    fig.tight_layout() # Make room for the title
    _SaveOrShow(fig, path)
    return fig

def ParallelSHAPValues(explainer, X, n_jobs: int = -1, min_rows_per_job: int = 50, method: str = "shap_values"):
    """
    explainer.shap_values(X), computed in parallel: X is split into chunks, one per CPU core, each explained in its own process.
    Same result as explainer.shap_values(X), only faster on a multi-core CPU.

    NOTE (Dec 2026): added because the SHAP plots were slow. For scikit-learn forests, shap.TreeExplainer runs on one CPU core,
    and the cost grows with trees x leaves x depth^2: the random forest (456 trees up to 32 levels deep) took ~90 ms per patient,
    ~1.5 minutes for the 992 test patients, on one core. Threads don't help: SHAP holds Python's interpreter lock (GIL) while it works,
    so separate processes are used. Each process gets its own copy of the model, which costs a moment to start, so small inputs run
    in the current process. Measured on 2 cores: 17.4 s -> 10.8 s for 200 patients; the gain grows with the number of cores.
    (XGBoost doesn't need this: its SHAP values are computed by XGBoost itself, which already uses all cores.)

    explainer: a fitted shap.TreeExplainer.
    X: the samples to explain, a DataFrame or array (n_samples, n_features).
    n_jobs: number of processes; -1 = one per CPU core.
    min_rows_per_job: don't split into chunks smaller than this: below it, process start-up costs more than it saves.
    method: the explainer method to run: "shap_values", or "shap_interaction_values" (much slower, so use a smaller min_rows_per_job).
    Returns: like explainer.<method>(X), e.g. (n_samples, n_features, n_classes) for shap_values of a scikit-learn classifier.
    """
    jobs = os.cpu_count() if n_jobs == -1 else n_jobs
    jobs = max(1, min(jobs, len(X) // min_rows_per_job))
    explain = getattr(explainer, method)
    if jobs == 1:
        return explain(X)
    chunks = numpy.array_split(numpy.arange(len(X)), jobs)
    parts = Parallel(n_jobs=jobs)(delayed(explain)(X.iloc[c] if isinstance(X, pd.DataFrame) else X[c]) for c in chunks)
    return numpy.concatenate(parts, axis=0)

def SHAPInteractionPlot(explainer, X, title: str, class_index: int = None, sample_size: int = 100, max_display: int = 7, random_state: int = 0, path: str = None):
    """
    Compute SHAP interaction values for a random sample of X and draw the SHAP interaction summary plot, with a title.

    SHAP interaction values split each feature's SHAP value into its own (main) effect and its interaction with every other feature:
    a (n_features x n_features) matrix per sample. The diagonal holds the main effects; each off-diagonal pair (i, j) and (j, i) shares the
    interaction effect between features i and j, half each. The rows of a sample's matrix add up to its ordinary SHAP values.
    The plot is a grid: the diagonal cells show each feature's main effect, the other cells the interaction between the row and column
    features, one dot per sample, coloured by the row feature's value. Only the max_display most important features are shown.

    NOTE (Dec 2026): interaction values cost roughly one extra SHAP pass per feature: ~2.5 s per patient on one core for the random forest
    (456 trees up to 32 levels deep, 19 features), ~40 minutes for all 992 test patients. So they are computed for a random sample of
    sample_size patients only, split across the CPU cores (ParallelSHAPValues). A random sample, not the first rows, because callers pass
    the test set sorted by predicted risk: its first rows are only the highest-risk patients.

    explainer: a fitted shap.TreeExplainer.
    X: the samples, a DataFrame (n_samples, n_features).
    title: shown above the plot. Long titles wrap onto several lines. The sample size is added to it.
    class_index: for models with one output per class (scikit-learn classifiers: interaction values (n, M, M, n_classes)), the class to
        explain, e.g. 1 for the positive class. None for models with a single output (XGBoost binary classifier: log-odds).
    sample_size: number of samples to explain. More: smoother picture, proportionally slower.
    max_display: number of features in the grid (max_display x max_display cells).
    random_state: seed of the random sample, so repeated runs explain the same patients.
    path: if given, the figure is saved to this file and not shown. See _SaveOrShow.
    Returns: (figure, interaction values of the sample, the sample).
    """
    sample = X.sample(n=sample_size, random_state=random_state) if len(X) > sample_size else X
    interactions = ParallelSHAPValues(explainer, sample, min_rows_per_job=10, method="shap_interaction_values")
    if interactions.ndim == 4: # (n, M, M, n_classes)
        if class_index is None:
            raise ValueError(f"The model has one output per class: interaction values {interactions.shape}. Pass class_index.")
        interactions = interactions[..., class_index]
    shap.summary_plot(interactions, sample, max_display=max_display, show=False) # SHAP draws its own figure: a grid of max_display x max_display plots
    fig = plt.gcf()
    wrapped = textwrap.fill(f"{title} ({len(sample)} samples)", width=90)
    fig.suptitle(wrapped, fontsize=16, fontweight="bold")
    # Room for the title above the grid's column labels, more for a title wrapped onto several lines
    fig.subplots_adjust(top=0.86 - 0.05 * wrapped.count("\n"))
    _SaveOrShow(fig, path)
    return fig, interactions, sample
