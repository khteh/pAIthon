import textwrap, shap, matplotlib.pyplot as plt

def SHAPForcePlot(base_value, shap_values, feature_names, title: str, figsize=(20, 5)):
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
    """
    shap.force_plot(base_value, shap_values, feature_names=feature_names, matplotlib=True, figsize=figsize, show=False)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_ylim(-0.3, 0.5) # Include the f(x) / base value labels above the bar and trim the empty space below the feature labels
    fig.suptitle(textwrap.fill(title, width=100), fontsize=18, fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.05) # Room for the title above the axis numbers
    plt.show()
    return fig

def SHAPDependencePlot(feature, shap_values, features, title: str, interaction_index="auto", figsize=(10, 7)):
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
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained") # constrained layout keeps the axis labels, the title and the colour bar inside the figure
    shap.dependence_plot(feature, shap_values, features, interaction_index=interaction_index, ax=ax, show=False)
    ax.set_title(textwrap.fill(title, width=60), fontsize=16, fontweight="bold")
    ax.xaxis.label.set_fontsize(14)
    ax.yaxis.label.set_fontsize(14)
    ax.tick_params(labelsize=12)
    plt.show()
    return fig

def SHAPSummaryPlot(shap_values, features, title: str, max_display: int = 20):
    """
    Draw a SHAP summary (beeswarm) plot (shap.summary_plot) with a title.

    shap.summary_plot() accepts a title argument but ignores it for this plot, so the title is added to the figure after it is drawn.

    shap_values: SHAP values of all the samples, shape (n_samples, n_features).
    features: the samples, as a DataFrame (or an array, with feature names) matching shap_values.
    title: shown above the plot. Long titles wrap onto several lines.
    max_display: how many of the most important features to show.
    """
    shap.summary_plot(shap_values, features, max_display=max_display, show=False) # SHAP sizes the figure to the number of features shown
    fig = plt.gcf()
    fig.axes[0].set_title(textwrap.fill(title, width=50), fontsize=16, fontweight="bold")
    fig.tight_layout() # Make room for the title
    plt.show()
    return fig
