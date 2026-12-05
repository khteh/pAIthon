import textwrap, pandas, seaborn
import matplotlib.pyplot as plt
from utils.FigureUtils import SaveOrShow
def CorrelationMatrixHeatMap(df : pandas.DataFrame, title: str = "Correlation Matrix", path: str = None):
    """
    Plot the correlations between all the columns of df as an annotated heatmap.

    df: a DataFrame of numeric (or boolean) columns. The correlations are computed here, so pass the data itself, not df.corr().
    title: shown above the heatmap.
    path: if given, the figure is saved to this file and closed instead of shown. See utils/FigureUtils.SaveOrShow.
    NOTE (Dec 2026): this used to neither show nor save the figure, so it stayed open and popped up at the next plt.show() elsewhere.
    """
    matrix = df.corr()
    fig, ax = plt.subplots(figsize=(15,10), layout="constrained") # constrained layout keeps the title and the labels inside the figure
    seaborn.heatmap(matrix, annot=True, linewidths=0.5, fmt=".2f", cmap="YlGnBu", ax=ax) # https://r02b.github.io/seaborn_palettes/
    ax.set_title(textwrap.fill(title, width=70), fontsize=18, fontweight="bold") # Wrap long titles so they fit the figure width
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom + 0.5, top - 0.5) # To avoid the truncation in y-axis
    SaveOrShow(fig, path)
