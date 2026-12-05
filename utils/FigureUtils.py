from pathlib import Path
import matplotlib.pyplot as plt

def SaveOrShow(fig, path: str = None):
    """
    Save fig to path and close it, without showing it; or show it if no path is given.
    Called at the end of the plot functions in utils/ (ROC curves, confusion matrices, histograms, heatmap, decision tree diagram).

    NOTE (Dec 2026): plt.show() blocks until the window is closed, so a run that draws many plots stops at each one.
    The DecisionTree models pass a path (output/<name>_<model>_<plot>.png, see DecisionTree._PlotPath), so their plots are saved
    and the run carries on. Other callers pass no path and see the window as before.

    Saving: the folder is created if needed, and the figure is closed afterwards, so memory is freed and a later plt.show()
    elsewhere doesn't pop it up. bbox_inches="tight": the saved image includes everything drawn, such as long titles,
    legends below the axes and colour bars, without extra margin.
    """
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"Saved {path}")
    else:
        plt.show() # Blocks until the window is closed
