import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.style.use('ggplot')

def HistoryPlotFile(title: str) -> str:
    """output/<title>_history.png, with every run of characters other than letters and digits turned into one underscore,
    e.g. "Hand Written Digits NN" -> output/Hand_Written_Digits_NN_history.png."""
    return f"output/{re.sub(r'[^A-Za-z0-9]+', '_', title).strip('_')}_history.png"

def PlotModelHistory(title, history, to_file: str = None):
    """
    Plots the training and validation curves of every quantity Keras recorded during fit(): the loss, plus each metric passed to compile(metrics=[...]).
    One panel per quantity, side by side.

    NOTE (Dec 2026): this used to plot only 'accuracy' and 'loss', and returned without plotting anything ("No accuracy metric in history!")
    when the model had no accuracy metric, e.g. GRU_CharacterGeneration, which tracks log_perplexity. It now plots whatever metrics are there.

    history.history is a dict such as {'loss': [...], 'accuracy': [...], 'val_loss': [...], 'val_accuracy': [...]}, one value per epoch.
    The 'val_' keys exist only when fit() was given validation data, and are plotted when present.

    The figure is saved to a file, never shown, so training scripts don't stop and wait for a window to be closed.
    to_file: where to save it; default HistoryPlotFile(title), i.e. output/<title>_history.png. Pass a name when the title
    is too generic to identify the module (e.g. "CNN"). Each run overwrites the previous plot of the same name.
    """
    print(f"\n=== {PlotModelHistory.__name__} ===")
    values = history.history
    # Skip keys that are not model quality measures, e.g. 'learning_rate' which Keras records when a learning-rate schedule or ReduceLROnPlateau callback is used
    skip = {"learning_rate", "lr"}
    names = [k for k in values if not k.startswith("val_") and k not in skip]
    # Metrics first, in the order Keras recorded them, loss last: keeps the original layout of accuracy on the left and loss on the right
    names = sorted(names, key=lambda k: k == "loss")
    # Validation-only quantities, e.g. a callback's val_coarse_nll with no training counterpart: one panel each, after the others
    names += [k for k in values if k.startswith("val_") and k[4:] not in values and k not in skip]
    if not names:
        print("Nothing to plot: history is empty!")
        return
    x = range(1, len(values[names[0]]) + 1)
    fig, axs = plt.subplots(1, len(names), constrained_layout=True, figsize=(10 * len(names), 10), squeeze=False) # 1 row with a column per quantity; figsize = (width, height). squeeze=False: axs is always 2D, even with a single panel
    fig.suptitle(title, fontsize=22, fontweight="bold")
    for ax, name in zip(axs[0], names):
        if name.startswith("val_"): # validation-only quantity
            label = name[4:].replace("_", " ").title()
            ax.plot(x, values[name], 'r', label=f'Validation {label}')
            ax.set_title(f'Validation {label}', fontsize=20)
        else:
            label = name.replace("_", " ").title() if name != "accuracy" else "Accuracy" # e.g. log_perplexity -> Log Perplexity
            ax.plot(x, values[name], 'b', label=f'Training {label}')
            if f"val_{name}" in values:
                ax.plot(x, values[f"val_{name}"], 'r', label=f'Validation {label}')
                ax.set_title(f'Training and Validation {label}', fontsize=20)
            else:
                ax.set_title(f'Training {label}', fontsize=20)
        ax.legend(fontsize='x-large')
        ax.set_xlabel("Epoch", fontsize=20)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True)) # Whole epochs only, no 1.25, 1.5, ... ticks
        # Set x-axis and y-axis tick label size
        ax.tick_params(axis='x', labelsize=20)
        ax.tick_params(axis='y', labelsize=20)
    to_file = to_file or HistoryPlotFile(title)
    Path(to_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(to_file)
    plt.close(fig)      # free the figure; nothing is shown
    print(f"Saved {to_file}")

def PlotGANLossHistory(title, gen_losses, disc_losses, to_file: str = None, disc_label: str = "Discriminator Loss", more_losses: dict = None):
    """
    Plots the generator and discriminator losses per epoch on one chart.
    The figure is saved to a file, never shown, so training scripts don't stop and wait for a window to be closed.
    to_file: where to save it; default HistoryPlotFile(title), i.e. output/<title>_history.png. Pass a name when the title
    is too generic to identify the module. Each run overwrites the previous plot of the same name.
    disc_label: the legend label of disc_losses, e.g. "Critic Loss" for a WGAN's critic.
    more_losses: other losses to draw on the same chart, as {legend label: one value per epoch}, e.g. those of a second discriminator.
    """
    print(f"\n=== {PlotGANLossHistory.__name__} ===")
    fig, axs = plt.subplots(1, 1, constrained_layout=True, figsize=(20, 10)) # 1 row with 1 columns; figsize = (width, height)
    fig.suptitle(title, fontsize=22, fontweight="bold")
    x = range(1, len(gen_losses) + 1)
    axs.plot(x, gen_losses, 'b', label='Generator Loss')
    axs.plot(x, disc_losses, 'r', label=disc_label)
    for (label, losses), colour in zip((more_losses or {}).items(), ['g', 'm', 'k', 'c']):
        axs.plot(x, losses, colour, label=label)
    axs.legend(fontsize='x-large')
    axs.set_xlabel("Epoch", fontsize=20)
    axs.xaxis.set_major_locator(MaxNLocator(integer=True)) # Whole epochs only
    # Set x-axis tick label size
    axs.tick_params(axis='x', labelsize=20) 
    # Set y-axis tick label size
    axs.tick_params(axis='y', labelsize=20)
    to_file = to_file or HistoryPlotFile(title)
    Path(to_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(to_file)
    plt.close(fig)      # free the figure; nothing is shown
    print(f"Saved {to_file}")
