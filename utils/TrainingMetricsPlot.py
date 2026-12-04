import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.style.use('ggplot')

def PlotModelHistory(title, history):
    """
    Plots the training and validation curves of every quantity Keras recorded during fit(): the loss, plus each metric passed to compile(metrics=[...]).
    One panel per quantity, side by side.

    NOTE (Dec 2026): this used to plot only 'accuracy' and 'loss', and returned without plotting anything ("No accuracy metric in history!")
    when the model had no accuracy metric, e.g. GRU_CharacterGeneration, which tracks log_perplexity. It now plots whatever metrics are there.

    history.history is a dict such as {'loss': [...], 'accuracy': [...], 'val_loss': [...], 'val_accuracy': [...]}, one value per epoch.
    The 'val_' keys exist only when fit() was given validation data, and are plotted when present.
    """
    print(f"\n=== {PlotModelHistory.__name__} ===")
    values = history.history
    # Skip keys that are not model quality measures, e.g. 'learning_rate' which Keras records when a learning-rate schedule or ReduceLROnPlateau callback is used
    skip = {"learning_rate", "lr"}
    names = [k for k in values if not k.startswith("val_") and k not in skip]
    # Metrics first, in the order Keras recorded them, loss last: keeps the original layout of accuracy on the left and loss on the right
    names = sorted(names, key=lambda k: k == "loss")
    if not names:
        print("Nothing to plot: history is empty!")
        return
    x = range(1, len(values[names[0]]) + 1)
    fig, axs = plt.subplots(1, len(names), constrained_layout=True, figsize=(10 * len(names), 10), squeeze=False) # 1 row with a column per quantity; figsize = (width, height). squeeze=False: axs is always 2D, even with a single panel
    fig.suptitle(title, fontsize=22, fontweight="bold")
    for ax, name in zip(axs[0], names):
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
    plt.show()# This blocks

def PlotGANLossHistory(title, gen_losses, disc_losses):
    print(f"\n=== {PlotGANLossHistory.__name__} ===")
    fig, axs = plt.subplots(1, 1, constrained_layout=True, figsize=(20, 10)) # 1 row with 1 columns; figsize = (width, height)
    fig.tight_layout(pad=2, rect=[0, 0.03, 1, 0.92]) #[left, bottom, right, top]
    fig.suptitle(title, fontsize=22, fontweight="bold")
    x = range(1, len(gen_losses) + 1)
    axs.plot(x, gen_losses, 'b', label='Generator Loss')
    axs.plot(x, disc_losses, 'r', label='Discriminator Loss')
    axs.legend(fontsize='x-large')
    axs.set_xlabel("Epoch", fontsize=20)
    # Set x-axis tick label size
    axs.tick_params(axis='x', labelsize=20) 
    # Set y-axis tick label size
    axs.tick_params(axis='y', labelsize=20)    
    plt.show()# This blocks
