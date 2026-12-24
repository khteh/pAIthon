import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from keras.callbacks import TensorBoard, EarlyStopping, ReduceLROnPlateau, LearningRateScheduler

def CreateTensorBoardCallback(name:str):
    # Create a log directory for storing TensorBoard logs
    logdir = Path(f"logs/{name}/{datetime.now().strftime("%Y-%m-%d-%H%M%S")}")
    return TensorBoard(logdir)

def CreateCircuitBreakerCallback(monitor:str="accuracy", mode:str='max', patience:int = 3, restore_best_weights:bool=True, verbose:int = 1):
    """
    Early-stopping callback which could help prevent overfitting by stopping the training once certain evaluation metrics stop improving / start to plateau.
    Without restore_best_weights, training stops patience epochs after the best epoch, and that later, worse model is the one that gets saved. Over a long run this matters.
    verbose: 0 prints nothing. Any other value prints "Epoch N: early stopping" when it stops, and "Restoring model weights from the end of the best epoch: M"
             with restore_best_weights. EarlyStopping only checks verbose > 0: 1 and 2 behave the same. It's an int to match Keras' verbose convention.

    Why it matters: with the best-epoch model, the probability is meaningful. A prediction of 0.95 is very likely right, while 0.55 really means the model is unsure. 
    With the overfitted model without early stopping, nearly everything came out as 0.99 or 0.01, so you couldn't tell its reliable answers from its mistakes.
    """
    return EarlyStopping(monitor=monitor, mode=mode, patience=patience, restore_best_weights=restore_best_weights, verbose=verbose)

def CreateLearningRateScheduleCallback(monitor:str="val_loss", mode:str="min", factor:float=0.5, patience:int=5, min_lr:float=1e-6,
                                       strategy:str="plateau", initial_lr:float=None, epochs:int=None):
    """
    Callback that lowers the learning rate during training. strategy picks how:

    "plateau" (default): lower the learning rate when training stalls: multiply it by factor whenever monitor hasn't improved for patience epochs, down to min_lr.
        Uses monitor, mode, factor, patience and min_lr.

        NOTE (Dec 2026): added because validation accuracy and loss kept swinging widely to the end of training (e.g. 0.97 -> 0.85 -> 0.97),
        while the training curves were smooth. With a constant learning rate, the weights keep moving as much at the end as early on, and
        BatchNormalization's running mean and variance, which validation uses, average over the last ~100 batches (momentum 0.99): they always lag
        behind the current weights by a varying amount. Smaller steps let the weights settle and the running averages catch up.
        Use a patience smaller than the early-stopping one, so the learning rate gets lowered a few times before training stops.

    "cosine": a fixed schedule that doesn't depend on any metric. The learning rate follows half a cosine wave, from initial_lr at the first epoch
        down to min_lr at the last of epochs epochs: it falls slowly at first, fastest in the middle, and slowly again near the end.
        Uses initial_lr (the optimizer's starting learning rate), epochs (the same number passed to fit) and min_lr. Ignores monitor, mode, factor and patience.

        NOTE (Dec 2026): added for ImageSegmentationUNet. "plateau" either lowered the learning rate too late (training collapsed while it was still at its
        starting value) or, watching val_loss, cut it to min_lr early while mean IoU could still improve. A fixed schedule keeps the steps large early on,
        and steadily smaller after that, whatever the validation metrics do.
        With early stopping, training may end before the last epoch, while the learning rate is still above min_lr.

    Keras records the learning rate in the history as "learning_rate"; PlotModelHistory skips it.
    It returns a Keras callback, and Keras only runs those inside model.fit(). Cannot be used in a custom training loop.
    """
    if strategy == "plateau":
        return ReduceLROnPlateau(monitor=monitor, mode=mode, factor=factor, patience=patience, min_lr=min_lr, verbose=1) # verbose=1: print each reduction
    if strategy == "cosine":
        if not initial_lr or not epochs:
            raise ValueError(f"The cosine schedule needs initial_lr and epochs, got initial_lr={initial_lr}, epochs={epochs}")
        def cosine(epoch, lr):
            # epoch counts from 0: 0 gives initial_lr, epochs - 1 gives min_lr. min(..., 1): stay at min_lr if fit() runs longer than epochs
            progress = min(epoch / max(epochs - 1, 1), 1)
            return min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * progress))
        return LearningRateScheduler(cosine)
    raise ValueError(f"Unknown learning rate schedule strategy {strategy!r}: use 'plateau' or 'cosine'")
