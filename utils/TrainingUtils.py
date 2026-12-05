from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ReduceLROnPlateau

def CreateTensorBoardCallback(name:str):
    # Create a log directory for storing TensorBoard logs
    logdir = Path(f"logs/{name}/{datetime.now().strftime("%Y-%m-%d-%H%M%S")}")
    return TensorBoard(logdir)

def CreateCircuitBreakerCallback(monitor:str="accuracy", mode:str='max', patience:int = 3, restore_best_weights:bool=True):
    """
    Early-stopping callback which could help prevent overfitting by stopping the training once certain evaluation metrics stop improving / start to plateau.
    Without restore_best_weights, training stops patience epochs after the best epoch, and that later, worse model is the one that gets saved. Over a long run this matters.
    """
    return EarlyStopping(monitor=monitor, mode=mode, patience=patience, restore_best_weights=restore_best_weights)
def CreateLearningRateScheduleCallback(monitor:str="val_loss", mode:str="min", factor:float=0.5, patience:int=5, min_lr:float=1e-6):
    """
    Lower the learning rate when training stalls: multiply it by factor whenever monitor hasn't improved for patience epochs, down to min_lr.

    NOTE (Dec 2026): added because validation accuracy and loss kept swinging widely to the end of training (e.g. 0.97 -> 0.85 -> 0.97),
    while the training curves were smooth. With a constant learning rate, the weights keep moving as much at the end as early on, and
    BatchNormalization's running mean and variance, which validation uses, average over the last ~100 batches (momentum 0.99): they always lag
    behind the current weights by a varying amount. Smaller steps let the weights settle and the running averages catch up.
    Use a patience smaller than the early-stopping one, so the learning rate gets lowered a few times before training stops.
    Keras records the learning rate in the history as "learning_rate"; PlotModelHistory skips it.
    """
    return ReduceLROnPlateau(monitor=monitor, mode=mode, factor=factor, patience=patience, min_lr=min_lr, verbose=1) # verbose=1: print each reduction
