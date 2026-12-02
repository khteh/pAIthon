from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping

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