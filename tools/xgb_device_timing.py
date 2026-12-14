"""
Time XGBoost fits on the CPU and the GPU, using the same data and settings as TreeEnsembleEpidemiologyRiskModel.BuildXGBoost().

Run from the repo root:
    uv run python -m tools.xgb_device_timing

Each setting is fitted the way _HoldoutGridSearch() fits it for the epidemiology model: n_estimators 1000 as an upper limit,
early stopping after 20 rounds on X_val. A GPU fit is done once before timing, so CUDA start-up isn't counted.
Besides the time, it prints the number of trees and the validation AUC, so you can also see how much the CPU and GPU models differ.
"""
import statistics, time, warnings
import xgboost
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

# From BuildXGBoost()'s grid: the cheapest fits (shallow, fast learning), a middle setting, and the most expensive (deep, slow learning)
SETTINGS = [
    {"max_depth": 3, "min_child_weight": 1, "learning_rate": 0.3},
    {"max_depth": 6, "min_child_weight": 5, "learning_rate": 0.1},
    {"max_depth": 10, "min_child_weight": 1, "learning_rate": 0.025},
]
FIXED = {"random_state": 11, "n_estimators": 1000, "early_stopping_rounds": 20}
REPEATS = 3

def _fit(device, params, X_train, Y_train, X_val, Y_val):
    model = XGBClassifier(**params, **FIXED, device=device)
    start = time.perf_counter()
    model.fit(X_train, Y_train, eval_set=[(X_val, Y_val)], verbose=False)
    seconds = time.perf_counter() - start
    # Same conversion for both devices, so the AUC compares the models rather than where the prediction ran
    auc = roc_auc_score(Y_val, model.predict_proba(X_val)[:, 1])
    return seconds, model.best_iteration + 1, auc

def TimeDevices(X_train, Y_train, X_val, Y_val):
    devices = ["cpu"]
    if not xgboost.build_info().get("USE_CUDA"):
        print("This XGBoost build has no CUDA support: timing the CPU only.")
    else:
        # Warm-up: CUDA start-up is a one-off cost, not part of each fit. Without a usable GPU, XGBoost only warns and quietly trains on the CPU,
        # which would time the CPU twice, so watch for that warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _fit("cuda", SETTINGS[0], X_train, Y_train, X_val, Y_val)
        if any("No visible GPU" in str(w.message) or "Device is changed from GPU to CPU" in str(w.message) for w in caught):
            print("XGBoost found no usable GPU: timing the CPU only.")
        else:
            devices.append("cuda")
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, {REPEATS} fits per row, median time")
    print(f"{'max_depth':>9} {'min_child_weight':>16} {'learning_rate':>13} {'device':>6} {'seconds':>8} {'trees':>5} {'val AUC':>8}")
    for params in SETTINGS:
        for device in devices:
            runs = [_fit(device, params, X_train, Y_train, X_val, Y_val) for _ in range(REPEATS)]
            seconds = statistics.median(r[0] for r in runs)
            _, trees, auc = runs[-1]
            print(f"{params['max_depth']:>9} {params['min_child_weight']:>16} {params['learning_rate']:>13} {device:>6} {seconds:>8.3f} {trees:>5} {auc:>8.5f}")

if __name__ == "__main__":
    from DecisionTree.TreeEnsembleEpidemiologyRiskModel import TreeEnsembleEpidemiologyRiskModel
    # Same arguments as its __main__: 10-year threshold, 10 imputer iterations. _PrepareData() runs in the constructor.
    risk = TreeEnsembleEpidemiologyRiskModel("XGBoostDeviceTiming", None, 10, 10)
    TimeDevices(risk._X_train, risk._Y_train, risk._X_val, risk._Y_val)
