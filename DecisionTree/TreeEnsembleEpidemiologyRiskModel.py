import argparse, shap, numpy, pandas as pd, matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer # Don't remove this import. It is needed by the next line of import of "IterativeImputer"
from sklearn.impute import IterativeImputer
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier
from utils.DecisionTreeViz import PlotDecisionTree
from .DecisionTree import DecisionTree
from utils.CIndex import CIndex
from sklearn.metrics import accuracy_score, classification_report, roc_curve, roc_auc_score, recall_score
from utils.ROCCurve import PlotROCCurve
from utils.ConfusionMatrix import ConfusionMatrix
class TreeEnsembleEpidemiologyRiskModel(DecisionTree):
    """
    Tree based models by predicting the 10-year risk of death of individuals from the NHANES | epidemiology dataset.
    NOTE (Dec 2026): the data is now continuous NHANES 1999-2008 with the NCHS 2019 public-use linked mortality files, built by
    data/NHANES/BuildNHANESDataset.py into data/NHANES/NHANES_continuous_X.csv / _y.csv. It replaces the NHANES I (1971-75) subset
    (data/NHANESI_subset_X.csv / _y.csv, still in git history): ~2.5x as many usable rows, a modern population. It has no Sedimentation rate,
    Serum Magnesium, TIBC or TS columns. Only cycles examined by 2008 are used: everyone in them has at least 11 years of follow-up,
    so the 10-year filter in _PrepareData never drops survivors (see BuildNHANESDataset.py).
    https://wwwn.cdc.gov/nchs/nhanes/

    How to read the SHAP Poverty-Age dependence plot:

    x-axis, Poverty index: household income compared with the poverty line, × 100. So 100 = income exactly at the poverty line, 200 = twice it. NHANES caps it at 500 (5 times or more). Further right means richer.
    y-axis, SHAP value: how much the patient's Poverty index changed their predicted probability of dying within 10 years. 
            +0.05 means it pushed the prediction up by 5 percentage points; 
            −0.02 means it pulled it down by 2 points. 
            0 means no effect either way.

    How SHAP explains one prediction: the random forest gives each patient a predicted probability of dying within 10 years. SHAP splits that prediction into a starting point plus one contribution per feature:

    predicted probability = average prediction  +  SHAP(Age)  +  SHAP(Gender)  +  SHAP(Poverty index)  + …
    
    The average prediction is the base value. It's what the model predicts on average across the patients it was trained on: about 13% with your new data, close to the share of people who died within 10 years.
    Each SHAP value is how many percentage points that feature pushed this patient's prediction up (+) or down (−) from that average.

    For example, take a 70-year-old man whose predicted risk is 35%:

                                    Probability
    Average prediction (base value)	0.13
    Age = 70	                    +0.15
    Gender = male	                +0.03
    Poverty index = 120	            +0.02
    All other features together	    +0.02
    His prediction	                0.35
    """
    _threshold:float = None
    _imputer_iterations: int = None
    _imputer: IterativeImputer = None
    _dt: DecisionTreeClassifier = None
    _rf: RandomForestClassifier = None
    _xgb: XGBClassifier = None
    _shap = None
    def __init__(self, name:str, path:str, threshold:float, imputer_iterations:int):
        self._name = name # Prefix of the saved SHAP plot files: output/<name>_<model>_<plot>.png
        self._imputer_iterations = imputer_iterations
        self._threshold = threshold
        self._positive_class = f"death within {threshold:g} years" # Label 1 (True): y = time < threshold, see _PrepareData
        # NHANES codes Sex (RIAGENDR) as 1 = male, 2 = female.
        self._category_labels = {"Sex": {1.0: "Male", 2.0: "Female"}}
        # In dependence plot titles, legends and file names: "Age vs Gender", ..._Age_Gender.png. The data column stays "Sex".
        self._plot_feature_names = {"Sex": "Gender"}
        self._PrepareData()

    def BuildDecisionTreeModel(self, model_path:str, retrain:bool = False):
        """
        NOTE (Dec 2026): Added. A single decision tree, for comparison with the random forest and XGBoost (like TreeEnsembleHeartDisease).
        Chosen by a 5-fold cross-validated grid search on the training set (DecisionTree._CVGridSearch), ranked by ROC AUC, which for this yes/no
        outcome is the same number as the C-Index the ensembles are tuned on (_Evaluate); scikit-learn's built-in "roc_auc" scorer is used for speed.
        Saved to / loaded from model_path like the other models (-r / --retrain to retrain).

        max_depth: the maximum depth of the tree. Lower = fewer splits = less overfitting.
        min_samples_split: the minimum number of people a node needs before it may be split. Higher = fewer splits = less overfitting.
        The values are larger than Heart Disease's: the training set has ~16,800 people instead of 734, and only ~13% of them died within
        10 years, so a leaf needs many people for its death rate to be a stable estimate.
        """
        print(f"\n=== {self.BuildDecisionTreeModel.__name__} ===")
        self._model_path = model_path
        self._dt = self._LoadModel()
        if not self._dt or retrain:
            hyperparams = {
                # Simplest first, so on a tie the simpler tree wins (see DecisionTree._CVGridSearch).
                'max_depth': [1, 2, 3, 4, 5, 6, 8, 10, 12, None], # None: no depth limit
                'min_samples_split': [2000, 1000, 500, 200, 100, 50, 10, 2],
            }
            fixed_hyperparams = {
                'random_state': 10,
            }
            self._dt = self._CVGridSearch(DecisionTreeClassifier, self._X_train, self._Y_train, hyperparams, fixed_hyperparams, scoring="roc_auc", folds=5)
            print(f"Best hyperparameters:\n{self._best_hyperparams}")
        print(f"Tree depth: {self._dt.get_depth()}, leaves: {self._dt.get_n_leaves()}")
        # Features the tree actually splits on. Every other feature gets a SHAP value of exactly 0 for every person.
        print(f"Features used: {[f for f, importance in zip(self._X_train.columns, self._dt.feature_importances_) if importance > 0]}")
        self._shap = shap.TreeExplainer(self._dt)
        print(f"Train C-Index: {CIndex(self._Y_train, self._dt.predict_proba(self._X_train)[:, 1])}")
        print(f"Val C-Index: {CIndex(self._Y_val, self._dt.predict_proba(self._X_val)[:, 1])}")
        print(f"classes: {self._dt.classes_}") # classes: [False  True]
        # The tree diagram is only readable for a small tree; a deep one would be thousands of pixels wide.
        if self._dt.get_n_leaves() <= 32:
            PlotDecisionTree(self._dt, self._X_train.columns, ['survived', 'died'], f"Epidemiology Risk Model (Decision Tree)", path=self._PlotPath("DecisionTree", "tree")) # Matches self._dt.classes_ [False True]
        else:
            print(f"Tree diagram skipped: {self._dt.get_n_leaves()} leaves is too many to read.")
        self._ExplainSKLearnTreePrediction([("Age", "Sex"), ("Poverty index", "Age")], self._dt, "DecisionTree", "Decision Tree")
        self._EvaluateTest(self._dt)

    def BuildRandomForestModel(self, model_path:str, retrain:bool = False):
        """
        All of the hyperparameters found in the decision tree model will also exist in this algorithm, since a random forest is an ensemble of many Decision Trees.
        One additional hyperparameter for Random Forest is called n_estimators (default=100) which is the number of Decision Trees that make up the Random Forest.
        Remember that for a Random Forest, we randomly choose a subset of the features AND randomly choose a subset of the training examples to train each individual tree.

        if n is the number of features, we will randomly select sqrt(n) of these features to train each individual tree.
        set the max_features parameter to n

        n_jobs parameter can be used to speed up training jobs.

        Since the fitting of each tree is independent of each other, it is possible fit more than one tree in parallel.
        So setting n_jobs higher will increase how many CPU cores it will use. Note that the numbers very close to the maximum cores of your CPU may impact on the overall performance of your PC and even lead to freezes.
        Changing this parameter does not impact on the final result but can reduce the training time.        
        """
        print(f"\n=== {self.BuildRandomForestModel.__name__} ===")
        self._model_path = model_path
        self._rf = self._LoadModel()
        if not self._rf or retrain:
            hyperparams = {
                
                # how many trees should be in the forest (int)
                'n_estimators': [456, 789],

                # the maximum depth of trees in the forest (int). If None, then nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples.
                'max_depth': [11,13,15, None],
                
                # the minimum number of samples in a leaf as a fraction
                # of the total number of samples in the training set
                # Can be int (in which case that is the minimum number)
                # or float (in which case the minimum is that fraction of the
                # number of training set samples)
                'min_samples_leaf': [1,3,5,7,9],
            }
            fixed_hyperparams = {
                'random_state': 10,
            }
            self._rf = self._EnsembleGridSearch(RandomForestClassifier, self._X_train, self._Y_train, self._X_val, self._Y_val, hyperparams, fixed_hyperparams)
            # Best hyperparameters:
            # {'n_estimators': 456, 'max_depth': None, 'min_samples_leaf': 5, 'random_state': 10}
            # Train C-Index: 0.9872592913256227
            # Val C-Index: 0.7800695629347684
            # classes: [False  True]
            print(f"Best hyperparameters:\n{self._best_hyperparams}")
        self._shap = shap.TreeExplainer(self._rf)

        y_train_best = self._rf.predict_proba(self._X_train)[:, 1]
        print(f"Train C-Index: {CIndex(self._Y_train, y_train_best)}")

        y_val_best = self._rf.predict_proba(self._X_val)[:, 1]
        print(f"Val C-Index: {CIndex(self._Y_val, y_val_best)}")
        print(f"classes: {self._rf.classes_}") # classes: [False  True]
        cindex, subgroup = self._bad_subset(self._rf, self._X_train, self._Y_train)
        print(f"Train dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        cindex, subgroup = self._bad_subset(self._rf, self._X_val, self._Y_val)
        print(f"Validation dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        cindex, subgroup = self._bad_subset(self._rf, self._X_test, self._Y_test)
        print(f"Test dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        #PlotDecisionTree(self._rf, self._X_test.columns, ['neg', 'pos'], "Epidemiology Risk Model (Decision Tree)") AttributeError: 'RandomForestClassifier' object has no attribute 'tree_'
        self._ExplainSKLearnTreePrediction([("Age", "Sex"), ("Poverty index", "Age")], self._rf, "RandomForest", "Random Forest")
        self._EvaluateTest(self._rf) # NOTE (Dec 2026): test-set C-Index, accuracy, ROC curve, confusion matrix and report, like TreeEnsembleHeartDisease

    def BuildXGBoost(self, model_path:str, retrain:bool = False):
        """
        Gradient Boosting model, called XGBoost. The boosting methods train several trees, but instead of them being uncorrelated to each other, now the trees are fit one after the other in order to minimize the error.

        The model has the same parameters as a decision tree, plus the learning rate.

        The learning rate is the size of the step on the Gradient Descent method that the XGBoost uses internally to minimize the error on each train step.
        One interesting thing about the XGBoost is that during fitting, it can take in an evaluation dataset of the form (X_val,y_val).

        On each iteration, it measures the cost (or evaluation metric) on the evaluation datasets.
        Once the cost (or metric) stops decreasing for a number of rounds (called early_stopping_rounds), the training will stop.
        More iterations lead to more estimators, and more estimators can result in overfitting.
        By stopping once the validation metric no longer improves, we can limit the number of estimators created, and reduce overfitting.

        We can then set a large number of estimators, because we can stop if the cost function stops decreasing.

        Note some of the .fit() parameters:

        eval_set = [(X_train_eval,y_train_eval)]:Here we must pass a list to the eval_set, because you can have several different tuples ov eval sets.
        early_stopping_rounds: This parameter helps to stop the model training if its evaluation metric is no longer improving on the validation set.
        The model keeps track of the round with the best performance (lowest evaluation metric). For example, let's say round 16 has the lowest evaluation metric so far.
        Each successive round's evaluation metric is compared to the best metric. If the model goes 10 rounds where none have a better metric than the best one, then the model stops training.
        The model is returned at its last state when training terminated, not its state during the best round. For example, if the model stops at round 26, but the best round was 16, the model's training state at round 26 is returned, not round 16.
        Note that this is different from returning the model's "best" state (from when the evaluation metric was the lowest).
        """
        print(f"\n=== {self.BuildXGBoost.__name__} ===")
        self._model_path = model_path
        self._xgb = self._LoadModel()
        # define a subset of our training set (we should not use the test set here).
        #n = int(len(self._X_train)*0.8) ## Let's use 80% to train and 20% to eval
        #X_train_fit, X_train_eval, y_train_fit, y_train_eval = self._X_train[:n], self._X_train[n:], self._Y_train[:n], self._Y_train[n:]
        if not self._xgb or retrain:
            # - min_samples_leaf is a scikit-learn parameter. XGBoost ignored it ("Parameters: { "min_samples_leaf" } are not used."), so its 4 values trained 4 identical models.
            # - max_depth=None is NOT "unlimited depth" in XGBoost; it means XGBoost's default depth of 6.
            # - Boosting builds many shallow trees that each correct the previous ones; depths of 11-15 suit a random forest's independent deep trees but overfit when boosting.
            # - n_estimators is only an upper limit when early stopping picks the number of trees, so tuning it mostly repeated identical fits. It is now fixed and large.
            hyperparams = {
                # Maximum depth of each tree. Shallow trees are typical for boosting. (None would mean XGBoost's default of 6.)
                'max_depth': [3, 4, 6, 8, 10],

                # XGBoost's counterpart to min_samples_leaf: the minimum sum of instance weights (hessians) in a leaf. For binary log-loss each sample contributes p(1-p) <= 0.25,
                # so this is not a sample count: min_child_weight=1 needs at least 4 samples in a leaf when p = 0.5 and more when the predictions are confident. Larger = more conservative.
                'min_child_weight': [1, 3, 5, 7, 9],

                # Shrinkage applied to each new tree. Smaller values need more trees but usually generalise better.
                'learning_rate': [0.025, 0.05, 0.1, 0.3],
            }
            fixed_hyperparams = {
                'random_state': 11,
                'n_estimators': 1000, # Upper limit only; early stopping chooses the actual number of trees (best_iteration + 1)
                "early_stopping_rounds": 20 # NOTE (Dec 2026): was 10. With learning_rate as low as 0.025 each round improves the validation score only a little, so allow more rounds without improvement before stopping.
            }
            self._xgb = self._EnsembleGridSearch(XGBClassifier, self._X_train, self._Y_train, self._X_val, self._Y_val, hyperparams, fixed_hyperparams)
            print(f"Best hyperparameters:\n{self._best_hyperparams}")
        self._shap = shap.TreeExplainer(self._xgb)
        y_train_best = self._xgb.predict_proba(self._X_train)[:, 1]
        print(f"Train C-Index: {CIndex(self._Y_train, y_train_best)}")

        y_val_best = self._xgb.predict_proba(self._X_val)[:, 1]
        print(f"Val C-Index: {CIndex(self._Y_val, y_val_best)}")
        print(f"classes: {self._xgb.classes_}") # classes: [False  True]
        cindex, subgroup = self._bad_subset(self._xgb, self._X_train, self._Y_train)
        print(f"Train dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        cindex, subgroup = self._bad_subset(self._xgb, self._X_val, self._Y_val)
        print(f"Validation dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        cindex, subgroup = self._bad_subset(self._xgb, self._X_test, self._Y_test)
        print(f"Test dataset Subgroup size: {subgroup}, C-Index: {cindex}")
        #PlotDecisionTree(self._xgb, self._features, ['neg', 'pos'], "Epidemiology Risk Model (XGBoost)") AttributeError: 'XGBClassifier' object has no attribute 'tree_'
        self._ExplainXGBoostPrediction([("Age", "Sex"), ("Poverty index", "Age")])
        self._EvaluateTest(self._xgb) # NOTE (Dec 2026): test-set C-Index, accuracy, ROC curve, confusion matrix and report, like TreeEnsembleHeartDisease

    def PlotCalibration(self):
        print(f"\n=== {self.PlotCalibration.__name__} ===")
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
        for model, name in [(self._dt, "Decision Tree"), (self._rf, "Random Forest"), (self._xgb, "XGBoost")]:
            self._Calibration(model, name, ax)
        ax.set_xlabel("Predicted risk of death within 10 years")
        ax.set_ylabel("Observed share who died")
        ax.set_title("Calibration on the test set")
        ax.set_xlim(0, 0.65); ax.set_ylim(0, 0.65)
        ax.legend()
        fig.savefig(self._PlotPath("All", "calibration"), bbox_inches="tight")
        print(f"Saved {self._PlotPath("All", "calibration")}")

    def _PrepareData(self):
        """
        NHANES | epidemiology dataset. This dataset contains various features of hospital patients as well as their outcomes, i.e. whether or not they died within 10 years (self._threshold).
        The cut-off depends on when the death follow-up ends, not on today's date.

        The public death records only follow participants up to 31 December 2019. For each participant, all the data says is whether they had died by then, and if so when. Nothing after 2019 is recorded, even though it's now 2026.

        Examined in	Follow-up known	Can the model tell if they died within 10 years?
        1999–2008	11–20 years	Yes, for everyone
        2009–2010	9–11 years	Only for some
        2015–2016	3–5 years	Only for those who died by 2019. A survivor might still have died in 2020–2026, and the data can't say

        For a 2015 participant still alive at the end of 2019, the model sees "alive after 4 years", which doesn't answer "did they die within 10 years?". 
        That's why _PrepareData drops them, and it's why including those cycles would keep only their deaths. That was the distortion in the 2009–2010 numbers: half the rows dropped and the death share doubled.

        The cut-off moves only when longer follow-up becomes public. CDC already has follow-up to the end of 2022, but only in the restricted version for approved researchers. 
        If a public version is released, cycles examined up to about 2012 would qualify. The script would then need the new death-record file names, and you'd add 2009 and 2011 to --cycles.        

        Find the file names by looking in the same CDC folder the script downloads from. CDC puts each new public release there.

        1. Open the folder in a browser: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/. It's a plain file listing. 
                                        The current NHANES files are named NHANES_1999_2000_MORT_2019_PUBLIC.dat to NHANES_2017_2018_MORT_2019_PUBLIC.dat, where 2019 is the year follow-up ends. 
                                        The NHIS_ and NHANES_III_ files belong to other surveys.
        2. Check the announcement page: https://www.cdc.gov/nchs/linked-data/mortality-files/index.html says which follow-up period the public files cover. 
                                        That's the easiest way to notice a new release. When CDC publishes new files, the older ones tend to move into the folder's archived_files subfolder, which is where you'd still find the 2019 files.
        3. Read the new data dictionary linked from that page. It would show whether the column layout changed and which survey cycles are covered.

        Switching to a newer public release is now a single option instead of a code edit:
        $ uv run python -m data/NHANES/BuildNHANESDataset --mortality-year 2022

        What changes with the year:

        Which death-record files are downloaded: NHANES_<cycle>_MORT_<year>_PUBLIC.dat. The default stays 2019, the latest public release.
        Which cycles are built by default: the script now works them out, as every cycle with a full 10 years of follow-up before the end of that year:
        2019 → 1999 to 2007, the same as before
        2022 → 1999 to 2011, adding 2009–2010 and 2011–2012

        --cycles still overrides this, and --cycles all builds everything.        
        """
        print(f"\n=== {self._PrepareData.__name__} ===")
        # Continuous NHANES 1999-2008, built by data/NHANES/BuildNHANESDataset.py (see the class docstring). Same layout as the old NHANES I files:
        # an unnamed index column, then the features; y: years from the exam, positive = died at that time, negative = alive at that time.
        # Unknown incomes are already empty (NaN), so the NHANES I "Poverty index 999 = unknown" fix is no longer needed: the imputer below fills them in.
        X = pd.read_csv("data/NHANES/NHANES_continuous_X.csv")
        y = pd.read_csv("data/NHANES/NHANES_continuous_y.csv")["y"]
        # Same rows, same order as X and y: the survey cycle of each participant, among other details (written by BuildNHANESDataset.py)
        meta = pd.read_csv("data/NHANES/NHANES_continuous_meta.csv")
        assert len(meta) == len(X) == len(y), f"NHANES_continuous_meta.csv ({len(meta)} rows) doesn't match X ({len(X)}) / y ({len(y)}): rebuild the dataset with BuildNHANESDataset.py"
        print(f"X: {X.shape}, Y: {y.shape}")
        print(f"X columns: {X.columns}")
        df = X.drop([X.columns[0]], axis=1)
        df.loc[:, 'time'] = y
        df.loc[:, 'death'] = numpy.ones(len(X))
        df.loc[df.time < 0, 'death'] = 0
        df.loc[:, 'time'] = numpy.abs(df.time)
        # "Censored" is a survival-analysis term. It means we stopped watching someone before we found out what happened to them. 
        # It's not about privacy or redaction; their observation was cut short.
        # An example from NHANES:
        # The public death records follow everyone up to 31 December 2019. Then:
        # 1. Someone examined in 2015 and still alive at the end of 2019 is known to have survived 4 years. Whether they died in 2021 or are still alive today is unknown. Their record is censored at 4 years.
        # 2. Someone examined in 2003 and alive at the end of 2019 is censored at about 16 years. That still answers the 10-year question: they survived it.
        # 3. Someone examined in 2003 who died in 2008 isn't censored. Their outcome, death after 5 years, is fully known.
        # So a censored person gives you a lower bound ("alive for at least 4 years"), not an outcome.
        # Why it matters for a 10-year model:
        # The question is "did this person die within 10 years?". It has a clear answer for:
        # - anyone who died within 10 years, and
        # - anyone followed for more than 10 years and still alive.
        # It has no answer for someone alive but followed for less than 10 years, like the 2015 example. Counting them as "survived" would be wrong; 
        # some of them will die before their 10 years are up. That's why this method drops them:
        mask = (df.time > self._threshold) | (df.death == 1)
        self._PrintCycles(meta["Cycle"], df.time, df.death, mask)
        df = df[mask]
        X = df.drop(['time', 'death'], axis='columns')
        y = df.time < self._threshold
        print(f"X columns: {X.columns}")
        print("X:")
        print(X.head())
        print("Y:")
        print(y.head())

        # Get 80% of the dataset as the training set. Put the remaining 40% in temporary variables: x_ and y_.
        self._X_train, x_, self._Y_train, y_ = train_test_split(X, y, test_size=0.20, random_state=1)

        # Split the 40% subset above into two: one half for cross validation and the other for the test set
        self._X_val, self._X_test, self._Y_val, self._Y_test = train_test_split(x_, y_, test_size=0.50, random_state=1)

        # Delete temporary variables
        del x_, y_

        print(f"X_train: {self._X_train.shape}, Y_train: {self._Y_train.shape}, X_val: {self._X_val.shape}, Y_val: {self._Y_val.shape}, X_test: {self._X_test.shape}, Y_test: {self._Y_test.shape}")
        # Impute using regression on other covariates
        self._imputer = IterativeImputer(random_state=0, sample_posterior=False, max_iter=self._imputer_iterations, min_value=0)
        self._imputer.fit(self._X_train)
        self._X_train = pd.DataFrame(self._imputer.transform(self._X_train), columns=self._X_train.columns, index=self._X_train.index)
        self._X_val = pd.DataFrame(self._imputer.transform(self._X_val), columns=self._X_val.columns, index=self._X_val.index)
        self._X_test = pd.DataFrame(self._imputer.transform(self._X_test), columns=self._X_test.columns, index=self._X_test.index)

    def _PrintCycles(self, cycles, time, death, kept):
        """
        Which NHANES survey cycles the data comes from, and what the threshold-year filter in _PrepareData does to each:
        participants, rows kept (died, or followed up for more than the threshold), deaths within the threshold among them, and the
        longest follow-up. A cycle that loses many rows, or whose death share is much higher than the others', lacks full follow-up:
        its survivors are dropped but its deaths are kept, which biases the labels (see BuildNHANESDataset.py).
        """
        died = kept & (death == 1) & (time < self._threshold)
        summary = pd.DataFrame({
            "participants": cycles.value_counts(),
            "kept": cycles[kept].value_counts(),
            f"died within {self._threshold:g} years": cycles[died].value_counts(),
            "longest follow-up (years)": time.groupby(cycles).max().round(1),
        }).fillna(0).sort_index()
        summary = summary.astype({c: int for c in summary.columns if c != "longest follow-up (years)"})
        summary[f"death share of kept"] = (summary[f"died within {self._threshold:g} years"] / summary["kept"].where(summary["kept"] > 0)).map("{:.1%}".format)
        summary.loc["all cycles"] = [len(cycles), int(kept.sum()), int(died.sum()), round(time.max(), 1), f"{died.sum() / max(kept.sum(), 1):.1%}"]
        print(f"NHANES cycles used ({len(summary) - 1}):\n{summary.to_string()}")

    def _bad_subset(self, model, X, Y):
        # define mask to select large subset with poor performance
        # currently mask defines the entire set
        print(f"\n=== {self._bad_subset.__name__} ===")
        mask = X["Age"] > 65
        #print(f"X: {X.shape}, Y: {Y.shape}, mask: {mask}")
        X_subgroup = X[mask]
        y_subgroup = Y[mask]
        subgroup_size = len(X_subgroup)

        y_subgroup_preds = model.predict_proba(X_subgroup)[:, 1]
        performance = CIndex(y_subgroup.values, y_subgroup_preds)
        return performance, subgroup_size
    
    def _EvaluateTest(self, model):
        """
        NOTE (Dec 2026): Added. The module used to report only the train and validation C-Index, and nothing on the whole test set, so the
        models could not be compared on held-out data the way TreeEnsembleHeartDisease does.

        C-Index vs AUC: for a yes/no outcome like this one (death within the threshold, with no censoring left after _PrepareData's filter),
        the C-Index computed by utils.CIndex (lifelines.concordance_index) is exactly the ROC AUC: the probability that a person who died
        gets a higher predicted risk than one who survived, with ties counted as half. Both are printed; they should agree.

        Accuracy: only ~13% of the kept participants died within 10 years, so a model that predicts "survived" for everyone is already ~87%
        accurate. The majority-class baseline is printed next to the accuracy for that reason. Accuracy, the confusion matrix and the report
        use the default 0.5 probability cutoff (model.predict()); the C-Index / AUC and the ROC curve use no cutoff.

        C-index vs ROC AUC:
        They are two names for the same probability: pick one person who died and one who survived at random; how often does the model give the higher risk to the one who died? They just get there by different routes.

        The C-Index counts pairs directly

        1. Which pairs: every pair of one death and one survivor, about 517,000 in your test set.
        2. Scoring: correctly ordered = 1, tie = ½, wrong = 0.
        3. The C-Index: the average over all pairs.

        The ROC AUC measures an area, which counts the same pairs

        Sort everyone from highest to lowest predicted risk, then walk down the list while drawing the ROC curve:

        1. Each death moves the curve up by 1/(number of deaths).
        2. Each survivor moves it right by 1/(number of survivors).

        When the curve steps right for a survivor, the area added under that step equals the share of deaths already passed, meaning the deaths ranked above that survivor. Adding those areas up over all survivors gives the share of death–survivor pairs where the death ranks higher: the C-Index. Ties make a diagonal step, which adds exactly half.

        A tiny example with 2 deaths and 2 survivors

        Person	    Risk
        Died A	    0.9
        Survived A	0.7
        Died B	    0.6
        Survived B	0.2
        - C-Index: of the 4 death–survivor pairs, 3 are correctly ordered. The exception is Died B (0.6) vs Survived A (0.7). So 3/4 = 0.75.
        - ROC AUC: walking down the list, Died A steps up to ½. Survived A steps right, adding ½ × ½ = 0.25. Died B steps up to 1. Survived B steps right, adding ½ × 1 = 0.5. The total area is 0.75.

        Why they match here but don't in general:
        The C-Index was designed for survival data. There, each person has a follow-up time and some are censored, still alive when observation ended. A pair only counts if you know who died first, and the times matter. The ROC AUC knows nothing about time.

        C-Index and ROC AUC give the same number only when the outcome is a plain yes/no with no censored people. That's what _PrepareData makes:

        1. Removed: anyone alive but followed for less than 10 years.
        2. What's left: everyone either died within 10 years or is known to have survived 10 years.

        So the only usable pairs are death–survivor pairs, and the C-Index reduces to the pair count above. That's why your outputs agree to the last digit or so: 0.8550229568411386 vs …387, a floating-point rounding difference.        
        """
        print(f"\n=== {self._EvaluateTest.__name__} {type(model).__name__} ===")
        model_name = self._ModelName(model) # e.g. RandomForest, for the file names: output/<name>_<model>_<plot>.png
        title = f"{self._positive_class.capitalize()} ({model_name})"
        probabilities = model.predict_proba(self._X_test)[:, 1] # Probability of class 1 (True): {self._positive_class}
        predictions = model.predict(self._X_test)

        # 1. C-Index and AUC (threshold-free ranking)
        # Each model gives every person a predicted risk, such as 0.62 or 0.08. Then:
        # Take every pair of one person who died within 10 years and one who survived. The test set has 285 deaths and 1,815 survivors, so 285 × 1,815 = about 517,000 pairs.
        # For each pair, check whether the model gave the person who died the higher risk. That pair counts as correctly ordered. A tie counts as half.
        # The C-Index is the share of pairs ordered correctly.        
        auc_score = roc_auc_score(self._Y_test, probabilities)
        print(f"Test C-Index: {CIndex(self._Y_test, probabilities)}")
        print(f"AUC Score: {auc_score}")

        # 2. Accuracy at the 0.5 cutoff, with the majority-class baseline
        # NOTE (Dec 2026): The baseline is the share of the larger class among the TEST LABELS (here: survivors). It uses no model predictions; it is
        # the accuracy a model would get by answering "survived" for everyone. Printed on its own line so it isn't mistaken for a model's result.
        baseline = max(self._Y_test.mean(), 1 - self._Y_test.mean())
        print(f"Accuracy: {accuracy_score(self._Y_test, predictions)}")
        print(f"Baseline (share of the larger class in the test labels, no model): {baseline}")
        # NOTE (Dec 2026): Recall (Died): of the people who actually died within the threshold, the share the model flagged as "Died" at the 0.5 cutoff.
        # Unrounded here; the classification report below shows it rounded to 2 decimals.
        print(f"Recall (Died): {recall_score(self._Y_test, predictions)}")

        # 3. ROC curve
        fpr, tpr, thresholds = roc_curve(self._Y_test, probabilities)
        PlotROCCurve(fpr, tpr, title, auc_score, path=self._PlotPath(model_name, "roc"))

        # 4. Confusion matrix. Labels False / True (y = time < threshold, see _PrepareData)
        ConfusionMatrix(self._Y_test, predictions, f"{title} Confusion Matrix", ["Survived", "Died"], path=self._PlotPath(model_name, "confusion_matrix"))

        # 5. Classification report: precision, recall and F1 per class. Recall of "Died" shows how many deaths the 0.5 cutoff catches.
        print("Classification Report:")
        print(classification_report(self._Y_test, predictions, target_names=["Survived", "Died"]))

        # 6. NOTE (Dec 2026): The same measures at a cutoff tuned on the VALIDATION set, instead of 0.5.
        # Only ~13% of people die within 10 years, so few predicted risks reach 0.5 and the 0.5 cutoff misses most deaths (Recall (Died) ~0.26-0.34).
        # See _TuneCutoff. The C-Index / AUC and the ROC curve above don't change: they use no cutoff.
        cutoff = self._TuneCutoff(model)
        tuned_predictions = probabilities >= cutoff
        print(f"Accuracy at tuned cutoff {cutoff:.4f}: {accuracy_score(self._Y_test, tuned_predictions)}")
        print(f"Recall (Died) at tuned cutoff {cutoff:.4f}: {recall_score(self._Y_test, tuned_predictions)}")
        ConfusionMatrix(self._Y_test, tuned_predictions, f"{title} Confusion Matrix (cutoff {cutoff:.2f})", ["Survived", "Died"], path=self._PlotPath(model_name, "confusion_matrix_tuned"))
        print(f"Classification Report at tuned cutoff {cutoff:.4f}:")
        print(classification_report(self._Y_test, tuned_predictions, target_names=["Survived", "Died"]))

    def _TuneCutoff(self, model) -> float:
        """
        Tuning the cutoff on the validation set. That involes the following:
        1. Get validation probabilities: model.predict_proba(self._X_val)[:, 1].
        2. Find candidate cutoffs: roc_curve(self._Y_val, ...) returns every possible cutoff with its true-positive and false-positive rates.
        3. Pick one, using a rule you choose:
            i.  Youden's J: maximise recall minus false-alarm rate, a common neutral choice.
            ii. Target recall: the lowest-false-alarm cutoff that catches, say, 80% of deaths.
            iii.Best F1: balances precision and recall.
        4. Apply it to the test set: predict_proba(X_test)[:, 1] >= cutoff, instead of model.predict().        

        NOTE (Dec 2026): Choose the probability cutoff for "Died" on the VALIDATION set with Youden's J statistic, then use it unchanged on the test set.
        Youden's J = true-positive rate - false-positive rate = Recall (Died) - share of survivors wrongly flagged. Each point on the validation ROC curve is one
        possible cutoff; J picks the one furthest above the diagonal, i.e. the best balance between catching deaths and raising false alarms, weighting both equally.
        Why the validation set: choosing the cutoff on the test set's own ROC curve would make the test numbers optimistic. The validation set (~2,100 people,
        ~285 deaths) is large enough for a stable cutoff.
        Each model gets its own cutoff: the models' probabilities are on different scales (a decision tree has one value per leaf, a random forest averages votes,
        XGBoost minimises log-loss), so the same rule lands on a different number for each.
        Expect a cutoff well below 0.5: more deaths caught (higher Recall (Died)), more survivors flagged, and lower accuracy, possibly below the baseline.

        The SHAP plots don't change.

        Why: SHAP explains the model's predicted probability, before any cutoff is applied. A force plot that shows a predicted risk of 0.32 shows the same 0.32 and the same feature pushes whether the cutoff is 0.5 or 0.1453. The cutoff only decides what happens after that probability: whether it counts as "Died". SHAP plots never draw that line.
        What the tuning does affect: only the outputs that turn probabilities into yes/no predictions, all in _EvaluateTest:
            - New outputs at the tuned cutoff: accuracy, Recall (Died), the classification report, and the new ..._confusion_matrix_tuned.png.

        Unchanged:
        - The SHAP plots: force, summary, dependence and interaction.
        - The ROC curve and the C-Index / AUC: they cover every cutoff at once.
        - Everything at 0.5: accuracy, recall, the original confusion matrix and the report.        
        """
        fpr, tpr, thresholds = roc_curve(self._Y_val, model.predict_proba(self._X_val)[:, 1])
        best = numpy.argmax(tpr - fpr) # thresholds[0] is +inf (nobody flagged, J = 0), so it is never chosen unless the model is useless
        print(f"Tuned cutoff (Youden's J on the validation set): {thresholds[best]:.4f}, validation Recall (Died): {tpr[best]:.4f}, survivors flagged: {fpr[best]:.4f}, J: {tpr[best] - fpr[best]:.4f}")
        return float(thresholds[best])

    def _Evaluate(self, Y, probabilities):
        """
        Method used by the DecisionTree base class to score the model selection process.
        Evaluate the model's performance using the regular concordance index

        NOTE (Dec 2026): How the C-Index (concordance index) works.
        It measures how well the model ORDERS people by risk, not whether any single prediction is right.
        1. The model gives every person a predicted risk of death within the threshold, e.g. 0.62 or 0.08.
        2. Take every pair of one person who died and one who survived. With 285 deaths and 1,815 survivors that is 285 x 1,815 = ~517,000 pairs.
        3. A pair is concordant (correctly ordered) if the person who died got the HIGHER predicted risk, discordant if they got the lower one.
           A tie (both got the same risk) counts as half. Pairs where both people died, or both survived, are not used.
        4. C-Index = (concordant pairs + 0.5 x tied pairs) / all pairs used.
        So it is the probability that, for a randomly chosen person who died and one who survived, the model gives the higher risk to the one who died.

        What the values mean:
        - 1.0: perfect ordering. Every person who died was given a higher risk than every survivor.
        - 0.5: no better than a coin flip. The risks carry no information about who dies; a model that gives everyone the same risk scores exactly 0.5.
        - Below 0.5: worse than chance. The model ranks backwards (survivors get the higher risks); flipping its predictions would score 1 - C-Index.
        - Rough guide for medical risk models: 0.7-0.8 acceptable, 0.8-0.9 good, above 0.9 excellent. The models here score ~0.82-0.86 on the test set.
        - The C-Index uses no probability cutoff, so it says nothing about how many deaths a given cutoff catches (Recall (Died)); see _EvaluateTest.
          It also ignores how far apart the risks are: 0.51 vs 0.50 counts the same as 0.99 vs 0.01.
        - For this yes/no outcome it is the same number as the ROC AUC (roc_auc_score). Harrell's C-Index was designed for survival times with censoring;
          _PrepareData removes the censored people (alive but followed for less than the threshold), which is why the two agree here.
        Args:
            Y: Y_val
            probabilities: the predicted probabilities of the classes
        """
        return CIndex(Y, probabilities[:,1])

    def _Calibration(self, model, name, ax):
        """
        No-skill Brier score:
        It describes an imaginary "model" that ignores everything about a person (age, income, blood results) and gives every person the same prediction: the death rate itself, 13.6%.

        It's the best you can do with no information at all, which makes it the baseline: a real model is only useful if it beats it. Its Brier score works out like this:

        For the 285 people who died, the guess of 0.136 misses the actual outcome of 1 by 0.864. Squared, that's 0.746.
        For the 1,815 who survived, it misses the actual outcome of 0 by 0.136. Squared, that's 0.0185.
        The average over all 2,100 people is (285 × 0.746 + 1,815 × 0.0185) ÷ 2,100 ≈ 0.1173.

        It's computed as y.mean() * (1 - y.mean()), the shortcut for the same calculation.

        So "Better than no-skill" answers: how much smaller is each model's error than that know-nothing guess? The Random Forest's 0.0862 is 26.5% lower than 0.1173.        
        """
        p, y = model.predict_proba(self._X_test)[:, 1], self._Y_test
        print(f"{name}: mean predicted {p.mean():.3f} vs observed {y.mean():.3f}, "
            f"Brier {brier_score_loss(y, p):.4f} (no-skill {y.mean()*(1-y.mean()):.4f})")
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, "o-", label=name)

    def _prob_drop(self, age):
        return 1 - (numpy.exp(0.25 * age - 5) / (1 + numpy.exp(0.25 * age - 5)))

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Random Forest Risk Model')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()
    risk = TreeEnsembleEpidemiologyRiskModel("NHANESEpidemiologyDeathFactors", None, 10, 10) # name: SHAP plots are saved as output/NHANESEpidemiologyDeathFactors_<model>_<plot>.png
    risk.BuildDecisionTreeModel("models/DecisionTreeEpidemiologyRiskModel.pkl", args.retrain)
    risk.BuildRandomForestModel("models/RandomForestEpidemiologyRiskModel.pkl", args.retrain)
    risk.BuildXGBoost("models/XGBoostEpidemiologyRiskModel.pkl", args.retrain)
    risk.PlotCalibration()