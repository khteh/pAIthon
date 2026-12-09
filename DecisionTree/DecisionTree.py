import pickle, itertools, shap, numpy, pandas as pd
from utils.TermColour import bcolors
from utils.SHAPPlots import SHAPForcePlot, SHAPDependencePlot, SHAPSummaryPlot, ParallelSHAPValues, SHAPInteractionPlot
from abc import ABC
from tqdm import tqdm
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from xgboost import XGBClassifier, DMatrix
class DecisionTree(ABC):
    """
    A single decision tree has no tree count. It's grown in one fit() call, and its size is limited by settings you choose beforehand (max_depth, min_samples_leaf). There's nothing to stop early.
    A random forest: n_estimators is a setting you choose beforehand. The trees are independent and their votes are averaged, so adding more trees doesn't make the forest overfit; the score just levels off. 
                    More trees only costs time, so there's no reason to stop early. That's also why it never needed a validation set inside fit().
    Boosting (XGBoost, LightGBM, sklearn's gradient boosting): each tree corrects the previous ones. Too few trees underfit, and too many start to fit noise in the training data. 
                    So the number of trees acts like how long you train, and it's chosen during training by watching validation data.    
    """
    _model_path:str = None
    _X_train = None
    _X_val = None
    # NOTE: Treat _X_test / _Y_test as read-only after _PrepareData. Never re-sort or reindex them in place (e.g. to rank patients by risk):
    #       every metric on the test set (accuracy, ROC/AUC, confusion matrix) relies on their rows lining up. Re-sorting _X_test without _Y_test
    #       in _ExplainRandomForestPrediction once dropped the random forest's test AUC from ~0.95 to ~0.5. The _Explain*Prediction methods now
    #       sort local copies instead (X_test_risk, X_test_sorted, Y_test_sorted).
    _X_test = None
    _X_test_risk = None # Not used by the _Explain*Prediction methods any more; MedicalTreatmentTLearner and RandomForestMedicalTreatment still use it
    _Y_train = None
    _Y_val = None
    _Y_test = None
    _best_hyperparams = None
    _rf: RandomForestClassifier = None
    _xgb: XGBClassifier = None
    _shap = None
    # NOTE (Dec 2026): what label 1 (True) means, for plot titles and labels. The SHAP plots explain the model's output for this class:
    # the random forest's predicted probability of it, XGBoost's log-odds of it. Was shown as "(class 1)". Subclasses set their own.
    _positive_class: str = "class 1"
    # Names of the codes of categorical features, e.g. {"Sex": {1.0: "Male", 2.0: "Female"}}. The SHAP dependence plots colour by
    # these with a named legend, instead of a continuous colour bar with meaningless in-between values. Subclasses set their own.
    _category_labels: dict = {}
    # Feature names to use in the dependence plots' titles, legend titles and saved file names instead of the column name, e.g. {"Sex_M": "Gender"}.
    # For one-hot columns of a two-valued feature: a dependence plot coloured by Sex_M shows all patients, men and women, so
    # "Age vs Sex_M" / "..._Age_Sex_M.png" would wrongly suggest men only. Subclasses set their own.
    _plot_feature_names: dict = {}
    # Prefix of the file names the SHAP plots are saved under in output/: output/<_name>_<model>_<plot>.png. Passed to the subclass
    # constructors. Given: the plots are saved. None: they are not saved (nor shown: plt.show() is commented out in utils/SHAPPlots.py).
    _name: str = None

    def _PlotPath(self, model: str, plot: str):
        """
        File to save a plot to: output/<_name>_<model>_<plot>.png, e.g. output/NHANESEpidemiologyDeathFactors_RandomForest_dependence_Age_Sex.png.
        Spaces in feature names become underscores ("Poverty index" -> Poverty_index). None if no name was given: plots are then not saved.
        """
        return f"output/{self._name}_{model}_{plot}.png".replace(" ", "_") if self._name else None

    _MODEL_NAMES = {"RandomForestClassifier": "RandomForest", "XGBClassifier": "XGBoost", "DecisionTreeClassifier": "DecisionTree"}

    def _ModelName(self, model):
        """
        Short name of a model for plot file names, e.g. RandomForestClassifier -> RandomForest, as used by the SHAP plots. Other classes: their class name.
        """
        return self._MODEL_NAMES.get(type(model).__name__, type(model).__name__)

    def __init__(self, path:str):
        self._model_path = path

    def _LoadModel(self, model_path:str = None):
        if model_path:
            self._model_path = model_path
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            with open(self._model_path, 'rb') as file:
                return pickle.load(file)

    def _EnsembleGridSearch(self, model, X_train, Y_train, X_val, Y_val, hyperparams:dict, fixed_hyperparams:dict, model_path:str = None, early_stopping_cv_folds:int = 0):
        # NOTE (Dec 2026): Was _random_forest_grid_search. Renamed because both tree ensembles use it (RandomForestClassifier and XGBClassifier);
        # the single decision trees use _CVGridSearch.
        print(f"\n=== {self._EnsembleGridSearch.__name__} ===")
        # Define ranges for the chosen random forest hyperparameters 
        best_model, self._best_hyperparams = self._HoldoutGridSearch(model, X_train, Y_train, X_val, Y_val, hyperparams, fixed_hyperparams, early_stopping_cv_folds)
               
        # add fixed hyperparamters to best combination of variable hyperparameters
        # NOTE (Dec 2026): was self._best_hyperparams.update(fixed_hyperparams), which overwrote the n_estimators and early_stopping_rounds that
        # early_stopping_cv_folds actually used with the fixed values (1000 and 50). Values in _best_hyperparams now win.
        self._best_hyperparams = {**fixed_hyperparams, **self._best_hyperparams}
        if model_path:
            self._model_path = model_path
        if self._model_path:
            with open(self._model_path, 'wb') as f:
                pickle.dump(best_model, f)
            print(f"Model saved to {self._model_path}.")
        return best_model

    def _HoldoutGridSearch(self, model, X_train, Y_train, X_val, Y_val, hyperparams:dict, fixed_hyperparams:dict, early_stopping_cv_folds:int = 0):
        # NOTE (Dec 2026): Was _holdout_grid_search, renamed with _EnsembleGridSearch, which calls it.
        '''
        Conduct hyperparameter grid search on hold out validation set. Use holdout validation.
        Hyperparameters are input as a dictionary mapping each hyperparameter name to the
        range of values they should iterate over. Use the cindex function as your evaluation
        function.

        Input:
            clf: sklearn classifier
            X_train_hp (dataframe): dataframe for training set input variables
            y_train_hp (dataframe): dataframe for training set targets
            X_val_hp (dataframe): dataframe for validation set input variables
            y_val_hp (dataframe): dataframe for validation set targets
            hyperparams (dict): hyperparameter dictionary mapping hyperparameter
                                names to range of values for grid search
            fixed_hyperparams (dict): dictionary of fixed hyperparameters that
                                    are not included in the grid search
            early_stopping_cv_folds (int): only used when fixed_hyperparams has early_stopping_rounds (XGBoost).
                                    0 or 1: early stopping watches X_val/Y_val (the original behaviour).
                                    k >= 2: the number of trees is chosen by k-fold cross-validated early stopping on X_train only
                                    (see _CVEarlyStopping), and the final model is trained on all of X_train with that many trees and
                                    no early stopping. The grid candidates are ranked by their k-fold cross-validation score, not by X_val/Y_val,
                                    whose score is only printed. X_val/Y_val is then not used to choose anything.

        Output:
            best_estimator (sklearn classifier): fitted sklearn classifier with best performance on
                                                validation set
            best_hyperparams (dict): hyperparameter dictionary mapping hyperparameter
                                    names to values in best_estimator
        '''
        best_estimator = None
        best_hyperparams = {}
        
        # hold best running score
        best_score = 0.0

        # get list of param values
        lists = hyperparams.values()
        
        # get all param combinations
        param_combinations = list(itertools.product(*lists))
        total_param_combinations = len(param_combinations)

        # iterate through param combinations
        for i, params in enumerate(tqdm(param_combinations), 1):
            # fill param dict with params
            param_dict = {}
            for param_index, param_name in enumerate(hyperparams):
                param_dict[param_name] = params[param_index]

            # create estimator with specified params
            estimator = model(**param_dict, **fixed_hyperparams)

            # fit estimator
            cv_score = None
            # What differs is around that rule:
            #	                            elif branch (epidemiology)	                            if branch, _CVEarlyStopping (heart disease)
            # Data early stopping watches	X_val	                                                Each fold's held-out part of X_train
            # How many early-stopped runs	1	                                                    5, one per fold
            # Tree count used	            That run's best_iteration + 1	                        Average of the 5 folds' counts
            # Final model	                The early-stopped model itself, spare trees included	Retrained on all of X_train with exactly that many trees, no early stopping, so no spare trees and no best_iteration
            # Candidate ranking	            Validation score	                                    Average of the 5 fold scores from _Evaluate            
            if "early_stopping_rounds" in fixed_hyperparams and early_stopping_cv_folds > 1:
                # NOTE (Dec 2026): With a small validation set (Heart Disease: ~92 patients) the round at which the validation score peaks is noisy, so early stopping
                # on X_val picks a noisy number of trees. Choose it from k folds of the larger training set instead. See _CVEarlyStopping.
                # Runs when fixed settings include early_stopping_rounds and early_stopping_cv_folds > 1
                # Used by Heart disease XGBoost only. It's the only call that passes early_stopping_cv_folds=5.
                n_trees, cv_score = self._CVEarlyStopping(model, param_dict, fixed_hyperparams, X_train, Y_train, early_stopping_cv_folds)
                estimator = model(**param_dict, **{**fixed_hyperparams, "n_estimators": n_trees, "early_stopping_rounds": None})
                estimator.fit(X_train, Y_train)
                param_dict = {**param_dict, "n_estimators": n_trees, "early_stopping_rounds": None} # Record what was actually used
            elif "early_stopping_rounds" in fixed_hyperparams:
                # NOTE (Dec 2026): verbose=False. XGBoost's fit() defaults to verbose=True, which printed one "[459]	validation_0-logloss:0.26607" line per tree for
                # every grid candidate (thousands of lines). Print one summary line per candidate instead. Use verbose=50 to log every 50th tree when debugging.
                # Runs when fixed settings include early_stopping_rounds. Used by Epidemiology XGBoost.
                # eval_set: the data XGBoost scores (log-loss) after adding each tree. Early stopping watches the score on the last dataset in this list.
                # Training stops once early_stopping_rounds trees in a row have been added without that score beating its best value so far,
                # e.g. with early_stopping_rounds=20: best score at tree 40, no better score at trees 41-60 -> stop after tree 60.
                # best_iteration (here 39, counted from 0) records the best tree; predictions use trees 0..best_iteration only.
                # Without eval_set, XGBoost raises "Must have at least 1 validation dataset for early stopping."
                estimator.fit(X_train, Y_train, eval_set = [(X_val, Y_val)], verbose=False)
                print(f"Early stopping: {estimator.best_iteration + 1} trees, best validation {next(iter(estimator.evals_result()['validation_0']))}: {estimator.best_score:.5f}")
            else:
                # Models without early stopping (RandomForestClassifier, DecisionTreeClassifier): fit() takes only the training data.
                # They have no eval_set or verbose parameters; scikit-learn's fit() would raise a TypeError for them.
                estimator.fit(X_train, Y_train)
            
            # get predictions on validation set
            preds = estimator.predict_proba(X_val)
            #print(f"prediction: shape: {preds.shape} {preds}") # Matches with self._rf.classes_: [probablity of NOT dying within 10 years, probablity of dying within 10 years]
            # compute cindex for predictions
            estimator_score = self._Evaluate(Y_val, preds)

            print(f'[{i}/{total_param_combinations}] {param_dict}')
            print(f'Val score: {estimator_score}\n')
            if cv_score is not None:
                # NOTE (Dec 2026): Rank the candidates by the k-fold cross-validation score on the training set (all of X_train is scored, once each) instead of the
                # small validation set. With ~92 validation patients, accuracy moves in steps of ~1.1% and comparing 100 candidates on it mostly picks the luckiest one.
                print(f'{early_stopping_cv_folds}-fold CV score (used to rank the candidates): {cv_score}\n')
                estimator_score = cv_score

            # if new high score, update high score, best estimator
            # and best params 
            if estimator_score >= best_score:
                    best_score = estimator_score
                    best_estimator = estimator
                    best_hyperparams = param_dict

        # add fixed hyperparamters to best combination of variable hyperparameters
        best_hyperparams = {**fixed_hyperparams, **best_hyperparams} # NOTE (Dec 2026): was best_hyperparams.update(fixed_hyperparams); see _EnsembleGridSearch
        return best_estimator, best_hyperparams

    def _CVGridSearch(self, model, X_train, Y_train, hyperparams:dict, fixed_hyperparams:dict, scoring:str, folds:int = 5, model_path:str = None):
        """
        NOTE (Dec 2026): k-fold cross-validated grid search on the TRAINING set (scikit-learn's GridSearchCV), used for the single decision trees.
        Every combination of hyperparams is trained on k-1 stratified folds and scored on the remaining fold, k times; combinations are ranked by the
        mean score and the best one is retrained on all of X_train (refit=True). The validation and test sets are not used to choose anything.
        Why not _EnsembleGridSearch (the validation-set search the ensembles use): with a small validation set the winner can be whichever tree
        happens to suit those few patients. For Heart Disease (~92 validation patients) it picked a one-split tree with a much lower test AUC.
        Ties: GridSearchCV keeps the FIRST combination among equal mean scores. It loops over the hyperparameter names in alphabetical order, with the
        last name varying fastest, so list each hyperparameter's values from the simplest tree to the most complex to break ties towards the simpler tree.
        Args:
            model: the estimator class, e.g. DecisionTreeClassifier
            hyperparams (dict): hyperparameter name -> list of values to try
            fixed_hyperparams (dict): hyperparameters used for every combination, e.g. random_state
            scoring (str): a scikit-learn scorer name, e.g. "accuracy", "roc_auc"
            folds (int): number of cross-validation folds
            model_path (str): if set, the best model is pickled there, like _EnsembleGridSearch
        Returns:
            the best model, retrained on all of X_train. self._best_hyperparams holds its hyperparameters.
        """
        grid = GridSearchCV(model(**fixed_hyperparams), hyperparams, scoring=scoring,
                            cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=fixed_hyperparams.get("random_state")),
                            n_jobs=-1) # n_jobs=-1: combinations run in parallel on all CPU cores
        grid.fit(X_train, Y_train)
        best = grid.best_index_
        self._best_hyperparams = {**fixed_hyperparams, **grid.best_params_}
        print(f"{folds}-fold CV {scoring}: {grid.cv_results_['mean_test_score'][best]:.4f} +/- {grid.cv_results_['std_test_score'][best]:.4f} ({len(grid.cv_results_['params'])} combinations)")
        if model_path:
            self._model_path = model_path
        if self._model_path:
            with open(self._model_path, 'wb') as f:
                pickle.dump(grid.best_estimator_, f)
            print(f"Model saved to {self._model_path}.")
        return grid.best_estimator_

    def _CVEarlyStopping(self, model, param_dict:dict, fixed_hyperparams:dict, X_train, Y_train, folds:int) -> tuple[int, float]:
        """
        NOTE (Dec 2026): k-fold cross-validated early stopping, used by _HoldoutGridSearch when early_stopping_cv_folds >= 2.
        Split the TRAINING set into k stratified folds. For each fold, train on the other k-1 folds and early-stop on this fold, which gives that fold's best number
        of trees (best_iteration + 1) and that fold's score from self._Evaluate() on its held-out part. Return the average number of trees and the average score over the k folds. This is what xgboost.cv() does, written with XGBClassifier so the scikit-learn style
        hyperparameter names (n_estimators, random_state, ...) and the pandas categorical columns work unchanged.
        The fold models are thrown away. The validation and test sets are not touched.
        Each fold's score is measured on the same held-out part that its early stopping watched, so it is slightly optimistic. Every candidate gets the same treatment,
        so the scores are still fair for ranking the candidates against each other, but they are not an unbiased estimate of performance; use the test set for that.
        Each fold model trains on (k-1)/k of X_train while the final model trains on all of it; the average is used as is, which may be slightly fewer trees than optimal.

        This is xgboost.cv equivalent and here are why this custom fuction is used instead:
        1. Parameter names: it uses XGBoost's own names, so your settings would need translating (n_estimators → num_boost_round, random_state → seed, learning_rate → eta).
        2. Data format: it needs your data as a DMatrix, with enable_categorical=True for the categorical columns.
        3. Metrics: it reports XGBoost metrics like log-loss and error, not your _Evaluate accuracy. The candidate ranking you just asked for would then need a custom metric function.
        So, this method is defined for convenience, not correctness. xgboost.cv could do the job with extra glue code.
        The two approaches also differ slightly in behaviour:
        1. When the folds stop: xgboost.cv stops all 5 folds together, when their average score stops improving, giving one shared tree count. 
           _CVEarlyStopping stops each fold on its own and averages the 5 counts.
        2. What you get back: xgboost.cv returns a table of scores per round, not the trained fold models. Scoring each fold with your _Evaluate for the candidate ranking would need extra work, 
           whereas _CVEarlyStopping has the fold models in hand and scores them directly.        
        """
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=fixed_hyperparams.get("random_state"))
        rows = lambda data, index: data.iloc[index] if hasattr(data, "iloc") else data[index]
        n_trees, scores = [], []
        for fold_train, fold_val in splitter.split(X_train, Y_train):
            fold_model = model(**param_dict, **fixed_hyperparams)
            fold_model.fit(rows(X_train, fold_train), rows(Y_train, fold_train), eval_set=[(rows(X_train, fold_val), rows(Y_train, fold_val))], verbose=False)
            n_trees.append(fold_model.best_iteration + 1)
            scores.append(self._Evaluate(rows(Y_train, fold_val), fold_model.predict_proba(rows(X_train, fold_val)))) # predict_proba() uses only the best_iteration trees
        print(f"{folds}-fold early stopping number of trees: {n_trees} -> {int(round(numpy.mean(n_trees)))}, scores: {numpy.round(scores, 4).tolist()} -> {numpy.mean(scores):.4f}")
        return max(1, int(round(numpy.mean(n_trees)))), float(numpy.mean(scores))

    def _Evaluate(self, predictions):
        pass

    def _ExplainXGBoostPrediction(self, dependencies):
        """
        You choose to apply **SHAP (SHapley Additive exPlanations)**, a cutting edge method that explains predictions made by black-box machine learning models (i.e. models which are too complex to be understandable by humans as is).
        Given a prediction made by a machine learning model, SHAP values explain the prediction by quantifying the additive importance of each feature to the prediction. SHAP values have their roots in cooperative game theory, where Shapley values are used to quantify the contribution of each player to the game.
        Although it is computationally expensive to compute SHAP values for general black-box models, in the case of trees and forests there exists a fast polynomial-time algorithm. For more details, see the [TreeShap paper](https://arxiv.org/pdf/1802.03888.pdf).
        Use the [shap library](https://github.com/slundberg/shap) to do this for our random forest model.

        How to read this chart:
        - The red sections on the left are features which push the model towards the final prediction in the positive direction (i.e. a higher Age increases the predicted risk).
        - The blue sections on the right are features that push the model towards the final prediction in the negative direction (if an increase in a feature leads to a lower risk, it will be shown in blue).
        - Note that the exact output of your chart will differ depending on the hyper-parameters that you choose for your model.

        log-odss:
        - What it is: log-odds is another way of writing a probability. 50% is 0, below 50% is negative, above 50% is positive. Our 13% average risk is about −1.9.
        - Which models use it: XGBoost builds its prediction by adding up the outputs of many trees. A running sum can go anywhere, so it is kept on the log-odds scale and turned into a probability at the end. 
                               The Decision Tree and Random Forest work in probabilities directly: a leaf holds a death rate, and the forest averages those rates.
        - How to read it: 13% average sits at about −1.9; and every +0.7 roughly doubles a person's odds. So when age pushes an 80-year-old up by +2.5, that alone takes them from 13% to roughly 65%, if nothing else changed.
        """
        print(f"\n=== {self._ExplainXGBoostPrediction.__name__} ===")
        # features: ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak', 'Sex_F', 'Sex_M', 'ChestPainType_ASY', 'ChestPainType_ATA', 'ChestPainType_NAP', 'ChestPainType_TA', 'RestingECG_LVH', 'RestingECG_Normal', 'RestingECG_ST', 'ExerciseAngina_N', 'ExerciseAngina_Y', 'ST_Slope_Down', 'ST_Slope_Flat', 'ST_Slope_Up']
        if self._xgb is None:
            raise Exception(f"Invalid XGBClassifier!")
        i = 0       
        # Work on local copies of the test set sorted by THIS model's predicted risk (highest first), so that:
        # - self._X_test / self._Y_test keep the order _PrepareData created. Every later step (accuracy, ROC/AUC, confusion matrix) uses them,
        #   and re-sorting the features without the labels earlier made those metrics compare each prediction with another patient's label.
        # - each model explains its own highest-risk patient, instead of reusing a ranking cached by whichever model ran first.
        X_test_risk = self._X_test.copy(deep=True)
        X_test_risk.loc[:, 'risk'] = self._xgb.predict_proba(self._X_test)[:, 1]
        X_test_risk = X_test_risk.sort_values(by='risk', ascending=False) # Sort by risk descending
        X_test_sorted = self._X_test.reindex(X_test_risk.index) # Features in descending order of risk
        Y_test_sorted = self._Y_test.reindex(X_test_risk.index) # Labels in the same order as X_test_sorted
        print(f"X_test: {type(X_test_sorted)} {X_test_sorted.shape}") # X_test: <class 'pandas.core.frame.DataFrame'> (92, 20)
        print(f"X_test_risk.index[{i}]: {X_test_risk.index[i]}, risk: {X_test_risk['risk'].iloc[i]:.4f}, true label: {Y_test_sorted.iloc[i]}")
        print(f"_X_test_risk:\n{X_test_risk.head()}")
        # prediction = self._xgb.predict_proba(X_test_sorted)
        # print(f"prediction: {prediction.shape}") # (92, 2)
        # https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
        # https://github.com/shap/shap/issues/4225
        # https://github.com/shap/shap/pull/4254
        # X: A matrix of samples (# samples x # features) on which to explain the model’s output.
        # Avoid pandas Series which will have the original DF columns as its index and the values of that specific row as its data. 
        # The "name" column is actually the name attribute of the resulting Series, which automatically gets assigned the index label used to retrieve the row.
        # https://github.com/shap/shap/issues/4214
        # https://github.com/shap/shap/issues/4224
        #X = X_test_sorted.loc[X_test_risk.index[i], :].to_numpy() # ValueError: data did not contain feature names, but the following fields are expected: 
        #X = X[numpy.newaxis, ...] # Add axis-0 as samples  # This also works
        X = X_test_sorted.loc[[X_test_risk.index[i]], :] # Slice out a single row X, which corresponds to the highest-risk patient (since i=0). Note: Need to maintain the pandas DataFrame dtype
        X = pd.concat([X], keys=['#samples']) # Add axis-0 as samples

        Y = Y_test_sorted.loc[X_test_risk.index[i]]
        Y = Y[numpy.newaxis, ...] # Add axis-0 as samples # This also works
        # enable_categorical:
        # If you pass a DataFrame (like Pandas, Polars, or cuDF) that contains columns explicitly typed as category, XGBoost will raise a ValueError. To use these columns without manual encoding, you must set the parameter to True.
        # When set to False, you are responsible for converting categorical data into numeric formats (such as one-hot encoding or label encoding) before passing the data into the DMatrix.
        dmatrix = DMatrix(data=X, label=Y, enable_categorical=True) # This also works.
        dmatrix = DMatrix(data=X, enable_categorical=True) # (#samples, #features) This also works
        # NOTE (Dec 2026): The model is trained with early_stopping_rounds, so the booster keeps ALL the trees it built (best_iteration + early_stopping_rounds + 1)
        # but the model predicts with only the first best_iteration + 1 of them. A raw get_booster().predict() uses all trees, while shap.TreeExplainer explains the
        # best_iteration model, so the additivity assertion below failed (e.g. all 22 trees: -5.7452 vs SHAP sum + expected_value: -4.6625 = the best-iteration margin).
        # This is NOT shap PR #4499 (expected_value is already corrected by the time the assertion runs, because shap_values() is called first).
        # Restrict the margin to the trees the model actually uses. best_iteration raises AttributeError when the model was trained without early stopping -> use all trees.
        best_iteration = getattr(self._xgb, "best_iteration", None)
        iteration_range = (0, best_iteration + 1) if best_iteration is not None else (0, 0) # (0, 0) = all trees
        raw_margin = self._xgb.get_booster().predict(dmatrix, output_margin=True, iteration_range=iteration_range) # shape (1,) — one log-odds scalar per sample
        print(f"raw_margin: {raw_margin.shape} {raw_margin}")
        print(f"dmatrix: ({dmatrix.num_row()}, {dmatrix.num_col()})") # (1, 20) calculate the SHAP values for that single highest-risk patient X
        # https://github.com/shap/shap/issues/4414
        # https://github.com/shap/shap/issues/4495
        print(f"before shap_values(): {self._shap.expected_value}")
        shap_values = self._shap.shap_values(dmatrix) # This also works
        print(f"after shap_values() : {self._shap.expected_value}")
        #shap_values = self._shap.shap_values(X)  # This also works. X must be a Dataframe which has proper dtype info.
        shap_value = shap_values[0]
        print(f"shap_values: {shap_values.shape}, {shap_values}") # shap_values: (1, 20)
        print(f"shap_value: {shap_value.shape}, {shap_value}") # shap_value: (20,)
        print(f"expected_value: {self._shap.expected_value.shape}, {self._shap.expected_value}") # expected_value: scalar. It's calculated during shap.TreeExplainer(model) initialization from the model's internal structure
        # https://github.com/shap/shap/issues/4414
        # NOTE (Dec 2026): atol=1e-4 because both sides are float32 sums over many trees; with ~200 trees the rounding error reaches ~1e-5, above numpy's default tolerance.
        assert numpy.allclose(shap_values[i, :].sum() + self._shap.expected_value, raw_margin[i], atol=1e-4), f"{bcolors.FAIL}{shap_values[i, :].sum()} + {self._shap.expected_value} = {shap_values[i, :].sum() + self._shap.expected_value} != {raw_margin[i]}{bcolors.DEFAULT}"
        # shap.plots.force(base_value, shap_values=None, features=None, feature_names=None, out_names=None, link='identity', plot_cmap='RdBu', matplotlib=False, show=True, figsize=(20, 3), ordering_keys=None, ordering_keys_time_format=None, text_rotation=0, contribution_threshold=0.05)
        print(f"\nForce Plot shap_values: {shap_values.shape}, {shap_values}") # (92, 20)
        SHAPForcePlot(self._shap.expected_value, shap_value, X_test_sorted.columns, f"Highest-Risk Test Sample (XGBoost)", path=self._PlotPath("XGBoost", "force"))
        test_data_dm = DMatrix(data = X_test_sorted, label = Y_test_sorted, enable_categorical=True)
        shap_values = self._shap.shap_values(test_data_dm) # shap_values: (92, 20)
        raw_margin = self._xgb.get_booster().predict(test_data_dm, output_margin=True, iteration_range=iteration_range) # shape (92,) — one log-odds scalar per sample. NOTE (Dec 2026): Same best_iteration trees as above.
        print(f"raw_margin: {raw_margin.shape}")
        print(f"shap_values: {shap_values.shape}, {shap_values}") # shap_values: (92, 20)
        assert numpy.allclose(shap_values[i, :].sum() + self._shap.expected_value, raw_margin[i], atol=1e-4), f"{bcolors.FAIL}{shap_values[i, :].sum()} + {self._shap.expected_value} = {shap_values[i, :].sum() + self._shap.expected_value} != {raw_margin[i]}{bcolors.DEFAULT}"
        print(f"\nSummary Plot shap_values: {shap_values.shape}, {shap_values}") # (92, 20)
        SHAPSummaryPlot(shap_values, X_test_sorted, f"log-odds of {self._positive_class} (XGBoost)", path=self._PlotPath("XGBoost", "summary"))
        if dependencies is not None and len(dependencies) > 0:
            for dep in dependencies:
                print(f"dependence_plot: {dep[0]} {dep[1]}")
                SHAPDependencePlot(dep[0], shap_values, X_test_sorted, f"{self._plot_feature_names.get(dep[0], dep[0])} vs {self._plot_feature_names.get(dep[1], dep[1])} (XGBoost)", interaction_index=dep[1],
                                   ylabel=f"SHAP value for {dep[0]} (change in log-odds of {self._positive_class})", interaction_labels=self._category_labels.get(dep[1]), interaction_name=self._plot_feature_names.get(dep[1]),
                                   path=self._PlotPath("XGBoost", f"dependence_{self._plot_feature_names.get(dep[0], dep[0])}_{self._plot_feature_names.get(dep[1], dep[1])}"))
        # NOTE (Dec 2026): was self._shap.shap_interaction_values(X_test_sorted), whose result was never used, on all 992 test patients:
        # very slow (a features x features matrix per patient). Now computed for a random sample of 100 patients, and plotted.
        # XGBoost's interaction values are in log-odds, like its SHAP values above.
        SHAPInteractionPlot(self._shap, X_test_sorted, f"SHAP interaction values: log-odds of {self._positive_class} (XGBoost)", path=self._PlotPath("XGBoost", "interaction"))

    def _ExplainSKLearnTreePrediction(self, dependencies, model, model_name:str, display_name:str):
        """
        You choose to apply **SHAP (SHapley Additive exPlanations)**, a cutting edge method that explains predictions made by black-box machine learning models (i.e. models which are too complex to be understandable by humans as is).
        Given a prediction made by a machine learning model, SHAP values explain the prediction by quantifying the additive importance of each feature to the prediction. SHAP values have their roots in cooperative game theory, where Shapley values are used to quantify the contribution of each player to the game.
        Although it is computationally expensive to compute SHAP values for general black-box models, in the case of trees and forests there exists a fast polynomial-time algorithm. For more details, see the [TreeShap paper](https://arxiv.org/pdf/1802.03888.pdf).
        Use the [shap library](https://github.com/slundberg/shap) to do this for our random forest model.

        NOTE (Dec 2026): Was _ExplainRandomForestPrediction, hard-wired to self._rf. Now explains any scikit-learn tree model whose SHAP values are
        probabilities per class, i.e. RandomForestClassifier and DecisionTreeClassifier. self._shap must be a shap.TreeExplainer of `model`.
        model_name: used in the file names, output/<name>_<model_name>_<plot>.png, e.g. "RandomForest", "DecisionTree".
        display_name: used in the plot titles, e.g. "Random Forest", "Decision Tree".
        For a single decision tree, expect: SHAP values of exactly 0 for features the tree never splits on (the summary plot shows few features),
        step-shaped dependence plots (the tree splits each feature at a few cutoffs), and many patients sharing the same risk (one per leaf),
        so the "highest-risk" patient in the force plot is one of several tied patients.

        How to read this chart:
        - The red sections on the left are features which push the model towards the final prediction in the positive direction (i.e. a higher Age increases the predicted risk).
        - The blue sections on the right are features that push the model towards the final prediction in the negative direction (if an increase in a feature leads to a lower risk, it will be shown in blue).
        - Note that the exact output of your chart will differ depending on the hyper-parameters that you choose for your model.
        """
        print(f"\n=== {self._ExplainSKLearnTreePrediction.__name__} {display_name} ===")
        # features: ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak', 'Sex_F', 'Sex_M', 'ChestPainType_ASY', 'ChestPainType_ATA', 'ChestPainType_NAP', 'ChestPainType_TA', 'RestingECG_LVH', 'RestingECG_Normal', 'RestingECG_ST', 'ExerciseAngina_N', 'ExerciseAngina_Y', 'ST_Slope_Down', 'ST_Slope_Flat', 'ST_Slope_Up']
        if model is None:
            raise Exception(f"Invalid {display_name} model!")
        i = 0
        # Work on local copies of the test set sorted by THIS model's predicted risk (highest first), so that:
        # - self._X_test / self._Y_test keep the order _PrepareData created. Every later step (accuracy, ROC/AUC, confusion matrix) uses them,
        #   and re-sorting the features without the labels earlier made those metrics compare each prediction with another patient's label.
        # - each model explains its own highest-risk patient, instead of reusing a ranking cached by whichever model ran first.
        X_test_risk = self._X_test.copy(deep=True)
        X_test_risk.loc[:, 'risk'] = model.predict_proba(self._X_test)[:, 1]
        X_test_risk = X_test_risk.sort_values(by='risk', ascending=False) # Sort by risk descending
        X_test_sorted = self._X_test.reindex(X_test_risk.index) # Features in descending order of risk
        Y_test_sorted = self._Y_test.reindex(X_test_risk.index) # Labels in the same order as X_test_sorted
        print(f"X_test: {type(X_test_sorted)} {X_test_sorted.shape}") # X_test: <class 'pandas.core.frame.DataFrame'> (92, 20)
        print(f"X_test_risk.index[{i}]: {X_test_risk.index[i]}, risk: {X_test_risk['risk'].iloc[i]:.4f}, true label: {Y_test_sorted.iloc[i]}")
        print(f"_X_test_risk:\n{X_test_risk.head()}")
        #self._shap = shap.TreeExplainer(self._rf)
        # https://github.com/shap/shap/issues/4224
        X = X_test_sorted.loc[[X_test_risk.index[i]], :] # Slice out a single row X, which corresponds to the highest-risk patient (since i=0). Note: Need to maintain the pandas DataFrame dtype
        X = pd.concat([X], keys=['#samples']) # Add axis-0 as samples

        Y = Y_test_sorted.loc[X_test_risk.index[i]]
        Y = Y[numpy.newaxis, ...] # Add axis-0 as samples
        print(f"X: {type(X)}, {X.shape}\n{X}") # (20,)
        print(f"Y: {type(Y)}, {Y.shape}\n{Y}") # 1 scalar value
        print(f"index: {X_test_risk.index[i]}") # index: 414, X: (20,), Y: ()

        prediction = model.predict_proba(X_test_sorted)
        print(f"prediction: {prediction.shape}") # (92, 2)
        # https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
        # https://github.com/shap/shap/issues/4225
        # https://github.com/shap/shap/pull/4254
        # X: A matrix of samples (# samples x # features) on which to explain the model’s output.
        shap_values = self._shap.shap_values(X) # calculate the SHAP values for that single highest-risk patient X
        shap_value = shap_values[:,:,1]
        print(f"shap_values: {shap_values.shape}, {shap_values}") # shap_values: (1, 20, 2)
        print(f"shap_value: {shap_value.shape}, {shap_value}") # shap_value: (1, 20)
        print(f"expected_value: {self._shap.expected_value.shape}, {self._shap.expected_value}") # expected_value: (2,)
        assert numpy.isclose(shap_values[i, :, 0].sum() + self._shap.expected_value[0], prediction[i, 0]), f"{bcolors.FAIL}{shap_values[i, :, 0].sum()} + {self._shap.expected_value[0]} = {shap_values[i, :, 0].sum() + self._shap.expected_value[0]} != {prediction[i, 0]}{bcolors.DEFAULT}"
        assert numpy.isclose(shap_values[i, :, 1].sum() + self._shap.expected_value[1], prediction[i, 1]), f"{bcolors.FAIL}{shap_values[i, :, 1].sum()} + {self._shap.expected_value[1]} = {shap_values[i, :, 1].sum() + self._shap.expected_value[1]} != {prediction[i, 1]}{bcolors.DEFAULT}"
        print(f"\nForce Plot shap_values: {shap_values.shape}, {shap_values}") # (92, 20)
        SHAPForcePlot(self._shap.expected_value[1], shap_value, X_test_sorted.columns, f"Highest-Risk Test Sample ({display_name})", path=self._PlotPath(model_name, "force"))
        # class 0 SHAP values
        # explainer.expected_value[0] = class 0 base rate
        # prediction[i, 0]  # class 0 probability for sample i
        # Computed once for both classes: shape (n_samples, n_features, 2). (Was computed twice, once per class: ~1.5 minutes each here.)
        all_shap_values = ParallelSHAPValues(self._shap, X_test_sorted) # split across all CPU cores: see utils/SHAPPlots.py
        shap_values = all_shap_values[:,:,0] # class 0 SHAP values: (92, 20)
        print(f"\nClass-0 shap_values: {shap_values.shape}, {shap_values}") # shap_values: (92, 20)
        print(f"Class-0 expected_value: {self._shap.expected_value.shape}, {self._shap.expected_value}") # expected_value: (2,)
        assert numpy.isclose(shap_values[i, :].sum() + self._shap.expected_value[0], prediction[i, 0]), f"{bcolors.FAIL}{shap_values[i, :].sum()} + {self._shap.expected_value[0]} = {shap_values[i, :].sum() + self._shap.expected_value[0]} != {prediction[i, 0]}{bcolors.DEFAULT}"

        # class 1 SHAP values
        # explainer.expected_value[1] = class 1 base rate
        # prediction[i, 1]  # class 1 probability for sample i
        shap_values = all_shap_values[:,:,1] # class 1 SHAP values: (92, 20)
        print(f"\nClass-1 shap_values: {shap_values.shape}, {shap_values}") # shap_values: (92, 20)
        print(f"Class-1 expected_value: {self._shap.expected_value.shape}, {self._shap.expected_value}") # expected_value: (2,)
        assert numpy.isclose(shap_values[i, :].sum() + self._shap.expected_value[1], prediction[i, 1]), f"{bcolors.FAIL}{shap_values[i, :].sum()} + {self._shap.expected_value[1]} = {shap_values[i, :].sum() + self._shap.expected_value[1]} != {prediction[i, 1]}{bcolors.DEFAULT}"
        print(f"\nSummary Plot shap_values: {shap_values.shape}, {shap_values}") # (92, 20)
        SHAPSummaryPlot(shap_values, X_test_sorted, f"Probability of {self._positive_class} ({display_name})", path=self._PlotPath(model_name, "summary"))
        if dependencies is not None and len(dependencies) > 0:
            for dep in dependencies:
                print(f"dependence_plot: {dep[0]} {dep[1]}")
                # shap_values are those of class 1 (_positive_class): each point's contribution of dep[0] to the predicted probability of it
                SHAPDependencePlot(dep[0], shap_values, X_test_sorted, f"{self._plot_feature_names.get(dep[0], dep[0])} vs {self._plot_feature_names.get(dep[1], dep[1])} ({display_name})", interaction_index=dep[1],
                                   ylabel=f"SHAP value for {dep[0]} (change in probability of {self._positive_class})", interaction_labels=self._category_labels.get(dep[1]), interaction_name=self._plot_feature_names.get(dep[1]),
                                   path=self._PlotPath(model_name, f"dependence_{self._plot_feature_names.get(dep[0], dep[0])}_{self._plot_feature_names.get(dep[1], dep[1])}"))
        # NOTE (Dec 2026): was self._shap.shap_interaction_values(X_test_sorted), whose result was never used, on all 992 test patients:
        # ~2.5 s per patient, ~40 minutes, so the run looked hung. Now computed for a random sample of 100 patients, split across the CPU cores,
        # and plotted. class_index=1: the positive class (_positive_class), like the other random forest plots.
        SHAPInteractionPlot(self._shap, X_test_sorted, f"SHAP interaction values: probability of {self._positive_class} ({display_name})", class_index=1, path=self._PlotPath(model_name, "interaction"))
