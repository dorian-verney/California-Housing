# src/model_selection/model_selector.py
from typing import Dict, Optional, List, Union, Callable, Any
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.model_selection import (
    cross_validate, StratifiedKFold, KFold, GridSearchCV, RandomizedSearchCV
)

import json

from model_selection.tuning_strat import TuningStrategy


class Model:
    def __init__(self, name: str, 
                 preprocessing_pipeline: Union[Pipeline, ColumnTransformer],
                 estimator: Any, 
                 tuning_type: TuningStrategy,
                 search_params: Optional[dict] = None):
        self.name = name
        self.preprocessing_pipeline = preprocessing_pipeline
        self.estimator = estimator
        self.tuning_type = tuning_type 
        self.search_params = search_params or {}

    def get_name(self):
        return self.name

    def get_estimator(self):
        return self.estimator

    def get_tuning_type(self):
        return self.tuning_type

    def get_search_params(self):
        return self.search_params

    def add_attribute(self, name: str, value: Any):
        setattr(self, name, value)

    def get_attribute(self, name: str):
        return getattr(self, name, None)

class Models:
    """
    Registration & utilities
    """
    def __init__(self) -> None:
        self.models: Dict[str, Model] = {}  # name -> dict(estimator, param_grid, search_params)

    def add_model(self, model: Model):
        """
        Register a model 
        """
        if model.get_name() in self.models:
            raise ValueError(f"Model name '{model.get_name()}' already registered.")
        self.models[model.get_name()] = model
    
    def remove_model(self, name: str):
        self.models.pop(name, None)

    def get_model(self, name: str):
        return self.models[name]

    def get_models(self):
        return self.models


class ModelSelector:
    """
    Class to register models, optionally tune them, compare with cross-validation,
    and provide diagnostics and ranking.
    
    Key ideas:
      - Keep models as estimators or pipelines 
      - If param_grid is provided, tuning is done via GridSearchCV or RandomizedSearchCV.
      - Comparison uses cross_validate on the tuned (or raw) estimator with return_train_score=True.
      - Results are stored in a pandas.DataFrame for analysis.
    """
    def __init__(self,
                 models: Models = None,
                 scoring: Union[str, List[str], Dict[str, Callable]] = "neg_root_mean_squared_error",
                 cv: Union[int, KFold, StratifiedKFold] = 5,
                 n_jobs: int = -1):
        """
        Args:
            scoring: scoring string or list/dict of scoring used by sklearn.
            cv: cross-validation strategy (int or cv splitter).
            n_jobs: parallel jobs for CV and grid search.
            refit_metric: metric name to choose best_model when tuning (if scoring is dict/list).
            random_state: for randomized search reproducibility.
        """
        
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        
        # internal registries
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

        self.models = models
        self.results: pd.DataFrame = self.initialize_df_results()
        self.best_model_name: Optional[str] = None

        self.logger = self.initialize_logger()
    
    def set_data(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    # ---------------------------
    # Internal tuning
    # ---------------------------
    def tune_model(self, model: Model, X_train=None, y_train=None):
        if X_train is None or y_train is None:
            X_train = self.X_train
            y_train = self.y_train

        if self.X_train is None or self.y_train is None:
            raise ValueError("Training data not set. Call set_data() first.")
                
        estimator = model.get_estimator()
        search_params = model.get_search_params()
        tuning_type = model.get_tuning_type()

        if tuning_type is None or search_params is None:
            # no tuning
            return clone(estimator)

        search_obj = tuning_type.tune(
            estimator,
            search_params,
            X_train, y_train,
        )
        # Store results in the model object
        model.add_attribute("best_estimator", search_obj.best_estimator_)
        model.add_attribute("search_object", search_obj)

        # self.logger.info(f"Model {model.get_name()} tuned successfully")
        return search_obj

    # ---------------------------
    # Evaluation
    # ---------------------------
    def evaluate(self, models: Optional[List[str]] = None, 
                       X_train=None, y_train=None):
        """
        Evaluate all registered models (or subset) via cross-validation
        Stores a results DataFrame with train/test metrics, overfitting, ranking
        """
        if X_train is None or y_train is None:
            X_train = self.X_train
            y_train = self.y_train

        if self.X_train is None or self.y_train is None:
            raise ValueError("Training data not set. Call set_data() first")
            
        if models is None:
            models = list(self.models.get_models().keys())

        for model_name in models:
            model = self.models.get_model(model_name)
            search_obj = self.tune_model(model)
            
            res_warnings = self.warn_best_ranked_params(model)
            if res_warnings:
                print(res_warnings)

            cv_res = cross_validate(
                search_obj.best_estimator_, self.X_train, self.y_train,
                cv=self.cv, scoring=self.scoring,
                return_train_score=True, n_jobs=self.n_jobs
            )
            model.add_attribute("cross_val", cv_res)
            # self.logger.info(f"Model {model_name} cross-validated successfully")

            self.update_results(model_name, cv_res)

            

    def evaluate_on_test(self, X_test=None, y_test=None):
        if X_test is None or y_test is None:
            X_test = self.X_test
            y_test = self.y_test

        if self.X_test is None or self.y_test is None:
            raise ValueError("Test data not set. Call set_data() first")

        if self.best_model_name is None:
            raise ValueError("No best model available. Run evaluate() first")
        
        best_model = self.models.get_model(self.best_model_name)
        best_estimator = best_model.get_attribute("best_estimator")
        if best_estimator is None:
            raise ValueError("Best model not properly tuned. Run tune_model() first.")
        
        # self.logger.info(f"Evaluating best model {self.best_model_name} on test set")
        
        # train on full training set before final test
        best_estimator.fit(self.X_train, self.y_train)
        # self.logger.info(f"Model {self.best_model_name} refit on whole training set ")

        test_pred = best_estimator.predict(self.X_test)
        # self.logger.info(f"Model {self.best_model_name} predicted on test set successfully")

        # Calculate RMSE for test set
        test_score = np.sqrt(mean_squared_error(self.y_test, test_pred))
        return test_score

    #########################################################
    def analyze_tuning_res(self, model: Model):
        cv_res = pd.DataFrame(model.get_attribute("search_object").cv_results_)
        cv_res.sort_values(by="mean_test_score", ascending=False, inplace=True)
        param_cols = [c for c in cv_res.columns if c.startswith("param_")]
        score_cols = [c for c in cv_res.columns if c.endswith("_test_score")]
        cv_res = cv_res[param_cols + score_cols]
        cv_res[score_cols] = np.abs(cv_res[score_cols]).round().astype(np.int64)
        return cv_res

    #########################################################
    def warn_best_ranked_params(self, model: Model, proximity: float = 0.1):
        """
        Inspect cv_results_ and warn if the best-ranked params sit at or near
        the boundary of the searched range. Suggest expanded ranges.

        Args:
            search_object: Fitted GridSearchCV/RandomizedSearchCV
            proximity: Fraction of the span to treat as "near boundary" (default 10%).

        Returns:
            Dict[param_name, suggestion_dict]
        """
        cv_res = pd.DataFrame(model.get_attribute("search_object").cv_results_)
        if "rank_test_score" not in cv_res.columns:
            return {}

        # Identify the best-ranked row (rank 1). If multiple, pick the first.
        best_mask = cv_res["rank_test_score"] == 1
        if not best_mask.any():
            # Fallback: use minimal rank if 1 missing
            best_rank = cv_res["rank_test_score"].min()
            best_mask = cv_res["rank_test_score"] == best_rank
        best_idx = cv_res[best_mask].index[0]

        param_cols = [c for c in cv_res.columns if c.startswith("param_")]

        res = {}
        for col in param_cols:
            series = cv_res[col]

            # Convert to numeric where possible; skip non-numeric parameters
            numeric = pd.to_numeric(series, errors="coerce")
            if not pd.api.types.is_numeric_dtype(numeric):
                continue

            values = numeric.dropna().unique()
            if values.size < 2:
                continue

            vmin = float(np.min(values))
            vmax = float(np.max(values))
            span = vmax - vmin
            if span <= 0:
                continue

            best_val = numeric.loc[best_idx]

            if pd.isna(best_val):
                continue
            best_val = float(best_val)

            near_top = best_val >= (vmax - proximity * span)
            near_bottom = best_val <= (vmin + proximity * span)

            if near_top:
                res[col] = "near_top"
                print(
                    f"WARNING: Best model uses param {col} = {best_val} "
                    f"near the top of the tested range [{vmin}, {vmax}]. "
                    f"Consider expanding the range."
                )

            if near_bottom:
                res[col] = "near_bottom"
                print(
                    f"WARNING: Best model uses param {col} = {best_val} "
                    f"near the bottom of the tested range [{vmin}, {vmax}]. "
                    f"Consider expanding the range."
                )
        
        return res

    #########################################################
    # ---------------------------
    # Utilities
    # ---------------------------
    def initialize_logger(self):
        logger = logging.getLogger("ModelSelectorLogger")
        if not logger.hasHandlers():  # avoid duplicates
            logger.setLevel(logging.INFO)
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        return logger

    def initialize_df_results(self):
        data = {
            "model": [],
            "train_mean": [],
            "train_std": [],
            "test_mean": [],
            "test_std": [],
            "overfit_indicator": [],
        }
        return pd.DataFrame(data)

    def update_results(self, model_name: str, cv_res: dict):
        # assume that the lowest score is the best (loss)
        train_mean = np.abs(np.mean(cv_res.get("train_score"))).round().astype(np.int64)
        train_std = np.std(cv_res.get("train_score")).round().astype(np.int64)
        test_mean = np.abs(np.mean(cv_res.get("test_score"))).round().astype(np.int64)
        test_std = np.std(cv_res.get("test_score")).round().astype(np.int64)
        overfit = test_mean - train_mean
        

        if "rank" in self.results.columns:
            self.results.drop(columns=["rank"], inplace=True)
          
        self.results.loc[len(self.results)] = {
            "model": model_name,
            "train_mean": train_mean,
            "train_std": train_std,
            "test_mean": test_mean,
            "test_std": test_std,
            "overfit_indicator": overfit,
        }

    def get_model_rankings(self, by: str = "test_mean"):
        if by not in self.results.columns:
            raise ValueError(f"Column {by} not found in results")

        self.results["rank"] = np.arange(1, len(self.results)+1)
        self.results.sort_values(by=by, ascending=True, inplace=True)
        self.best_model_name = self.results.iloc[0]["model"]
        return self.results

    def get_best_estimator(self):
        if self.best_model_name is None:
            raise RuntimeError("No best model. Run evaluate() first.")
        best_model = self.models.get_model(self.best_model_name)
        best_estimator = getattr(best_model, "best_estimator", None)
        if best_estimator is None:
            best_estimator = best_model.get_estimator()
        return clone(best_estimator)

    def save_best(self, path):
        best = self.get_best_estimator()
        joblib.dump(best, path)
        return path


