# src/model_selection/tuning_strat.py
from abc import ABC, abstractmethod
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

class TuningStrategy(ABC):
    def __init__(self, scoring, cv, n_jobs, refit_metric, random_state):
        self.scoring = scoring
        self.cv = cv
        self.n_jobs = n_jobs
        self.refit_metric = refit_metric
        self.random_state = random_state

    @property
    @abstractmethod
    def search_class(self):
        """
        Return the search class to use (GridSearchCV / RandomizedSearchCV / ...)
        """
        pass

    def extra_params(self):
        """
        Subclasses override only if they need extra params
        """
        return {}

    def tune(self, estimator, search_params, X, y):
        # Determine the specific parameter name based on search class
        if self.search_class is GridSearchCV:
            specific_param = {'param_grid': search_params}
        elif self.search_class is RandomizedSearchCV:
            specific_param = {'param_distributions': search_params}
        else:
            raise ValueError(f"Unsupported search class: {self.search_class}")
        
        # Add random_state only for RandomizedSearchCV
        if self.search_class is RandomizedSearchCV:
            specific_param['random_state'] = self.random_state
        
        search = self.search_class(
            estimator=estimator,
            scoring=self.scoring,
            cv=self.cv,
            n_jobs=self.n_jobs,
            refit=self.refit_metric or True,
            **specific_param,
            **self.extra_params()
        )
        search.fit(X, y)
        return search

class GridSearchTuning(TuningStrategy):
    def __init__(self, scoring, cv, n_jobs=-1, refit_metric=None, random_state=42):
        TuningStrategy.__init__(self, scoring, cv, n_jobs, refit_metric, random_state)

    @property
    def search_class(self):
        return GridSearchCV

class RandomSearchTuning(TuningStrategy):
    def __init__(self, scoring, cv, n_jobs=-1, refit_metric=None, random_state=42, n_iter=20):
        TuningStrategy.__init__(self, scoring, cv, n_jobs, refit_metric, random_state)
        self.n_iter = n_iter

    @property
    def search_class(self):
        return RandomizedSearchCV

    def extra_params(self):
        return {"n_iter": self.n_iter}
