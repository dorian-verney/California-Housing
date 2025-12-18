from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest

ROOT_PATH = Path().resolve().parent

IMAGES_PATH = ROOT_PATH.joinpath("images") 
IMAGES_PATH.mkdir(parents=True, exist_ok=True)


def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = IMAGES_PATH / f"{fig_id}.{fig_extension}"
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution) 

def load_housing_data(root_path=ROOT_PATH):
    return pd.read_csv(root_path.joinpath("data/raw/housing.csv"))


def root_mean_squared_error(labels, predictions):
    """Calculate root mean squared error, with fallback for older sklearn versions."""
    try:
        from sklearn.metrics import root_mean_squared_error
        return root_mean_squared_error(labels, predictions)
    except ImportError:
        return mean_squared_error(labels, predictions, squared=False)


def create_income_categories(data):
    """Create income categories for stratification."""
    return pd.cut(data["median_income"],
                  bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                  labels=[1, 2, 3, 4, 5])


def create_train_test_split(data, test_size=0.2, random_state=42):
    """
    Create stratified train-test split based on income categories
    """

    # Create income categories for stratification
    data["income_cat"] = create_income_categories(data)

    # Create stratified split
    strat_train_set, strat_test_set = train_test_split(
        data, test_size=test_size, stratify=data["income_cat"],
        random_state=random_state
    )

    # Remove temporary income_cat column
    for set_ in (strat_train_set, strat_test_set):
        set_.drop("income_cat", axis=1, inplace=True)

    return strat_train_set, strat_test_set

def prepare_data_for_ml(data, target_column="median_house_value"):
    """Separate features and target for ML"""
    features = data.drop(target_column, axis=1)
    target = data[target_column].copy()
    return features, target


def detect_outliers(self, X, random_state=None):
    """Detect outliers using Isolation Forest."""
    if random_state is None:
        random_state = self.default_random_state
    isolation_forest = IsolationForest(random_state=random_state)
    outlier_pred = isolation_forest.fit_predict(X)
    return outlier_pred

def identify_missing_data(self, data):
    """Identify rows with missing data."""
    null_rows_idx = data.isnull().any(axis=1)
    return data.loc[null_rows_idx]

def monkey_patch_get_signature_names_out():
    """Monkey patch some classes which did not handle get_feature_names_out()
       correctly in Scikit-Learn 1.0.*."""
    from inspect import Signature, signature, Parameter
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline, Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    default_get_feature_names_out = StandardScaler.get_feature_names_out

    if not hasattr(SimpleImputer, "get_feature_names_out"):
        print("Monkey-patching SimpleImputer.get_feature_names_out()")
        SimpleImputer.get_feature_names_out = default_get_feature_names_out

    if not hasattr(FunctionTransformer, "get_feature_names_out"):
        print("Monkey-patching FunctionTransformer.get_feature_names_out()")
        orig_init = FunctionTransformer.__init__
        orig_sig = signature(orig_init)

        def __init__(*args, feature_names_out=None, **kwargs):
            orig_sig.bind(*args, **kwargs)
            orig_init(*args, **kwargs)
            args[0].feature_names_out = feature_names_out

        __init__.__signature__ = Signature(
            list(signature(orig_init).parameters.values()) + [
                Parameter("feature_names_out", Parameter.KEYWORD_ONLY)])

        def get_feature_names_out(self, names=None):
            if callable(self.feature_names_out):
                return self.feature_names_out(self, names)
            assert self.feature_names_out == "one-to-one"
            return default_get_feature_names_out(self, names)

        FunctionTransformer.__init__ = __init__
        FunctionTransformer.get_feature_names_out = get_feature_names_out