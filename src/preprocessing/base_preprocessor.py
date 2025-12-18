# src/preprocessing/data_preprocessor.py
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline

# DONE
class BasePreprocessor(BaseEstimator, TransformerMixin):
    """
    A configurable preprocessing pipeline for ML datasets
    
    Handles:
    - Missing values
    - Categorical encoding
    - Scaling numerical features
    - Optional feature selection
    """

    def __init__(self, 
                 scaling_strategy="standard",
                 imputation_strategy="median",
                 encoding_strategy="onehot",
                 drop_features=None):

        self.scaling_strategy     = scaling_strategy
        self.imputation_strategy  = imputation_strategy
        self.encoding_strategy    = encoding_strategy
        self.drop_features        = drop_features
        
        self.num_pipeline = None
        self.cat_pipeline = None

        self.preprocessor = None

    # DONE
    def build_numerical_pipeline(self):
        """
        Build pipeline for numerical feature preprocessing
        """
        num_pipeline_steps = []
        imputer = SimpleImputer(strategy=self.imputation_strategy)
        num_pipeline_steps.append( ("imputer", imputer) )

        if self.scaling_strategy == "standard":
            scaler = StandardScaler()
            num_pipeline_steps.append( ("scaler", scaler) )

        self.num_pipeline = Pipeline(num_pipeline_steps)
        return self.num_pipeline

    # DONE
    def build_categorical_pipeline(self):
        """
        Build pipeline for categorical feature preprocessing
        """
        cat_pipeline_step = []
        imputer = SimpleImputer(strategy="most_frequent")
        cat_pipeline_step.append( ("impute", imputer) )

        if self.encoding_strategy == "onehot":
            encoder = OneHotEncoder(handle_unknown="ignore")
            cat_pipeline_step.append( ("encoder", encoder) )

        self.cat_pipeline = Pipeline(cat_pipeline_step)
        return self.cat_pipeline

    # DONE
    def build_pipeline(self):
        """
        Builds the internal preprocessing pipeline
        """
        self.build_numerical_pipeline()
        self.build_categorical_pipeline()
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", self.num_pipeline, make_column_selector(dtype_include=np.number)),
                ("cat", self.cat_pipeline, make_column_selector(dtype_exclude=np.number))
            ],
            remainder="drop"  # or "passthrough"
        )
        return self.preprocessor
        """
        Fit and transform the data
        """

        return self.fit(X, y).transform(X)

    # DONE
    def get_feature_names(self):
        """
        Return transformed feature names if available
        """
        if hasattr(self.preprocessor, 'get_feature_names_out'):
            return self.preprocessor.get_feature_names_out()
        return None

    # DONE
    def get_num_pipeline(self):
        return self.num_pipeline

    # DONE
    def get_cat_pipeline(self):
        return self.cat_pipeline
   
    # DONE
    def get_processor(self):
        return self.preprocessor