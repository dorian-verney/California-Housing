"""
Feature engineering module for California housing dataset.
Contains custom transformers and feature engineering functions.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.compose import make_column_selector

# DONE
class RatioPipeline:
    """
    Apply Ratio transform 
    """
    def __init__(self, imputer_strat="median", 
                        scaler=StandardScaler()):
        self.imputer_strat = imputer_strat
        self.scaler = scaler

    def column_ratio(self, X):
        """
        Calculate ratio between two columns
        """
        return X[:, [0]] / X[:, [1]]


    def ratio_name(self, function_transformer, feature_names_in):
        """
        Name ratio features
        """
        return ["ratio"]

    def build_ratio_pipeline(self):
        """
        Build pipeline for ratio features
        """
        return make_pipeline(
            SimpleImputer(strategy=self.imputer_strat),
            FunctionTransformer(self.column_ratio, 
                                feature_names_out=self.ratio_name),
            self.scaler
        )

# DONE
class LogPipeline:
    """
    Apply log transform to specified columns
    """
    def __init__(self, imputer_strat="median", scaler=StandardScaler()):
        self.imputer_strat = imputer_strat
        self.scaler = scaler

    def build_log_pipeline(self):
        """
        Build pipeline for log-transformed features
        """
        return make_pipeline(
            SimpleImputer(strategy=self.imputer_strat),
            FunctionTransformer(np.log, inverse_func=np.exp, 
                                feature_names_out="one-to-one"),
            self.scaler
        )

# DONE
class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """
    Custom transformer that creates similarity features based on clustering.
    """
    
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, n_init=10,
                              random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self  

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)
    
    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

# DONE
class LocationSimilarity(BaseEstimator, TransformerMixin):
    """
    Custom transformer for location similarity features
    """
    def __init__(self, city="San_Francisco", sf_coords=[37.7749, -122.41], 
                 gamma=0.1):
        self.city = city
        self.gamma = gamma
        self.sf_coords = sf_coords
    
    def fit(self, X, y=None, sample_weight=None):
        return self

    def transform(self, X):
        return rbf_kernel(X, Y=[self.sf_coords], gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [self.city]

# DONE
class HouseAgeSimilarity(BaseEstimator, TransformerMixin):
    """
    Create transformer for age similarity features
    """
    def __init__(self, house_age=35, gamma=0.1):
        self.house_age = house_age
        self.gamma = gamma
    
    def fit(self, X, y=None, sample_weight=None):
        return self

    def transform(self, X):
        return rbf_kernel(X, Y=[[self.house_age]], gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [self.house_age]

# DONE
class FeatureEngineer:
    def __init__(self, num_remainder=None, cat_remainder=None):
        self.default_num_pipeline = num_remainder
        self.default_cat_pipeline = cat_remainder
        self.cat_pipeline = None
        self.num_pipeline = None

        self.pipeline = None

    def build_categorical_pipeline(self):
        self.cat_pipeline = ColumnTransformer([], 
            remainder=self.default_cat_pipeline)

        return self.cat_pipeline


    def build_numerical_pipeline(self):
        # Create custom transformers
        cluster_simil = ClusterSimilarity(random_state=42)
        location_similarity = LocationSimilarity()
        house_age_similarity = HouseAgeSimilarity()

        # Create custom pipeline
        ratio_pipeline = RatioPipeline().build_ratio_pipeline()
        log_pipeline  = LogPipeline().build_log_pipeline()
        
        # Create advanced preprocessing pipeline
        self.num_pipeline = ColumnTransformer([
            ("bedrooms", ratio_pipeline, ["total_bedrooms", "total_rooms"]),
            ("rooms_per_house", ratio_pipeline, ["total_rooms", "households"]),
            ("people_per_house", ratio_pipeline, ["population", "households"]),
            ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                                    "households", "median_income"]),
            ("geo", cluster_simil, ["latitude", "longitude"]),
            ("loc_simil", location_similarity, ["latitude", "longitude"]),
            ("age_simil", house_age_similarity, ["housing_median_age"]),
        ], 
        remainder=self.default_num_pipeline)

        return self.num_pipeline
        
    def build_pipeline(self):
        """
        Build advanced preprocessing pipeline with feature engineering.
        """
        self.build_numerical_pipeline()
        self.build_categorical_pipeline()
        
        self.pipeline = ColumnTransformer([
            ("num", self.num_pipeline, make_column_selector(dtype_include=np.number)), 
            ("cat", self.cat_pipeline, make_column_selector(dtype_exclude=np.number))
            ])

        return self.pipeline


    def get_processor(self):
        return self.pipeline



