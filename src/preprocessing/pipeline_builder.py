# src/preprocessing/pipeline_builder.py
from sklearn.pipeline import Pipeline

from .base_preprocessor import BasePreprocessor
from .feature_engineer import FeatureEngineer

# DONE
def create_full_pipeline(include_feature_engineering=False):
    """
    Dynamically build preprocessing pipeline.
    
    Args:
        include_feature_engineering (bool): Whether to include feature engineering.
        
    Returns:
        Pipeline: Ready-to-use preprocessing pipeline.
    """

    # Base cleaning
    base_processor = BasePreprocessor()

    # Optional feature engineering
    if include_feature_engineering:
        default_num_pipeline = base_processor.build_numerical_pipeline()
        default_cat_pipeline = base_processor.build_categorical_pipeline()

        full_pipeline = FeatureEngineer(num_remainder=default_num_pipeline, 
                                        cat_remainder=default_cat_pipeline)
        
        return full_pipeline.build_pipeline()

    return base_processor.build_pipeline()

