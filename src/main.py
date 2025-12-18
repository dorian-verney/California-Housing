"""
Main script for California Housing Machine Learning Pipeline.
This script demonstrates the complete workflow from data loading to model evaluation.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from utils.utils import (load_housing_data,
                         monkey_patch_get_signature_names_out,
                         create_train_test_split, 
                         prepare_data_for_ml)
from preprocessing.pipeline_builder import create_full_pipeline


# from feature_eng import create_advanced_preprocessing_pipeline, analyze_feature_correlations
# from training import train_all_models, randomized_search_hyperparameters
# from model_selection import create_model_comparison_report, select_best_model
# from data_viz import create_comprehensive_visualization_report
# from predict import create_prediction_report


def main():
    """
    Main function that runs the complete machine learning pipeline.
    """
    print("=" * 60)
    print("California Housing Machine Learning Pipeline")
    print("=" * 60)
    
    # Apply monkey patch for sklearn compatibility
    monkey_patch_get_signature_names_out()
    
    # Step 1: Load and explore data
    print("\n1. Loading and exploring data...\n")
    data = load_housing_data()
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"Missing values:\n{data.isnull().sum()}")
    
    # Step 2: Create train-test split
    print("\n2. Creating stratified train-test split...\n")
    strat_train_set, strat_test_set = create_train_test_split(data)
    print(f"Training set size: {len(strat_train_set)}")
    print(f"Test set size: {len(strat_test_set)}")
    

    # Step 3: Prepare data for machine learning
    print("\n3. Preparing data for machine learning...\n")
    housing, housing_labels = prepare_data_for_ml(strat_train_set)
    X_test, y_test = prepare_data_for_ml(strat_test_set)
    print(f"Training features shape: {housing.shape}")
    print(f"Training labels shape: {housing_labels.shape}")
    
    
    # Step 4: Create preprocessing pipeline
    print("\n4. Creating advanced preprocessing pipeline...\n")
    preprocessing_pipeline = create_full_pipeline(include_feature_engineering=True)

    preprocessing_pipeline.fit(housing, housing_labels)
    housing_prepared = preprocessing_pipeline.transform(housing)
    print("Preprocessing pipeline created successfully!")

        
    # # Step 6: Train multiple models
    # print("\n6. Training multiple models...")
    # model_results = train_all_models(housing, housing_labels, preprocessing_pipeline)
    
    # # Display cross-validation results
    # print("\nCross-validation results:")
    # for model_name, results in model_results.items():
    #     print(f"{model_name}:")
    #     print(f"  Training RMSE: {results['rmse']:.2f}")
    #     print(f"  CV Mean RMSE: {results['cv_mean']:.2f} (+/- {results['cv_std']:.2f})")
    #     print(f"  Overfitting: {results['rmse'] - results['cv_mean']:.2f}")
    
    # # Step 7: Model selection and comparison
    # print("\n7. Model selection and comparison...")
    # comparison_report = create_model_comparison_report(model_results, X_test, y_test)
    
    # # Select best model
    # best_model_name, best_model_info = select_best_model(model_results)
    # print(f"\nBest model: {best_model_name}")
    # print(f"Best CV RMSE: {best_model_info['cv_mean']:.2f}")
    
    # # Step 8: Hyperparameter tuning (optional)
    # print("\n8. Performing hyperparameter tuning...")
    # try:
    #     rnd_search = randomized_search_hyperparameters(housing, housing_labels, preprocessing_pipeline)
    #     print(f"Best parameters: {rnd_search.best_params_}")
    #     print(f"Best CV score: {-rnd_search.best_score_:.2f}")
        
    #     # Use the best model from hyperparameter tuning
    #     final_model = rnd_search.best_estimator_
    # except Exception as e:
    #     print(f"Hyperparameter tuning failed: {e}")
    #     print("Using best model from initial training...")
    #     final_model = best_model_info['model']
    
    # # Step 9: Final evaluation on test set
    # print("\n9. Final evaluation on test set...")
    # test_report = create_prediction_report(final_model, X_test, y_test, "Final Model")
    
    # # Step 10: Feature importance analysis
    # print("\n10. Analyzing feature importance...")
    # if hasattr(final_model, 'named_steps') and 'random_forest' in final_model.named_steps:
    #     feature_importances = final_model['random_forest'].feature_importances_
    #     feature_names = final_model['preprocessing'].get_feature_names_out()
        
    #     # Get top 10 most important features
    #     importance_pairs = sorted(zip(feature_importances, feature_names), reverse=True)
    #     print("Top 10 most important features:")
    #     for i, (importance, feature_name) in enumerate(importance_pairs[:10], 1):
    #         print(f"{i:2d}. {feature_name}: {importance:.4f}")
    
    # # Step 11: Generate visualizations (optional - uncomment to enable)
    # print("\n11. Generating visualizations...")
    # try:
    #     # Uncomment the following line to generate comprehensive visualizations
    #     # create_comprehensive_visualization_report(strat_train_set, model_results, X_test, y_test, final_model)
    #     print("Visualization generation skipped (uncomment in main.py to enable)")
    # except Exception as e:
    #     print(f"Visualization generation failed: {e}")
    
    # # Step 12: Summary
    # print("\n" + "=" * 60)
    # print("PIPELINE SUMMARY")
    # print("=" * 60)
    # print(f"Dataset: {data.shape[0]} samples, {data.shape[1]} features")
    # print(f"Best model: {best_model_name}")
    # print(f"Test RMSE: {test_report['summary']['test_rmse']:.2f}")
    # print(f"Test R²: {test_report['summary']['test_r2']:.4f}")
    # print(f"95% Confidence Interval: {test_report['summary']['confidence_interval']}")
    # print("=" * 60)
    
    # return {
    #     'data': data,
    #     'train_set': strat_train_set,
    #     'test_set': strat_test_set,
    #     'model_results': model_results,
    #     'best_model': final_model,
    #     'test_report': test_report,
    #     'comparison_report': comparison_report
    # }


if __name__ == "__main__":
    results = main()

