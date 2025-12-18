"""
Prediction and evaluation module for California housing dataset.
Contains functions for making predictions and evaluating model performance.
"""

import numpy as np
import pandas as pd
from scipy import stats
from utils import root_mean_squared_error


def make_predictions(model, X):
    """
    Make predictions using a trained model.
    
    Args:
        model: Trained model
        X: Features to make predictions on
        
    Returns:
        array: Predictions
    """
    return model.predict(X)


def evaluate_model_performance(y_true, y_pred, model_name="Model"):
    """
    Evaluate model performance with various metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model for display
        
    Returns:
        dict: Dictionary containing performance metrics
    """
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    performance = {
        'model_name': model_name,
        'rmse': rmse,
        'mae': mae,
        'mse': mse,
        'r2': r2,
        'mape': mape
    }
    
    return performance


def calculate_confidence_interval(y_true, y_pred, confidence=0.95):
    """
    Calculate confidence interval for RMSE using bootstrap.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        confidence: Confidence level (default 0.95)
        
    Returns:
        tuple: (lower_bound, upper_bound)
    """
    def rmse(squared_errors):
        return np.sqrt(np.mean(squared_errors))
    
    squared_errors = (y_pred - y_true) ** 2
    boot_result = stats.bootstrap([squared_errors], rmse,
                                confidence_level=confidence, random_state=42)
    
    return boot_result.confidence_interval


def evaluate_on_test_set(model, X_test, y_test, model_name="Model"):
    """
    Evaluate model performance on test set.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        model_name: Name of the model
        
    Returns:
        dict: Test set evaluation results
    """
    # Make predictions
    test_predictions = make_predictions(model, X_test)
    
    # Calculate performance metrics
    performance = evaluate_model_performance(y_test, test_predictions, model_name)
    
    # Calculate confidence interval
    ci_lower, ci_upper = calculate_confidence_interval(y_test, test_predictions)
    performance['confidence_interval'] = (ci_lower, ci_upper)
    
    # Add prediction statistics
    performance['predictions'] = test_predictions
    performance['residuals'] = y_test - test_predictions
    
    return performance


def compare_predictions(y_true, y_pred, model_name="Model", top_n=10):
    """
    Compare actual vs predicted values for analysis.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        top_n: Number of examples to display
        
    Returns:
        DataFrame: Comparison dataframe
    """
    comparison_df = pd.DataFrame({
        'Actual': y_true,
        'Predicted': y_pred,
        'Residual': y_true - y_pred,
        'Absolute_Error': np.abs(y_true - y_pred),
        'Percentage_Error': np.abs((y_true - y_pred) / y_true) * 100
    })
    
    # Sort by absolute error to see worst predictions
    comparison_df = comparison_df.sort_values('Absolute_Error', ascending=False)
    
    print(f"\n{model_name} - Top {top_n} Worst Predictions:")
    print(comparison_df.head(top_n).round(2))
    
    return comparison_df


def analyze_prediction_errors(y_true, y_pred, model_name="Model"):
    """
    Analyze prediction errors in detail.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        
    Returns:
        dict: Error analysis results
    """
    residuals = y_true - y_pred
    absolute_errors = np.abs(residuals)
    percentage_errors = np.abs(residuals / y_true) * 100
    
    error_analysis = {
        'model_name': model_name,
        'mean_residual': np.mean(residuals),
        'std_residual': np.std(residuals),
        'mean_absolute_error': np.mean(absolute_errors),
        'median_absolute_error': np.median(absolute_errors),
        'max_absolute_error': np.max(absolute_errors),
        'mean_percentage_error': np.mean(percentage_errors),
        'median_percentage_error': np.median(percentage_errors),
        'max_percentage_error': np.max(percentage_errors),
        'residual_skewness': stats.skew(residuals),
        'residual_kurtosis': stats.kurtosis(residuals)
    }
    
    return error_analysis


def create_prediction_report(model, X_test, y_test, model_name="Model"):
    """
    Create a comprehensive prediction report.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        model_name: Name of the model
        
    Returns:
        dict: Comprehensive prediction report
    """
    print(f"Creating prediction report for {model_name}...")
    
    # Evaluate on test set
    test_results = evaluate_on_test_set(model, X_test, y_test, model_name)
    
    # Analyze errors
    error_analysis = analyze_prediction_errors(y_test, test_results['predictions'], model_name)
    
    # Compare predictions
    comparison_df = compare_predictions(y_test, test_results['predictions'], model_name)
    
    # Create report
    report = {
        'performance_metrics': test_results,
        'error_analysis': error_analysis,
        'prediction_comparison': comparison_df,
        'summary': {
            'test_rmse': test_results['rmse'],
            'test_r2': test_results['r2'],
            'confidence_interval': test_results['confidence_interval'],
            'mean_absolute_error': error_analysis['mean_absolute_error'],
            'mean_percentage_error': error_analysis['mean_percentage_error']
        }
    }
    
    # Print summary
    print(f"\n{model_name} Test Set Performance Summary:")
    print(f"RMSE: {test_results['rmse']:.2f}")
    print(f"R²: {test_results['r2']:.4f}")
    print(f"MAE: {error_analysis['mean_absolute_error']:.2f}")
    print(f"MAPE: {error_analysis['mean_percentage_error']:.2f}%")
    print(f"95% Confidence Interval for RMSE: ({test_results['confidence_interval'][0]:.2f}, {test_results['confidence_interval'][1]:.2f})")
    
    return report


def predict_new_data(model, new_data, return_confidence=False):
    """
    Make predictions on new, unseen data.
    
    Args:
        model: Trained model
        new_data: New data to make predictions on
        return_confidence: Whether to return confidence intervals (if available)
        
    Returns:
        dict: Predictions and optionally confidence intervals
    """
    predictions = make_predictions(model, new_data)
    
    result = {
        'predictions': predictions,
        'prediction_count': len(predictions)
    }
    
    # Note: Confidence intervals would require model-specific implementation
    # For ensemble methods like Random Forest, we could calculate prediction intervals
    if return_confidence and hasattr(model, 'estimators_'):
        # This is a placeholder - actual implementation would depend on the model type
        result['note'] = 'Confidence intervals not implemented for this model type'
    
    return result


def save_predictions(predictions, filename, include_metadata=True):
    """
    Save predictions to a file.
    
    Args:
        predictions: Array or DataFrame of predictions
        filename: Name of the file to save
        include_metadata: Whether to include metadata in the file
        
    Returns:
        str: Path to saved file
    """
    if isinstance(predictions, np.ndarray):
        predictions_df = pd.DataFrame({'predictions': predictions})
    else:
        predictions_df = predictions.copy()
    
    if include_metadata:
        predictions_df['timestamp'] = pd.Timestamp.now()
        predictions_df['model_type'] = 'California Housing Model'
    
    filepath = f"predictions_{filename}.csv"
    predictions_df.to_csv(filepath, index=False)
    
    print(f"Predictions saved to {filepath}")
    return filepath


def load_predictions(filename):
    """
    Load predictions from a file.
    
    Args:
        filename: Name of the file to load
        
    Returns:
        DataFrame: Loaded predictions
    """
    filepath = f"predictions_{filename}.csv"
    predictions_df = pd.read_csv(filepath)
    
    print(f"Predictions loaded from {filepath}")
    return predictions_df

