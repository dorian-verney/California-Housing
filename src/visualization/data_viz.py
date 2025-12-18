"""
Data visualization module for California housing dataset.
Contains functions for creating various plots and visualizations.
"""

from datetime import date
from utils import load_housing_data, create_income_categories

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.plotting import scatter_matrix
from utils import save_fig

# Set seaborn style for beautiful plots
sns.set_style("whitegrid")
sns.set_palette("husl")

plt.rc('font', size=12)  # taille de police par défaut
plt.rc('axes', titlesize=14, titleweight='bold', labelsize=12, labelweight='bold')
plt.rc('legend', fontsize=12)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)

# DONE (numerical)
def plot_housing_hist(data, column="median_house_value", 
                            bins=50, kde=True, 
                            figsize=(10, 6), save=False):
    """
    Plot histogram of housing values.
    
    Args:
        data: DataFrame containing housing data
        column: Column to plot
        bins: Number of bins for histogram
        kde: Show kernel density estimate 
        figsize: Figure size
        save: Save figure in ./images
    """
    plt.figure(figsize=figsize)
    sns.histplot(data[column], kde=kde, alpha=0.7, bins=bins)
    plt.xlabel(column.replace('_', ' ').title())
    plt.ylabel('Frequency')
    plt.title(f'Distribution of {column.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)
    if save:
        fig_id = f"hist_housing_by_[{column}]"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# DONE
def plot_geographical_data(data, column="median_house_value", 
                            figsize=(12, 8), map=True, save=False, 
                            size_range=(30, 400)):
    """
    Plot geographical distribution of housing data using seaborn with advanced features.
    
    Args:
        data: DataFrame containing housing data
        column: Column to use for color mapping (gradient)
        figsize: Figure size
        map: Show california map
        save: Save figure in ./images
        size_range: Tuple of (min_size, max_size) for population-based circle sizing
        alpha: Transparency level (0-1)
    """
    plt.figure(figsize=figsize)
    colormap = "flare"
    
    # Prepare data with proper column names
    data_renamed = data.rename(columns={
        "latitude": "Latitude", "longitude": "Longitude",
        "population": "Population"})
    
    # Create the scatter plot with gradient colors and population-based sizing
    scatter = sns.scatterplot(data=data_renamed, x="Longitude", y="Latitude", 
                             hue=column, size="Population", palette=colormap, 
                             alpha=0.7, linewidth=0.1, sizes=size_range)
    
    # Remove the default legend (we'll create custom ones)
    plt.legend().remove()
    
    # Create a custom colorbar for the gradient
    norm = plt.Normalize(data[column].min(), data[column].max())
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    
    # Add the colorbar
    cbar = plt.colorbar(sm, ax=plt.gca(), shrink=0.8, aspect=30)
    cbar.set_label(f'{column.replace("_", " ").title()}', 
                   rotation=270, labelpad=25)
    
    # Create a simple size legend for population
    legend_elements = [plt.scatter([], [], s=100, c='gray', alpha=0.6, label='Population')]
    
    # Add size legend
    size_legend = plt.legend(handles=legend_elements, loc='upper right', 
                           bbox_to_anchor=(1.0, 1.0))
    plt.gca().add_artist(size_legend)
    
    # Styling
    plt.xlabel("Longitude")
    plt.xticks(rotation=45)
    plt.ylabel("Latitude")
    plt.title(f"Geographical Distribution: {column.replace('_', ' ').title()}\n")
    plt.grid(True, alpha=0.3)
    
    # Add California map background if available
    if map:
        try:
            california_img = plt.imread("./assets/california.png")
            axis = -124.55, -113.95, 32.45, 42.05
            plt.axis(axis)
            plt.imshow(california_img, extent=axis, alpha=0.2)
        except FileNotFoundError:
            print("California map image not found, plotting without background map")
    
    if save:
        fig_id = f"geo_distribution_[{column}]"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# DONE (think)
def plot_geographical_heatmap(data, column="median_house_value", 
                              bins=50, figsize=(12, 8), save=False):
    """
    Create a geographical heatmap using seaborn's hexbin-style visualization.
    
    Args:
        data: DataFrame containing housing data
        column: Column to use for color mapping
        bins: Number of bins for the heatmap
        figsize: Figure size
        save: Save figure in ./images
    """
    plt.figure(figsize=figsize)
    
    # Create a hexbin plot using seaborn's jointplot functionality
    g = sns.jointplot(data=data, x="longitude", y="latitude", 
                      kind="hex", cmap="viridis", gridsize=bins)
    
    # Add colorbar for the hexbin plot
    g.ax_joint.collections[0].set_clim(data[column].min(), data[column].max())
    
    plt.suptitle(f"Geographical Heatmap of {column.replace('_', ' ').title()}", 
    fontweight="bold", size=14)
    
    if save:
        fig_id = f"geo_heatmap_{column}"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# USELESS 
def plot_geographical_jointplot(data, column="median_house_value", 
                                figsize=(12, 8), save=True):
    """
    Create a seaborn jointplot showing geographical distribution with marginal distributions.
    
    Args:
        data: DataFrame containing housing data
        column: Column to use for color mapping
        figsize: Figure size
        save: Save figure in ./images
    """
    g = sns.jointplot(data=data, x="longitude", y="latitude", 
                      hue=column, palette="viridis", alpha=0.6, s=2)
    
    g.ax_joint.set_xlabel("Longitude")
    g.ax_joint.set_ylabel("Latitude")
    g.fig.suptitle(f"Geographical Joint Plot - {column.replace('_', ' ').title()}")
    
    if save:
        fig_id = f"geo_jointplot_{column}"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# USELESS
def plot_ocean_proximity_geographical(data, figsize=(12, 8), save=True):
    """
    Plot geographical distribution colored by ocean proximity using seaborn.
    
    Args:
        data: DataFrame containing housing data
        figsize: Figure size
        save: Save figure in ./images
    """
    plt.figure(figsize=figsize)
    
    # Use seaborn scatterplot with categorical coloring
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="ocean_proximity", palette="Set2", alpha=0.7, s=3)
    
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Geographical Distribution by Ocean Proximity")
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    if save:
        fig_id = "geo_ocean_proximity"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# USELESS
def plot_geographical_density(data, column="median_house_value", 
                             figsize=(12, 8), save=True):
    """
    Create a geographical density plot using seaborn's kdeplot.
    
    Args:
        data: DataFrame containing housing data
        column: Column to use for color mapping
        figsize: Figure size
        save: Save figure in ./images
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # KDE plot for longitude
    sns.kdeplot(data=data, x="longitude", hue=column, ax=ax1, palette="viridis")
    ax1.set_title("Longitude Distribution")
    ax1.grid(True, alpha=0.3)
    
    # KDE plot for latitude
    sns.kdeplot(data=data, x="latitude", hue=column, ax=ax2, palette="viridis")
    ax2.set_title("Latitude Distribution")
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f"Geographical Density Plots - {column.replace('_', ' ').title()}")
    
    if save:
        fig_id = f"geo_density_{column}"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# DONE
def plot_correlation_matrix(data, figsize=(10, 8), save=False):
    """
    Plot correlation matrix heatmap.
    
    Args:
        data: DataFrame containing numerical data
        figsize: Figure size
        save: Save figure in ./images
    """
    plt.figure(figsize=figsize)
    corr_matrix = data.corr(numeric_only=True)
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.xticks(rotation=45, ha="right")
    plt.title('Correlation Matrix')
    if save:
        fig_id = "corr_matrix"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# DONE
def plot_scatter_matrix(data, attributes=None, figsize=(12, 8), save=False):
    """
    Plot scatter matrix for selected attributes.
    
    Args:
        data: DataFrame containing housing data
        attributes: List of attributes to include in scatter matrix
        figsize: Figure size
        save: Save figure in ./images
    """
    if attributes is None:
        attributes = ["median_house_value", "median_income", 
                        "total_rooms", "housing_median_age"]
    bins = 60
    plt.figure(figsize=figsize)
    axes = scatter_matrix(
        data[attributes],
        figsize=figsize,
        diagonal='hist',
        hist_kwds={'bins': bins}
    )
    # Rotate x-axis tick labels by 45° for all subplots
    for ax in axes.ravel():
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha('right')
    plt.suptitle('Scatter Matrix', y=0.98, fontweight='bold', size=14)
    if save:
        fig_id = "scatter_matrix"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# DONE
def plot_income_categories(data, figsize=(10, 6), save=False):
    """
    Plot distribution of income categories using seaborn.
    
    Args:
        data: DataFrame containing housing data with income_cat column
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    sns.countplot(data=data, x="income_cat", 
        order=sorted(data["income_cat"].unique()))
    plt.xlabel("Income Category")
    plt.ylabel("Number of Districts")
    plt.title("Distribution of Income Categories")
    plt.xticks(rotation=0)
    plt.grid(True, alpha=0.3)
    if save:
        fig_id = "income_cat"
        save_fig(fig_id=fig_id)
    else:
        plt.tight_layout()
        plt.show()


# TODO
def plot_feature_importance(feature_importances, feature_names, top_n=10, figsize=(10, 6)):
    """
    Plot feature importance from a trained model.
    
    Args:
        feature_importances: Array of feature importances
        feature_names: Array of feature names
        top_n: Number of top features to display
        figsize: Figure size
    """
    # Sort features by importance
    indices = np.argsort(feature_importances)[::-1][:top_n]
    
    plt.figure(figsize=figsize)
    plt.bar(range(top_n), feature_importances[indices])
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# TODO
def plot_model_comparison(model_results, metric='cv_mean', figsize=(10, 6)):
    """
    Plot comparison of different models.
    
    Args:
        model_results: Dictionary containing model results
        metric: Metric to compare ('cv_mean', 'cv_std', 'rmse')
        figsize: Figure size
    """
    model_names = list(model_results.keys())
    metric_values = [model_results[name][metric] for name in model_names]
    
    plt.figure(figsize=figsize)
    bars = plt.bar(model_names, metric_values)
    plt.xlabel('Models')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.title(f'Model Comparison - {metric.replace("_", " ").title()}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metric_values)*0.01,
                f'{value:.0f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


# TODO
def plot_cv_scores(cv_scores, model_name, figsize=(10, 6)):
    """
    Plot cross-validation scores distribution.
    
    Args:
        cv_scores: Array of cross-validation scores
        model_name: Name of the model
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    plt.hist(cv_scores, bins=10, edgecolor='black', alpha=0.7)
    plt.axvline(cv_scores.mean(), color='red', linestyle='--', 
                label=f'Mean: {cv_scores.mean():.0f}')
    plt.axvline(cv_scores.mean() + cv_scores.std(), color='orange', linestyle='--',
                label=f'+1 Std: {cv_scores.mean() + cv_scores.std():.0f}')
    plt.axvline(cv_scores.mean() - cv_scores.std(), color='orange', linestyle='--',
                label=f'-1 Std: {cv_scores.mean() - cv_scores.std():.0f}')
    plt.xlabel('RMSE')
    plt.ylabel('Frequency')
    plt.title(f'Cross-Validation Scores Distribution - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# TODO
def plot_prediction_vs_actual(y_true, y_pred, model_name, figsize=(10, 8)):
    """
    Plot predicted vs actual values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    plt.scatter(y_true, y_pred, alpha=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title(f'Predicted vs Actual - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# TODO
def plot_residuals(y_true, y_pred, model_name, figsize=(10, 6)):
    """
    Plot residuals (errors) vs predicted values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        figsize: Figure size
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=figsize)
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title(f'Residuals vs Predicted - {model_name}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# TODO
def plot_learning_curves(model, X, y, cv=5, train_sizes=None, figsize=(10, 6)):
    """
    Plot learning curves for a model.
    
    Args:
        model: Model to evaluate
        X: Training features
        y: Training target
        cv: Number of cross-validation folds
        train_sizes: Array of training sizes to evaluate
        figsize: Figure size
    """
    from sklearn.model_selection import learning_curve
    
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)
    
    train_sizes_abs, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes,
        scoring='neg_root_mean_squared_error'
    )
    
    train_scores_mean = -train_scores.mean(axis=1)
    train_scores_std = train_scores.std(axis=1)
    val_scores_mean = -val_scores.mean(axis=1)
    val_scores_std = val_scores.std(axis=1)
    
    plt.figure(figsize=figsize)
    plt.plot(train_sizes_abs, train_scores_mean, 'o-', label='Training Score')
    plt.fill_between(train_sizes_abs, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1)
    
    plt.plot(train_sizes_abs, val_scores_mean, 'o-', label='Validation Score')
    plt.fill_between(train_sizes_abs, val_scores_mean - val_scores_std,
                     val_scores_mean + val_scores_std, alpha=0.1)
    
    plt.xlabel('Training Set Size')
    plt.ylabel('RMSE')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# TODO
def create_comprehensive_visualization_report(data, model_results=None, 
                                            test_data=None, test_labels=None,
                                            best_model=None):
    """
    Create a comprehensive visualization report with enhanced seaborn geographical plots.
    
    Args:
        data: Training data
        model_results: Dictionary containing model results
        test_data: Test features (optional)
        test_labels: Test target (optional)
        best_model: Best trained model (optional)
    """
    print("Creating comprehensive visualization report...")
    
    # Basic data visualizations
    plot_housing_hist(data)
    plot_correlation_matrix(data)
    plot_scatter_matrix(data)
    
    # Enhanced geographical visualizations using seaborn
    print("Creating geographical visualizations...")
    plot_geographical_data(data)
    plot_geographical_heatmap(data)
    plot_geographical_jointplot(data)
    plot_ocean_proximity_geographical(data)
    plot_geographical_density(data)
    
    # Model comparison (if available)
    if model_results:
        plot_model_comparison(model_results)
        
        # CV scores for each model
        for model_name, results in model_results.items():
            plot_cv_scores(results['cv_rmses'], model_name)
    
    # Test set evaluation (if available)
    if test_data is not None and test_labels is not None and best_model is not None:
        test_predictions = best_model.predict(test_data)
        plot_prediction_vs_actual(test_labels, test_predictions, "Best Model")
        plot_residuals(test_labels, test_predictions, "Best Model")
    
    print("Visualization report completed!")


# TODO
def create_seaborn_geographical_dashboard(data, save=True):
    """
    Create a comprehensive seaborn-based geographical dashboard.
    
    Args:
        data: DataFrame containing housing data
        save: Whether to save the plots
    """
    print("Creating Seaborn Geographical Dashboard...")
    
    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Basic geographical scatter plot
    plt.subplot(2, 3, 1)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="median_house_value", palette="viridis", alpha=0.6, s=2)
    plt.title("House Values by Location")
    plt.grid(True, alpha=0.3)
    
    # 2. Ocean proximity plot
    plt.subplot(2, 3, 2)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="ocean_proximity", palette="Set2", alpha=0.7, s=3)
    plt.title("Ocean Proximity Distribution")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # 3. Population density
    plt.subplot(2, 3, 3)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="population", palette="plasma", alpha=0.6, s=2)
    plt.title("Population Distribution")
    plt.grid(True, alpha=0.3)
    
    # 4. Median income
    plt.subplot(2, 3, 4)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="median_income", palette="coolwarm", alpha=0.6, s=2)
    plt.title("Median Income Distribution")
    plt.grid(True, alpha=0.3)
    
    # 5. Housing age
    plt.subplot(2, 3, 5)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="housing_median_age", palette="RdYlBu", alpha=0.6, s=2)
    plt.title("Housing Age Distribution")
    plt.grid(True, alpha=0.3)
    
    # 6. Total rooms
    plt.subplot(2, 3, 6)
    sns.scatterplot(data=data, x="longitude", y="latitude", 
                   hue="total_rooms", palette="Spectral", alpha=0.6, s=2)
    plt.title("Total Rooms Distribution")
    plt.grid(True, alpha=0.3)
    
    plt.suptitle("California Housing - Seaborn Geographical Dashboard", fontsize=16)
    plt.tight_layout()
    
    if save:
        fig_id = "seaborn_geographical_dashboard"
        save_fig(fig_id=fig_id)
    else:
        plt.show()
    
    print("Dashboard created successfully!")




if __name__ == "__main__":
    # Load the housing data
    data = load_housing_data()
    data["income_cat"] = create_income_categories(data)
    print("Creating Seaborn Geographical Visualizations...")
    print("=" * 50)
    
    plot_income_categories(data)
