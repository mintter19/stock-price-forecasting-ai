"""
Model Evaluation Module
========================

This module contains functions for evaluating model performance
using various metrics and visualization techniques.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        
    Returns:
        Dict: Dictionary of evaluation metrics
    """
    # Basic metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Additional metrics
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(np.abs(y_true - y_pred) / ((np.abs(y_true) + np.abs(y_pred)) / 2)) * 100
    
    # Directional accuracy
    true_direction = np.diff(y_true) > 0
    pred_direction = np.diff(y_pred) > 0
    directional_accuracy = np.mean(true_direction == pred_direction) * 100
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'smape': smape,
        'directional_accuracy': directional_accuracy
    }

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                    title: str = "Predictions vs Actual", 
                    figsize: Tuple[int, int] = (12, 6)) -> None:
    """
    Plot predictions against actual values.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        title (str): Plot title
        figsize (Tuple[int, int]): Figure size
    """
    plt.figure(figsize=figsize)
    plt.plot(y_true, label='Actual', alpha=0.7)
    plt.plot(y_pred, label='Predicted', alpha=0.7)
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, 
                  title: str = "Residuals Plot") -> None:
    """
    Plot residuals (errors) analysis.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        title (str): Plot title
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Residuals over time
    axes[0, 0].plot(residuals)
    axes[0, 0].set_title('Residuals Over Time')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Residuals histogram
    axes[0, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Residuals Distribution')
    axes[0, 1].set_xlabel('Residuals')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Residuals vs Predicted
    axes[1, 1].scatter(y_pred, residuals, alpha=0.6)
    axes[1, 1].set_title('Residuals vs Predicted')
    axes[1, 1].set_xlabel('Predicted Values')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Plot error distribution analysis.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
    """
    errors = y_true - y_pred
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(errors, bins=30, alpha=0.7, edgecolor='black')
    plt.title('Error Distribution')
    plt.xlabel('Error')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(errors)
    plt.title('Error Box Plot')
    plt.ylabel('Error')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_models(model_results: Dict[str, Dict], 
                  metric: str = 'rmse') -> pd.DataFrame:
    """
    Compare multiple models using specified metric.
    
    Args:
        model_results (Dict[str, Dict]): Dictionary of model results
        metric (str): Metric to compare
        
    Returns:
        pd.DataFrame: Comparison results
    """
    comparison_data = []
    
    for model_name, results in model_results.items():
        comparison_data.append({
            'Model': model_name,
            metric.upper(): results[metric]
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values(metric.upper())
    
    return comparison_df

def plot_model_comparison(model_results: Dict[str, Dict], 
                         metrics: List[str] = ['rmse', 'mae', 'r2']) -> None:
    """
    Plot comparison of multiple models.
    
    Args:
        model_results (Dict[str, Dict]): Dictionary of model results
        metrics (List[str]): List of metrics to compare
    """
    model_names = list(model_results.keys())
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        values = [model_results[model][metric] for model in model_names]
        
        bars = axes[i].bar(model_names, values)
        axes[i].set_title(f'{metric.upper()} Comparison')
        axes[i].set_ylabel(metric.upper())
        axes[i].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def calculate_rolling_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                             window: int = 30) -> pd.DataFrame:
    """
    Calculate rolling window metrics.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        window (int): Rolling window size
        
    Returns:
        pd.DataFrame: Rolling metrics
    """
    if len(y_true) < window:
        raise ValueError("Data length must be greater than window size")
    
    rolling_metrics = []
    
    for i in range(window, len(y_true)):
        true_window = y_true[i-window:i]
        pred_window = y_pred[i-window:i]
        
        metrics = calculate_metrics(true_window, pred_window)
        metrics['window_end'] = i
        rolling_metrics.append(metrics)
    
    return pd.DataFrame(rolling_metrics)

def plot_rolling_metrics(rolling_df: pd.DataFrame, 
                        metrics: List[str] = ['rmse', 'mae', 'r2']) -> None:
    """
    Plot rolling metrics over time.
    
    Args:
        rolling_df (pd.DataFrame): Rolling metrics DataFrame
        metrics (List[str]): Metrics to plot
    """
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 4 * len(metrics)))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        axes[i].plot(rolling_df['window_end'], rolling_df[metric])
        axes[i].set_title(f'Rolling {metric.upper()}')
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel(metric.upper())
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def generate_evaluation_report(y_true: np.ndarray, y_pred: np.ndarray, 
                             model_name: str = "Model") -> str:
    """
    Generate comprehensive evaluation report.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        model_name (str): Name of the model
        
    Returns:
        str: Evaluation report
    """
    metrics = calculate_metrics(y_true, y_pred)
    
    report = f"""
    EVALUATION REPORT FOR {model_name.upper()}
    ==========================================
    
    PERFORMANCE METRICS:
    -------------------
    Root Mean Square Error (RMSE): {metrics['rmse']:.4f}
    Mean Absolute Error (MAE): {metrics['mae']:.4f}
    Mean Absolute Percentage Error (MAPE): {metrics['mape']:.2f}%
    Symmetric Mean Absolute Percentage Error (SMAPE): {metrics['smape']:.2f}%
    R-squared: {metrics['r2']:.4f}
    Directional Accuracy: {metrics['directional_accuracy']:.2f}%
    
    INTERPRETATION:
    ---------------
    """
    
    if metrics['r2'] > 0.8:
        report += "Excellent model performance (R² > 0.8)\n"
    elif metrics['r2'] > 0.6:
        report += "Good model performance (R² > 0.6)\n"
    elif metrics['r2'] > 0.4:
        report += "Moderate model performance (R² > 0.4)\n"
    else:
        report += "Poor model performance (R² < 0.4)\n"
    
    if metrics['directional_accuracy'] > 60:
        report += "Good directional prediction accuracy\n"
    else:
        report += "Poor directional prediction accuracy\n"
    
    return report

