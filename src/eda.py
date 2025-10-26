"""
Exploratory Data Analysis (EDA) Module
=====================================

This module contains functions for performing exploratory data analysis
on stock price data, including visualization and statistical analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

def load_stock_data(file_path: str) -> pd.DataFrame:
    """
    Load stock data from CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded stock data
    """
    try:
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def basic_statistics(df: pd.DataFrame) -> Dict:
    """
    Calculate basic statistics for stock data.
    
    Args:
        df (pd.DataFrame): Stock data
        
    Returns:
        Dict: Basic statistics
    """
    stats = {
        'mean_price': df['Close'].mean(),
        'std_price': df['Close'].std(),
        'min_price': df['Close'].min(),
        'max_price': df['Close'].max(),
        'total_volume': df['Volume'].sum(),
        'price_range': df['Close'].max() - df['Close'].min()
    }
    return stats

def plot_price_trend(df: pd.DataFrame, title: str = "Stock Price Trend") -> None:
    """
    Plot stock price trend over time.
    
    Args:
        df (pd.DataFrame): Stock data
        title (str): Plot title
    """
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Close'], linewidth=2)
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_volume_distribution(df: pd.DataFrame) -> None:
    """
    Plot volume distribution.
    
    Args:
        df (pd.DataFrame): Stock data
    """
    plt.figure(figsize=(10, 6))
    plt.hist(df['Volume'], bins=50, alpha=0.7, edgecolor='black')
    plt.title('Volume Distribution')
    plt.xlabel('Volume')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.show()

def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily returns.
    
    Args:
        df (pd.DataFrame): Stock data
        
    Returns:
        pd.DataFrame: Data with returns column
    """
    df['Returns'] = df['Close'].pct_change()
    return df

def plot_returns_distribution(df: pd.DataFrame) -> None:
    """
    Plot returns distribution.
    
    Args:
        df (pd.DataFrame): Stock data with returns
    """
    plt.figure(figsize=(10, 6))
    plt.hist(df['Returns'].dropna(), bins=50, alpha=0.7, edgecolor='black')
    plt.title('Returns Distribution')
    plt.xlabel('Returns')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.show()

def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform correlation analysis on stock features.
    
    Args:
        df (pd.DataFrame): Stock data
        
    Returns:
        pd.DataFrame: Correlation matrix
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()
    return correlation_matrix

def plot_correlation_heatmap(correlation_matrix: pd.DataFrame) -> None:
    """
    Plot correlation heatmap.
    
    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()

