"""
Utility Functions Module
========================

This module contains helper functions and utilities for the stock price
forecasting project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf
import requests
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

def download_stock_data(symbol: str, start_date: str, end_date: str, 
                       source: str = 'yfinance') -> pd.DataFrame:
    """
    Download stock data from various sources.
    
    Args:
        symbol (str): Stock symbol
        start_date (str): Start date (YYYY-MM-DD)
        end_date (str): End date (YYYY-MM-DD)
        source (str): Data source ('yfinance', 'alpha_vantage')
        
    Returns:
        pd.DataFrame: Stock data
    """
    if source == 'yfinance':
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=end_date)
            data.reset_index(inplace=True)
            return data
        except Exception as e:
            print(f"Error downloading data from Yahoo Finance: {e}")
            return pd.DataFrame()
    
    elif source == 'alpha_vantage':
        # Placeholder for Alpha Vantage API
        print("Alpha Vantage integration not implemented yet")
        return pd.DataFrame()
    
    else:
        raise ValueError("source must be 'yfinance' or 'alpha_vantage'")

def save_data(data: pd.DataFrame, filepath: str, format: str = 'csv') -> None:
    """
    Save data to file in specified format.
    
    Args:
        data (pd.DataFrame): Data to save
        filepath (str): File path
        format (str): File format ('csv', 'parquet', 'excel')
    """
    if format == 'csv':
        data.to_csv(filepath, index=False)
    elif format == 'parquet':
        data.to_parquet(filepath, index=False)
    elif format == 'excel':
        data.to_excel(filepath, index=False)
    else:
        raise ValueError("format must be 'csv', 'parquet', or 'excel'")

def load_data(filepath: str, format: str = 'csv') -> pd.DataFrame:
    """
    Load data from file.
    
    Args:
        filepath (str): File path
        format (str): File format ('csv', 'parquet', 'excel')
        
    Returns:
        pd.DataFrame: Loaded data
    """
    if format == 'csv':
        return pd.read_csv(filepath)
    elif format == 'parquet':
        return pd.read_parquet(filepath)
    elif format == 'excel':
        return pd.read_excel(filepath)
    else:
        raise ValueError("format must be 'csv', 'parquet', or 'excel'")

def create_date_range(start_date: str, end_date: str, 
                     frequency: str = 'D') -> pd.DatetimeIndex:
    """
    Create date range for time series analysis.
    
    Args:
        start_date (str): Start date
        end_date (str): End date
        frequency (str): Date frequency
        
    Returns:
        pd.DatetimeIndex: Date range
    """
    return pd.date_range(start=start_date, end=end_date, freq=frequency)

def add_business_days(date: datetime, days: int) -> datetime:
    """
    Add business days to a date.
    
    Args:
        date (datetime): Start date
        days (int): Number of business days to add
        
    Returns:
        datetime: New date
    """
    from pandas.tseries.offsets import BDay
    return date + BDay(days)

def calculate_volatility(prices: pd.Series, window: int = 20) -> pd.Series:
    """
    Calculate rolling volatility.
    
    Args:
        prices (pd.Series): Price series
        window (int): Rolling window size
        
    Returns:
        pd.Series: Volatility series
    """
    returns = prices.pct_change()
    volatility = returns.rolling(window=window).std() * np.sqrt(252)
    return volatility

def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sharpe ratio.
    
    Args:
        returns (pd.Series): Return series
        risk_free_rate (float): Risk-free rate
        
    Returns:
        float: Sharpe ratio
    """
    excess_returns = returns.mean() - risk_free_rate
    volatility = returns.std()
    sharpe_ratio = excess_returns / volatility
    return sharpe_ratio

def detect_outliers(data: pd.Series, method: str = 'iqr', 
                   threshold: float = 1.5) -> pd.Series:
    """
    Detect outliers in data.
    
    Args:
        data (pd.Series): Data series
        method (str): Detection method ('iqr', 'zscore')
        threshold (float): Threshold for outlier detection
        
    Returns:
        pd.Series: Boolean series indicating outliers
    """
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        outliers = (data < lower_bound) | (data > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs((data - data.mean()) / data.std())
        outliers = z_scores > threshold
    
    else:
        raise ValueError("method must be 'iqr' or 'zscore'")
    
    return outliers

def remove_outliers(data: pd.DataFrame, columns: List[str], 
                   method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from data.
    
    Args:
        data (pd.DataFrame): Input data
        columns (List[str]): Columns to check for outliers
        method (str): Outlier detection method
        threshold (float): Threshold for outlier detection
        
    Returns:
        pd.DataFrame: Data with outliers removed
    """
    data_clean = data.copy()
    
    for col in columns:
        outliers = detect_outliers(data_clean[col], method=method, threshold=threshold)
        data_clean = data_clean[~outliers]
    
    return data_clean

def create_lag_features(data: pd.DataFrame, columns: List[str], 
                       lags: List[int]) -> pd.DataFrame:
    """
    Create lag features for time series.
    
    Args:
        data (pd.DataFrame): Input data
        columns (List[str]): Columns to create lags for
        lags (List[int]): Lag periods
        
    Returns:
        pd.DataFrame: Data with lag features
    """
    data_lags = data.copy()
    
    for col in columns:
        for lag in lags:
            data_lags[f'{col}_lag_{lag}'] = data_lags[col].shift(lag)
    
    return data_lags

def create_rolling_features(data: pd.DataFrame, columns: List[str], 
                          windows: List[int], functions: List[str] = ['mean', 'std']) -> pd.DataFrame:
    """
    Create rolling window features.
    
    Args:
        data (pd.DataFrame): Input data
        columns (List[str]): Columns to create rolling features for
        windows (List[int]): Window sizes
        functions (List[str]): Aggregation functions
        
    Returns:
        pd.DataFrame: Data with rolling features
    """
    data_rolling = data.copy()
    
    for col in columns:
        for window in windows:
            for func in functions:
                if func == 'mean':
                    data_rolling[f'{col}_rolling_mean_{window}'] = data_rolling[col].rolling(window).mean()
                elif func == 'std':
                    data_rolling[f'{col}_rolling_std_{window}'] = data_rolling[col].rolling(window).std()
                elif func == 'min':
                    data_rolling[f'{col}_rolling_min_{window}'] = data_rolling[col].rolling(window).min()
                elif func == 'max':
                    data_rolling[f'{col}_rolling_max_{window}'] = data_rolling[col].rolling(window).max()
    
    return data_rolling

def plot_correlation_matrix(data: pd.DataFrame, figsize: Tuple[int, int] = (10, 8)) -> None:
    """
    Plot correlation matrix heatmap.
    
    Args:
        data (pd.DataFrame): Input data
        figsize (Tuple[int, int]): Figure size
    """
    plt.figure(figsize=figsize)
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.show()

def plot_time_series(data: pd.DataFrame, columns: List[str], 
                    figsize: Tuple[int, int] = (12, 8)) -> None:
    """
    Plot time series data.
    
    Args:
        data (pd.DataFrame): Input data
        columns (List[str]): Columns to plot
        figsize (Tuple[int, int]): Figure size
    """
    plt.figure(figsize=figsize)
    
    for col in columns:
        plt.plot(data.index, data[col], label=col, alpha=0.7)
    
    plt.title('Time Series Plot')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def get_market_calendar(year: int) -> List[datetime]:
    """
    Get market calendar for a given year (US market holidays).
    
    Args:
        year (int): Year
        
    Returns:
        List[datetime]: List of market holidays
    """
    # This is a simplified version - in practice, you'd use a proper market calendar
    holidays = [
        datetime(year, 1, 1),   # New Year's Day
        datetime(year, 7, 4),   # Independence Day
        datetime(year, 12, 25), # Christmas Day
    ]
    
    return holidays

def validate_data_quality(data: pd.DataFrame) -> Dict:
    """
    Validate data quality and return summary.
    
    Args:
        data (pd.DataFrame): Input data
        
    Returns:
        Dict: Data quality summary
    """
    quality_report = {
        'total_rows': len(data),
        'total_columns': len(data.columns),
        'missing_values': data.isnull().sum().to_dict(),
        'duplicate_rows': data.duplicated().sum(),
        'data_types': data.dtypes.to_dict(),
        'memory_usage': data.memory_usage(deep=True).sum()
    }
    
    return quality_report

def setup_logging(log_file: str = 'stock_forecasting.log', 
                 level: str = 'INFO') -> None:
    """
    Setup logging configuration.
    
    Args:
        log_file (str): Log file path
        level (str): Logging level
    """
    import logging
    
    logging.basicConfig(
        filename=log_file,
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Also log to console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    
    logger = logging.getLogger()
    logger.addHandler(console_handler)

