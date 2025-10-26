"""
Data Preprocessing Module
========================

This module contains functions for data cleaning, feature engineering,
and data preparation for machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean stock data by handling missing values and outliers.
    
    Args:
        df (pd.DataFrame): Raw stock data
        
    Returns:
        pd.DataFrame: Cleaned data
    """
    # Create a copy to avoid modifying original data
    df_clean = df.copy()
    
    # Handle missing values
    df_clean = df_clean.fillna(method='ffill')  # Forward fill
    df_clean = df_clean.fillna(method='bfill')  # Backward fill for any remaining NaN
    
    # Remove any remaining rows with NaN values
    df_clean = df_clean.dropna()
    
    return df_clean

def create_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create technical indicators for stock data.
    
    Args:
        df (pd.DataFrame): Stock data
        
    Returns:
        pd.DataFrame: Data with technical indicators
    """
    df_indicators = df.copy()
    
    # Moving averages
    df_indicators['MA_5'] = df_indicators['Close'].rolling(window=5).mean()
    df_indicators['MA_10'] = df_indicators['Close'].rolling(window=10).mean()
    df_indicators['MA_20'] = df_indicators['Close'].rolling(window=20).mean()
    df_indicators['MA_50'] = df_indicators['Close'].rolling(window=50).mean()
    
    # Exponential moving averages
    df_indicators['EMA_12'] = df_indicators['Close'].ewm(span=12).mean()
    df_indicators['EMA_26'] = df_indicators['Close'].ewm(span=26).mean()
    
    # MACD
    df_indicators['MACD'] = df_indicators['EMA_12'] - df_indicators['EMA_26']
    df_indicators['MACD_Signal'] = df_indicators['MACD'].ewm(span=9).mean()
    df_indicators['MACD_Histogram'] = df_indicators['MACD'] - df_indicators['MACD_Signal']
    
    # RSI
    delta = df_indicators['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_indicators['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df_indicators['BB_Middle'] = df_indicators['Close'].rolling(window=20).mean()
    bb_std = df_indicators['Close'].rolling(window=20).std()
    df_indicators['BB_Upper'] = df_indicators['BB_Middle'] + (bb_std * 2)
    df_indicators['BB_Lower'] = df_indicators['BB_Middle'] - (bb_std * 2)
    
    # Volatility
    df_indicators['Volatility'] = df_indicators['Close'].rolling(window=20).std()
    
    # Price change
    df_indicators['Price_Change'] = df_indicators['Close'].pct_change()
    
    # Volume indicators
    df_indicators['Volume_MA'] = df_indicators['Volume'].rolling(window=20).mean()
    df_indicators['Volume_Ratio'] = df_indicators['Volume'] / df_indicators['Volume_MA']
    
    return df_indicators

def create_lag_features(df: pd.DataFrame, lags: List[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
    """
    Create lag features for time series prediction.
    
    Args:
        df (pd.DataFrame): Stock data
        lags (List[int]): List of lag periods
        
    Returns:
        pd.DataFrame: Data with lag features
    """
    df_lags = df.copy()
    
    for lag in lags:
        df_lags[f'Close_lag_{lag}'] = df_lags['Close'].shift(lag)
        df_lags[f'Volume_lag_{lag}'] = df_lags['Volume'].shift(lag)
        df_lags[f'Returns_lag_{lag}'] = df_lags['Close'].pct_change().shift(lag)
    
    return df_lags

def create_rolling_features(df: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
    """
    Create rolling window features.
    
    Args:
        df (pd.DataFrame): Stock data
        windows (List[int]): List of window sizes
        
    Returns:
        pd.DataFrame: Data with rolling features
    """
    df_rolling = df.copy()
    
    for window in windows:
        df_rolling[f'Close_mean_{window}'] = df_rolling['Close'].rolling(window=window).mean()
        df_rolling[f'Close_std_{window}'] = df_rolling['Close'].rolling(window=window).std()
        df_rolling[f'Close_min_{window}'] = df_rolling['Close'].rolling(window=window).min()
        df_rolling[f'Close_max_{window}'] = df_rolling['Close'].rolling(window=window).max()
        df_rolling[f'Volume_mean_{window}'] = df_rolling['Volume'].rolling(window=window).mean()
    
    return df_rolling

def prepare_ml_data(df: pd.DataFrame, target_col: str = 'Close', 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """
    Prepare data for machine learning models.
    
    Args:
        df (pd.DataFrame): Processed stock data
        target_col (str): Target column name
        test_size (float): Test set size
        random_state (int): Random state for reproducibility
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    # Remove rows with NaN values
    df_clean = df.dropna()
    
    # Separate features and target
    feature_cols = [col for col in df_clean.columns if col != target_col]
    X = df_clean[feature_cols]
    y = df_clean[target_col]
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )
    
    return X_train, X_test, y_train, y_test

def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                  scaler_type: str = 'standard') -> Tuple:
    """
    Scale features for machine learning.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Test features
        scaler_type (str): Type of scaler ('standard' or 'minmax')
        
    Returns:
        Tuple: Scaled X_train, X_test, and scaler object
    """
    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("scaler_type must be 'standard' or 'minmax'")
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler

def create_sequences(data: np.ndarray, seq_length: int = 60) -> Tuple:
    """
    Create sequences for LSTM models.
    
    Args:
        data (np.ndarray): Input data
        seq_length (int): Sequence length
        
    Returns:
        Tuple: X, y sequences
    """
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i])
    return np.array(X), np.array(y)

