"""
ARIMA Model Implementation
=========================

This module contains the ARIMA model for time series forecasting.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class ARIMAModel:
    """
    ARIMA model for stock price forecasting.
    """
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        """
        Initialize ARIMA model.
        
        Args:
            order (Tuple[int, int, int]): ARIMA order (p, d, q)
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.is_fitted = False
        
    def check_stationarity(self, series: pd.Series) -> Dict:
        """
        Check if the time series is stationary.
        
        Args:
            series (pd.Series): Time series data
            
        Returns:
            Dict: Stationarity test results
        """
        result = adfuller(series.dropna())
        
        return {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
    
    def make_stationary(self, series: pd.Series, max_diff: int = 3) -> Tuple[pd.Series, int]:
        """
        Make time series stationary by differencing.
        
        Args:
            series (pd.Series): Time series data
            max_diff (int): Maximum number of differences
            
        Returns:
            Tuple[pd.Series, int]: Stationary series and number of differences
        """
        current_series = series.copy()
        diff_count = 0
        
        for i in range(max_diff):
            test_result = self.check_stationarity(current_series)
            if test_result['is_stationary']:
                break
            current_series = current_series.diff().dropna()
            diff_count += 1
            
        return current_series, diff_count
    
    def find_optimal_order(self, series: pd.Series, max_p: int = 5, 
                          max_q: int = 5) -> Tuple[int, int, int]:
        """
        Find optimal ARIMA order using AIC.
        
        Args:
            series (pd.Series): Time series data
            max_p (int): Maximum AR order
            max_q (int): Maximum MA order
            
        Returns:
            Tuple[int, int, int]: Optimal (p, d, q) order
        """
        best_aic = float('inf')
        best_order = (0, 0, 0)
        
        # Make series stationary
        stationary_series, d = self.make_stationary(series)
        
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted_model = model.fit()
                    aic = fitted_model.aic
                    
                    if aic < best_aic:
                        best_aic = aic
                        best_order = (p, d, q)
                except:
                    continue
                    
        return best_order
    
    def fit(self, data: pd.Series, auto_order: bool = True) -> None:
        """
        Fit ARIMA model to data.
        
        Args:
            data (pd.Series): Time series data
            auto_order (bool): Whether to automatically find optimal order
        """
        if auto_order:
            self.order = self.find_optimal_order(data)
            print(f"Optimal ARIMA order: {self.order}")
        
        self.model = ARIMA(data, order=self.order)
        self.fitted_model = self.model.fit()
        self.is_fitted = True
        
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Make predictions using fitted model.
        
        Args:
            steps (int): Number of steps to predict
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        forecast = self.fitted_model.forecast(steps=steps)
        return forecast
    
    def get_model_summary(self) -> str:
        """
        Get model summary.
        
        Returns:
            str: Model summary
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting summary")
            
        return str(self.fitted_model.summary())
    
    def plot_diagnostics(self) -> None:
        """
        Plot model diagnostics.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting diagnostics")
            
        self.fitted_model.plot_diagnostics(figsize=(12, 8))
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str) -> None:
        """
        Save fitted model.
        
        Args:
            filepath (str): Path to save model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.fitted_model, f)
    
    def load_model(self, filepath: str) -> None:
        """
        Load saved model.
        
        Args:
            filepath (str): Path to saved model
        """
        import pickle
        with open(filepath, 'rb') as f:
            self.fitted_model = pickle.load(f)
        self.is_fitted = True

