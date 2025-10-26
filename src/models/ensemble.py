"""
Ensemble Model Implementation
============================

This module contains ensemble methods that combine multiple models
for improved stock price forecasting accuracy.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from sklearn.ensemble import VotingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class EnsembleModel:
    """
    Ensemble model that combines multiple forecasting models.
    """
    
    def __init__(self, models: List, weights: Optional[List[float]] = None):
        """
        Initialize ensemble model.
        
        Args:
            models (List): List of trained models
            weights (Optional[List[float]]): Weights for each model
        """
        self.models = models
        self.weights = weights if weights else [1.0 / len(models)] * len(models)
        self.is_fitted = False
        
    def weighted_average_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make weighted average predictions.
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Weighted average predictions
        """
        predictions = []
        
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X)
            elif hasattr(model, 'forecast'):
                pred = model.forecast(len(X))
            else:
                raise ValueError(f"Model {type(model)} does not have predict or forecast method")
            
            predictions.append(pred)
        
        # Calculate weighted average
        weighted_pred = np.zeros_like(predictions[0])
        for i, (pred, weight) in enumerate(zip(predictions, self.weights)):
            weighted_pred += weight * pred
        
        return weighted_pred
    
    def voting_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make voting-based predictions.
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Voting predictions
        """
        predictions = []
        
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X)
            elif hasattr(model, 'forecast'):
                pred = model.forecast(len(X))
            else:
                raise ValueError(f"Model {type(model)} does not have predict or forecast method")
            
            predictions.append(pred)
        
        # Simple voting (average)
        voting_pred = np.mean(predictions, axis=0)
        return voting_pred
    
    def stacking_predict(self, X: np.ndarray, meta_model) -> np.ndarray:
        """
        Make stacking-based predictions.
        
        Args:
            X (np.ndarray): Input features
            meta_model: Meta-learner model
            
        Returns:
            np.ndarray: Stacking predictions
        """
        # Get base model predictions
        base_predictions = []
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X)
            elif hasattr(model, 'forecast'):
                pred = model.forecast(len(X))
            else:
                raise ValueError(f"Model {type(model)} does not have predict or forecast method")
            
            base_predictions.append(pred)
        
        # Stack predictions
        stacked_features = np.column_stack(base_predictions)
        
        # Make meta-model prediction
        meta_pred = meta_model.predict(stacked_features)
        return meta_pred
    
    def fit_meta_model(self, X_train: np.ndarray, y_train: np.ndarray,
                      meta_model_type: str = 'linear') -> None:
        """
        Fit meta-model for stacking.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            meta_model_type (str): Type of meta-model
        """
        # Get base model predictions on training data
        base_predictions = []
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X_train)
            elif hasattr(model, 'forecast'):
                pred = model.forecast(len(X_train))
            else:
                raise ValueError(f"Model {type(model)} does not have predict or forecast method")
            
            base_predictions.append(pred)
        
        # Stack predictions
        stacked_features = np.column_stack(base_predictions)
        
        # Create and fit meta-model
        if meta_model_type == 'linear':
            self.meta_model = LinearRegression()
        elif meta_model_type == 'random_forest':
            self.meta_model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError("meta_model_type must be 'linear' or 'random_forest'")
        
        self.meta_model.fit(stacked_features, y_train)
        self.is_fitted = True
    
    def predict(self, X: np.ndarray, method: str = 'weighted_average') -> np.ndarray:
        """
        Make ensemble predictions.
        
        Args:
            X (np.ndarray): Input features
            method (str): Ensemble method ('weighted_average', 'voting', 'stacking')
            
        Returns:
            np.ndarray: Ensemble predictions
        """
        if method == 'weighted_average':
            return self.weighted_average_predict(X)
        elif method == 'voting':
            return self.voting_predict(X)
        elif method == 'stacking':
            if not self.is_fitted:
                raise ValueError("Meta-model must be fitted before stacking prediction")
            return self.stacking_predict(X, self.meta_model)
        else:
            raise ValueError("method must be 'weighted_average', 'voting', or 'stacking'")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, 
                method: str = 'weighted_average') -> Dict:
        """
        Evaluate ensemble model performance.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test targets
            method (str): Ensemble method
            
        Returns:
            Dict: Evaluation metrics
        """
        predictions = self.predict(X_test, method=method)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape
        }
    
    def get_model_weights(self, X_val: np.ndarray, y_val: np.ndarray) -> List[float]:
        """
        Calculate optimal weights for models based on validation performance.
        
        Args:
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation targets
            
        Returns:
            List[float]: Optimal weights
        """
        model_errors = []
        
        for model in self.models:
            if hasattr(model, 'predict'):
                pred = model.predict(X_val)
            elif hasattr(model, 'forecast'):
                pred = model.forecast(len(X_val))
            else:
                raise ValueError(f"Model {type(model)} does not have predict or forecast method")
            
            error = mean_squared_error(y_val, pred)
            model_errors.append(error)
        
        # Calculate weights inversely proportional to errors
        total_error = sum(model_errors)
        weights = [(total_error - error) / total_error for error in model_errors]
        
        # Normalize weights
        weight_sum = sum(weights)
        weights = [w / weight_sum for w in weights]
        
        return weights
    
    def optimize_weights(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """
        Optimize model weights based on validation performance.
        
        Args:
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation targets
        """
        self.weights = self.get_model_weights(X_val, y_val)
        print(f"Optimized weights: {self.weights}")
    
    def add_model(self, model, weight: float = None) -> None:
        """
        Add a new model to the ensemble.
        
        Args:
            model: New model to add
            weight (float): Weight for the new model
        """
        self.models.append(model)
        
        if weight is None:
            # Equal weight
            weight = 1.0 / len(self.models)
        
        # Adjust existing weights
        adjustment_factor = (len(self.models) - 1) / len(self.models)
        self.weights = [w * adjustment_factor for w in self.weights]
        self.weights.append(weight)
    
    def remove_model(self, index: int) -> None:
        """
        Remove a model from the ensemble.
        
        Args:
            index (int): Index of model to remove
        """
        if 0 <= index < len(self.models):
            del self.models[index]
            del self.weights[index]
            
            # Renormalize weights
            total_weight = sum(self.weights)
            self.weights = [w / total_weight for w in self.weights]

