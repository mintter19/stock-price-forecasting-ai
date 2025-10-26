"""
LSTM Model Implementation
=========================

This module contains the LSTM model for stock price forecasting.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

class LSTMModel:
    """
    LSTM model for stock price forecasting.
    """
    
    def __init__(self, sequence_length: int = 60, n_features: int = 1):
        """
        Initialize LSTM model.
        
        Args:
            sequence_length (int): Length of input sequences
            n_features (int): Number of features
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_fitted = False
        
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data (np.ndarray): Input data
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: X, y sequences
        """
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def build_model(self, lstm_units: List[int] = [50, 50], 
                   dropout_rate: float = 0.2) -> None:
        """
        Build LSTM model architecture.
        
        Args:
            lstm_units (List[int]): Number of units in each LSTM layer
            dropout_rate (float): Dropout rate
        """
        self.model = Sequential()
        
        # First LSTM layer
        self.model.add(LSTM(
            units=lstm_units[0],
            return_sequences=True,
            input_shape=(self.sequence_length, self.n_features)
        ))
        self.model.add(Dropout(dropout_rate))
        
        # Additional LSTM layers
        for units in lstm_units[1:]:
            self.model.add(LSTM(units=units, return_sequences=True))
            self.model.add(Dropout(dropout_rate))
        
        # Final LSTM layer
        self.model.add(LSTM(units=lstm_units[-1], return_sequences=False))
        self.model.add(Dropout(dropout_rate))
        
        # Dense output layer
        self.model.add(Dense(units=1))
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
    
    def prepare_data(self, data: pd.DataFrame, target_col: str = 'Close',
                    feature_cols: Optional[List[str]] = None) -> Tuple:
        """
        Prepare data for LSTM training.
        
        Args:
            data (pd.DataFrame): Input data
            target_col (str): Target column name
            feature_cols (Optional[List[str]]): Feature columns
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        if feature_cols is None:
            feature_cols = [target_col]
        
        # Select features
        df_features = data[feature_cols].values
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(df_features)
        
        # Create sequences
        X, y = self.create_sequences(scaled_data)
        
        # Split data
        split_index = int(len(X) * 0.8)
        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]
        
        return X_train, X_test, y_train, y_test
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
           X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
           epochs: int = 100, batch_size: int = 32, verbose: int = 1) -> None:
        """
        Fit LSTM model to training data.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            X_val (Optional[np.ndarray]): Validation features
            y_val (Optional[np.ndarray]): Validation targets
            epochs (int): Number of epochs
            batch_size (int): Batch size
            verbose (int): Verbosity level
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint('best_lstm_model.h5', monitor='val_loss', 
                          save_best_only=True, verbose=1)
        ]
        
        # Fit model
        if X_val is not None and y_val is not None:
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=verbose
            )
        else:
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
        
        self.is_fitted = True
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using fitted model.
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = self.model.predict(X)
        return predictions
    
    def predict_future(self, last_sequence: np.ndarray, steps: int = 1) -> np.ndarray:
        """
        Predict future values.
        
        Args:
            last_sequence (np.ndarray): Last known sequence
            steps (int): Number of steps to predict
            
        Returns:
            np.ndarray: Future predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            pred = self.model.predict(current_sequence.reshape(1, -1, 1))
            predictions.append(pred[0, 0])
            
            # Update sequence for next prediction
            current_sequence = np.append(current_sequence[1:], pred[0, 0])
        
        return np.array(predictions)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test targets
            
        Returns:
            Dict: Evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        predictions = self.predict(X_test)
        
        # Calculate metrics
        mse = np.mean((predictions - y_test) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - y_test))
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape
        }
    
    def save_model(self, filepath: str) -> None:
        """
        Save model and scaler.
        
        Args:
            filepath (str): Path to save model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        # Save model
        self.model.save(filepath)
        
        # Save scaler
        import pickle
        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
    
    def load_model(self, filepath: str) -> None:
        """
        Load saved model and scaler.
        
        Args:
            filepath (str): Path to saved model
        """
        # Load model
        self.model = tf.keras.models.load_model(filepath)
        
        # Load scaler
        import pickle
        scaler_path = filepath.replace('.h5', '_scaler.pkl')
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.is_fitted = True

