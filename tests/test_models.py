"""
Tests for Model modules
======================

This module contains unit tests for the machine learning models.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.arima import ARIMAModel
from models.lstm import LSTMModel
from models.ensemble import EnsembleModel

class TestARIMAModel:
    """Test class for ARIMA model."""
    
    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        # Create a simple time series with trend
        trend = np.linspace(100, 120, 100)
        noise = np.random.randn(100) * 2
        self.test_data = pd.Series(trend + noise, index=dates)
    
    def test_arima_initialization(self):
        """Test ARIMA model initialization."""
        model = ARIMAModel(order=(1, 1, 1))
        assert model.order == (1, 1, 1)
        assert not model.is_fitted
    
    def test_stationarity_check(self):
        """Test stationarity checking."""
        model = ARIMAModel()
        result = model.check_stationarity(self.test_data)
        
        assert 'adf_statistic' in result
        assert 'p_value' in result
        assert 'is_stationary' in result
        assert isinstance(result['is_stationary'], bool)
    
    def test_arima_fit(self):
        """Test ARIMA model fitting."""
        model = ARIMAModel(order=(1, 1, 1))
        model.fit(self.test_data)
        
        assert model.is_fitted
        assert model.fitted_model is not None
    
    def test_arima_predict(self):
        """Test ARIMA model prediction."""
        model = ARIMAModel(order=(1, 1, 1))
        model.fit(self.test_data)
        
        predictions = model.predict(steps=5)
        assert len(predictions) == 5
        assert not np.isnan(predictions).any()

class TestLSTMModel:
    """Test class for LSTM model."""
    
    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        # Create sample data
        dates = pd.date_range('2020-01-01', periods=200, freq='D')
        trend = np.linspace(100, 120, 200)
        noise = np.random.randn(200) * 2
        self.test_data = pd.DataFrame({
            'Close': trend + noise,
            'Volume': np.random.randint(1000, 10000, 200)
        }, index=dates)
    
    def test_lstm_initialization(self):
        """Test LSTM model initialization."""
        model = LSTMModel(sequence_length=60, n_features=1)
        assert model.sequence_length == 60
        assert model.n_features == 1
        assert not model.is_fitted
    
    def test_create_sequences(self):
        """Test sequence creation."""
        model = LSTMModel(sequence_length=10)
        data = np.random.randn(100)
        X, y = model.create_sequences(data)
        
        assert len(X) == 90  # 100 - 10
        assert len(y) == 90
        assert X.shape[1] == 10  # sequence length
        assert X.shape[0] == y.shape[0]
    
    def test_prepare_data(self):
        """Test data preparation for LSTM."""
        model = LSTMModel(sequence_length=60)
        X_train, X_test, y_train, y_test = model.prepare_data(self.test_data)
        
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(y_train) > 0
        assert len(y_test) > 0
        assert X_train.shape[0] == y_train.shape[0]
        assert X_test.shape[0] == y_test.shape[0]

class TestEnsembleModel:
    """Test class for Ensemble model."""
    
    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        self.X_test = np.random.randn(100, 5)
        self.y_test = np.random.randn(100)
        
        # Create mock models
        class MockModel:
            def predict(self, X):
                return np.random.randn(X.shape[0])
        
        self.mock_models = [MockModel() for _ in range(3)]
    
    def test_ensemble_initialization(self):
        """Test ensemble model initialization."""
        ensemble = EnsembleModel(self.mock_models)
        assert len(ensemble.models) == 3
        assert len(ensemble.weights) == 3
        assert sum(ensemble.weights) == pytest.approx(1.0, abs=1e-6)
    
    def test_weighted_average_predict(self):
        """Test weighted average prediction."""
        ensemble = EnsembleModel(self.mock_models)
        predictions = ensemble.weighted_average_predict(self.X_test)
        
        assert len(predictions) == len(self.X_test)
        assert not np.isnan(predictions).any()
    
    def test_voting_predict(self):
        """Test voting prediction."""
        ensemble = EnsembleModel(self.mock_models)
        predictions = ensemble.voting_predict(self.X_test)
        
        assert len(predictions) == len(self.X_test)
        assert not np.isnan(predictions).any()
    
    def test_add_model(self):
        """Test adding a model to ensemble."""
        ensemble = EnsembleModel(self.mock_models[:2])
        original_count = len(ensemble.models)
        
        class NewMockModel:
            def predict(self, X):
                return np.random.randn(X.shape[0])
        
        ensemble.add_model(NewMockModel())
        assert len(ensemble.models) == original_count + 1
        assert len(ensemble.weights) == original_count + 1
    
    def test_remove_model(self):
        """Test removing a model from ensemble."""
        ensemble = EnsembleModel(self.mock_models)
        original_count = len(ensemble.models)
        
        ensemble.remove_model(0)
        assert len(ensemble.models) == original_count - 1
        assert len(ensemble.weights) == original_count - 1

if __name__ == "__main__":
    pytest.main([__file__])

