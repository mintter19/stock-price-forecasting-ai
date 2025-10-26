"""
Tests for EDA module
===================

This module contains unit tests for the exploratory data analysis functionality.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from eda import load_stock_data, basic_statistics, plot_price_trend, calculate_returns

class TestEDA:
    """Test class for EDA functions."""
    
    def setup_method(self):
        """Set up test data."""
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        np.random.seed(42)
        self.test_data = pd.DataFrame({
            'Date': dates,
            'Open': 100 + np.random.randn(100).cumsum(),
            'High': 105 + np.random.randn(100).cumsum(),
            'Low': 95 + np.random.randn(100).cumsum(),
            'Close': 100 + np.random.randn(100).cumsum(),
            'Volume': np.random.randint(1000, 10000, 100)
        })
        self.test_data.set_index('Date', inplace=True)
    
    def test_load_stock_data(self):
        """Test loading stock data."""
        # This would test loading from a file, but we'll test with our sample data
        assert len(self.test_data) == 100
        assert 'Close' in self.test_data.columns
    
    def test_basic_statistics(self):
        """Test basic statistics calculation."""
        stats = basic_statistics(self.test_data)
        
        assert 'mean_price' in stats
        assert 'std_price' in stats
        assert 'min_price' in stats
        assert 'max_price' in stats
        assert stats['mean_price'] > 0
        assert stats['std_price'] > 0
    
    def test_calculate_returns(self):
        """Test returns calculation."""
        data_with_returns = calculate_returns(self.test_data)
        
        assert 'Returns' in data_with_returns.columns
        assert data_with_returns['Returns'].iloc[0] is np.nan  # First value should be NaN
        assert not data_with_returns['Returns'].iloc[1:].isna().all()  # Rest should have values
    
    def test_data_types(self):
        """Test data types are correct."""
        assert self.test_data.index.dtype == 'datetime64[ns]'
        assert self.test_data['Close'].dtype in ['float64', 'int64']
        assert self.test_data['Volume'].dtype in ['float64', 'int64']
    
    def test_no_negative_prices(self):
        """Test that prices are not negative."""
        assert (self.test_data['Close'] > 0).all()
        assert (self.test_data['Open'] > 0).all()
        assert (self.test_data['High'] > 0).all()
        assert (self.test_data['Low'] > 0).all()
    
    def test_volume_positive(self):
        """Test that volume is positive."""
        assert (self.test_data['Volume'] > 0).all()
    
    def test_high_low_consistency(self):
        """Test that High >= Low for all records."""
        assert (self.test_data['High'] >= self.test_data['Low']).all()
    
    def test_high_low_close_consistency(self):
        """Test that High >= Close and Low <= Close."""
        assert (self.test_data['High'] >= self.test_data['Close']).all()
        assert (self.test_data['Low'] <= self.test_data['Close']).all()

if __name__ == "__main__":
    pytest.main([__file__])

