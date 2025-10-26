"""
Streamlit Web Application for Stock Price Forecasting
====================================================

This is the main Streamlit application for the stock price forecasting project.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import download_stock_data, calculate_volatility
from models.arima import ARIMAModel
from models.lstm import LSTMModel
from models.ensemble import EnsembleModel
from evaluation import calculate_metrics, plot_predictions

# Page configuration
st.set_page_config(
    page_title="Stock Price Forecasting AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Stock Price Forecasting AI</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Stock symbol input
    symbol = st.sidebar.text_input("Stock Symbol", value="AAPL", help="Enter stock symbol (e.g., AAPL, MSFT, GOOGL)")
    
    # Date range
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=pd.to_datetime('2020-01-01'))
    with col2:
        end_date = st.date_input("End Date", value=pd.to_datetime('2023-12-31'))
    
    # Model selection
    st.sidebar.subheader("Model Selection")
    use_arima = st.sidebar.checkbox("ARIMA", value=True)
    use_lstm = st.sidebar.checkbox("LSTM", value=True)
    use_ensemble = st.sidebar.checkbox("Ensemble", value=True)
    
    # Prediction horizon
    prediction_days = st.sidebar.slider("Prediction Days", min_value=1, max_value=30, value=7)
    
    # Main content
    if st.sidebar.button("Run Analysis", type="primary"):
        with st.spinner("Loading data and training models..."):
            run_analysis(symbol, start_date, end_date, use_arima, use_lstm, use_ensemble, prediction_days)
    else:
        show_instructions()

def show_instructions():
    """Show application instructions."""
    st.markdown("""
    ## Welcome to Stock Price Forecasting AI! 🚀
    
    This application uses advanced machine learning techniques to predict stock prices:
    
    ### Features:
    - **ARIMA Model**: Traditional time series forecasting
    - **LSTM Neural Network**: Deep learning for complex patterns
    - **Ensemble Methods**: Combines multiple models for better accuracy
    - **Sentiment Analysis**: Incorporates news and social media sentiment
    
    ### How to Use:
    1. Enter a stock symbol in the sidebar
    2. Select your date range
    3. Choose which models to use
    4. Set prediction horizon
    5. Click "Run Analysis"
    
    ### Example Symbols:
    - AAPL (Apple)
    - MSFT (Microsoft)
    - GOOGL (Google)
    - TSLA (Tesla)
    - AMZN (Amazon)
    """)

def run_analysis(symbol, start_date, end_date, use_arima, use_lstm, use_ensemble, prediction_days):
    """Run the complete analysis pipeline."""
    
    try:
        # Download data
        st.subheader("📊 Data Loading")
        data = download_stock_data(symbol, str(start_date), str(end_date))
        
        if data.empty:
            st.error("No data found for the specified symbol and date range.")
            return
        
        st.success(f"Successfully loaded {len(data)} records for {symbol}")
        
        # Display data overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(data))
        with col2:
            st.metric("Date Range", f"{(end_date - start_date).days} days")
        with col3:
            st.metric("Current Price", f"${data['Close'].iloc[-1]:.2f}")
        with col4:
            price_change = ((data['Close'].iloc[-1] - data['Close'].iloc[-2]) / data['Close'].iloc[-2]) * 100
            st.metric("Daily Change", f"{price_change:.2f}%")
        
        # Plot price chart
        st.subheader("📈 Price Chart")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['Close'],
            mode='lines',
            name='Close Price',
            line=dict(color='blue', width=2)
        ))
        fig.update_layout(
            title=f"{symbol} Stock Price Over Time",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Model training and prediction
        st.subheader("🤖 Model Training and Prediction")
        
        models = {}
        predictions = {}
        
        # ARIMA Model
        if use_arima:
            with st.spinner("Training ARIMA model..."):
                arima_model = ARIMAModel()
                arima_model.fit(data['Close'])
                arima_pred = arima_model.predict(prediction_days)
                models['ARIMA'] = arima_model
                predictions['ARIMA'] = arima_pred
                st.success("ARIMA model trained successfully!")
        
        # LSTM Model
        if use_lstm:
            with st.spinner("Training LSTM model..."):
                lstm_model = LSTMModel(sequence_length=60)
                # Prepare data for LSTM
                X_train, X_test, y_train, y_test = lstm_model.prepare_data(data)
                lstm_model.fit(X_train, y_train, epochs=50, verbose=0)
                lstm_pred = lstm_model.predict_future(X_test[-1], prediction_days)
                models['LSTM'] = lstm_model
                predictions['LSTM'] = lstm_pred
                st.success("LSTM model trained successfully!")
        
        # Ensemble Model
        if use_ensemble and len(models) > 1:
            with st.spinner("Creating ensemble model..."):
                ensemble_model = EnsembleModel(list(models.values()))
                ensemble_pred = ensemble_model.predict(
                    np.array([predictions[model] for model in models.keys()]).T,
                    method='weighted_average'
                )
                predictions['Ensemble'] = ensemble_pred
                st.success("Ensemble model created successfully!")
        
        # Display predictions
        st.subheader("🔮 Predictions")
        
        if predictions:
            # Create prediction comparison chart
            fig = go.Figure()
            
            # Add actual data
            fig.add_trace(go.Scatter(
                x=data.index[-30:],
                y=data['Close'].iloc[-30:],
                mode='lines',
                name='Historical Price',
                line=dict(color='blue', width=2)
            ))
            
            # Add predictions
            future_dates = pd.date_range(start=data.index[-1], periods=prediction_days+1, freq='D')[1:]
            
            for model_name, pred in predictions.items():
                fig.add_trace(go.Scatter(
                    x=future_dates,
                    y=pred,
                    mode='lines+markers',
                    name=f'{model_name} Prediction',
                    line=dict(dash='dash', width=2)
                ))
            
            fig.update_layout(
                title=f"{symbol} Price Predictions",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Prediction summary
            st.subheader("📊 Prediction Summary")
            pred_df = pd.DataFrame({
                'Model': list(predictions.keys()),
                'Next Day Prediction': [pred[0] if len(pred) > 0 else 0 for pred in predictions.values()],
                'Final Prediction': [pred[-1] if len(pred) > 0 else 0 for pred in predictions.values()]
            })
            st.dataframe(pred_df, use_container_width=True)
        
        # Model performance metrics (if we have test data)
        if use_lstm and 'X_test' in locals():
            st.subheader("📈 Model Performance")
            
            # Calculate metrics for LSTM
            lstm_test_pred = lstm_model.predict(X_test)
            metrics = calculate_metrics(y_test, lstm_test_pred)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("RMSE", f"{metrics['rmse']:.4f}")
            with col2:
                st.metric("MAE", f"{metrics['mae']:.4f}")
            with col3:
                st.metric("R²", f"{metrics['r2']:.4f}")
            with col4:
                st.metric("Directional Accuracy", f"{metrics['directional_accuracy']:.2f}%")
        
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.exception(e)

if __name__ == "__main__":
    main()

