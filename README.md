# Stock Price Forecasting AI

A comprehensive machine learning project for stock price forecasting using multiple approaches including ARIMA, LSTM, sentiment analysis, and ensemble methods.

## 🚀 Project Overview

This capstone project implements various machine learning techniques to predict stock prices, combining traditional time series analysis with modern deep learning approaches and sentiment analysis from news and social media.

## 📁 Project Structure

```
stock-price-forecasting-ai/
│
├── data/                      # Raw and processed datasets
│   ├── raw/                   # Original data files
│   └── processed/             # Cleaned and engineered data
│
├── src/                       # Core source code
│   ├── __init__.py
│   ├── eda.py                 # Exploratory Data Analysis
│   ├── preprocessing.py       # Data cleaning & feature engineering
│   ├── models/                # Model implementations
│   │   ├── arima.py          # ARIMA time series model
│   │   ├── lstm.py           # LSTM neural network
│   │   ├── sentiment.py      # Sentiment analysis model
│   │   └── ensemble.py       # Ensemble methods
│   ├── evaluation.py         # Model evaluation metrics
│   └── utils.py               # Helper functions
│
├── notebooks/                 # Jupyter notebooks for prototyping
│   ├── EDA.ipynb            # Exploratory data analysis
│   └── Model_Comparison.ipynb # Model comparison and results
│
├── app/                      # Streamlit web application
│   ├── main.py              # Main app file
│   └── components/          # UI components
│
├── dashboard/               # PowerBI dashboard files
│   └── powerbi.pbix        # PowerBI dashboard
│
├── models/                  # Saved model artifacts
│   ├── arima_model.pkl     # Trained ARIMA model
│   ├── lstm_model.h5       # Trained LSTM model
│   └── sentiment_model.pt  # Trained sentiment model
│
├── docs/                    # Documentation and reports
│   ├── Capstone_Report.pdf # Final project report
│   ├── Presentation_Slides.pptx # Presentation slides
│   └── README.md           # This file
│
├── tests/                   # Unit tests
│   ├── test_eda.py         # EDA tests
│   └── test_models.py      # Model tests
│
├── .gitignore              # Git ignore file
├── requirements.txt        # Python dependencies
└── README.md              # Project documentation
```

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd stock-price-forecasting-ai
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

## 📊 Data Sources

- **Stock Data:** Yahoo Finance, Alpha Vantage
- **News Data:** NewsAPI, RSS feeds
- **Social Media:** Twitter API, Reddit API
- **Economic Indicators:** FRED API

## 🤖 Models Implemented

### 1. ARIMA (AutoRegressive Integrated Moving Average)
- Traditional time series forecasting
- Automatic parameter selection
- Stationarity testing and transformation

### 2. LSTM (Long Short-Term Memory)
- Deep learning approach for sequence prediction
- Multiple LSTM layers with dropout
- Sequence-to-one and sequence-to-sequence architectures

### 3. Sentiment Analysis
- News sentiment analysis using BERT
- Social media sentiment tracking
- Sentiment-based feature engineering

### 4. Ensemble Methods
- Weighted average of multiple models
- Voting-based predictions
- Stacking with meta-learners

## 📈 Features

- **Data Collection:** Automated data fetching from multiple sources
- **Feature Engineering:** Technical indicators, lag features, rolling statistics
- **Model Training:** Multiple ML approaches with hyperparameter tuning
- **Evaluation:** Comprehensive metrics (RMSE, MAE, MAPE, directional accuracy)
- **Visualization:** Interactive plots and dashboards
- **Web App:** Streamlit-based user interface
- **API:** RESTful API for model predictions

## 🚀 Usage

### 1. Data Collection and Preprocessing
```python
from src.utils import download_stock_data
from src.preprocessing import clean_data, create_technical_indicators

# Download data
data = download_stock_data('AAPL', '2020-01-01', '2023-01-01')

# Clean and engineer features
clean_data = clean_data(data)
features = create_technical_indicators(clean_data)
```

### 2. Model Training
```python
from src.models.arima import ARIMAModel
from src.models.lstm import LSTMModel

# Train ARIMA model
arima = ARIMAModel()
arima.fit(data['Close'])

# Train LSTM model
lstm = LSTMModel()
lstm.fit(X_train, y_train)
```

### 3. Model Evaluation
```python
from src.evaluation import calculate_metrics, plot_predictions

# Evaluate model
metrics = calculate_metrics(y_true, y_pred)
plot_predictions(y_true, y_pred)
```

### 4. Run Web Application
```bash
streamlit run app/main.py
```

## 📊 Evaluation Metrics

- **RMSE:** Root Mean Square Error
- **MAE:** Mean Absolute Error
- **MAPE:** Mean Absolute Percentage Error
- **R²:** Coefficient of determination
- **Directional Accuracy:** Percentage of correct direction predictions

## 🔧 Configuration

### Environment Variables
```bash
# API Keys
NEWS_API_KEY=your_news_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
TWITTER_API_KEY=your_twitter_api_key

# Model Settings
SEQUENCE_LENGTH=60
TRAIN_TEST_SPLIT=0.8
```

## 📝 Notebooks

1. **EDA.ipynb:** Exploratory data analysis and visualization
2. **Model_Comparison.ipynb:** Model training, evaluation, and comparison

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

## 📈 Results

The project demonstrates the effectiveness of combining multiple approaches:
- **ARIMA:** Good for linear trends and seasonality
- **LSTM:** Excellent for capturing non-linear patterns
- **Sentiment Analysis:** Provides market sentiment context
- **Ensemble:** Combines strengths of individual models

## 🚀 Deployment

### Local Deployment
```bash
# Run Streamlit app
streamlit run app/main.py

# Run API server
uvicorn app.api:app --reload
```

### Cloud Deployment
- **Streamlit Cloud:** For web application
- **AWS/GCP/Azure:** For scalable API deployment
- **Docker:** Containerized deployment

## 📚 Documentation

- **API Documentation:** Available at `/docs` when running the API
- **Model Documentation:** See individual model files
- **User Guide:** Available in the `docs/` folder

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- Yahoo Finance for stock data
- Hugging Face for pre-trained models
- Streamlit for the web framework
- The open-source community for various libraries

## 📞 Contact

- **Email:** your.email@example.com
- **LinkedIn:** [Your LinkedIn](https://linkedin.com/in/yourprofile)
- **GitHub:** [Your GitHub](https://github.com/yourusername)

---

**Note:** This is a capstone project for educational purposes. Always do your own research before making investment decisions.

