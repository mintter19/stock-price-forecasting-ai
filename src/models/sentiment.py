"""
Sentiment Analysis Model
========================

This module contains sentiment analysis functionality for stock price forecasting
using news and social media data.
"""

import pandas as pd
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import requests
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

class SentimentModel:
    """
    Sentiment analysis model for stock price forecasting.
    """
    
    def __init__(self, model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment"):
        """
        Initialize sentiment analysis model.
        
        Args:
            model_name (str): Hugging Face model name for sentiment analysis
        """
        self.model_name = model_name
        self.sentiment_pipeline = None
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        
    def load_model(self) -> None:
        """
        Load sentiment analysis model.
        """
        try:
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                return_all_scores=True
            )
            self.is_loaded = True
            print(f"Sentiment model loaded: {self.model_name}")
        except Exception as e:
            print(f"Error loading sentiment model: {e}")
            # Fallback to a simpler model
            self.sentiment_pipeline = pipeline("sentiment-analysis")
            self.is_loaded = True
    
    def analyze_text_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of a single text.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict: Sentiment analysis results
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            results = self.sentiment_pipeline(text)
            
            # Extract sentiment scores
            sentiment_scores = {}
            for result in results:
                sentiment_scores[result['label']] = result['score']
            
            # Determine overall sentiment
            if 'POSITIVE' in sentiment_scores and 'NEGATIVE' in sentiment_scores:
                if sentiment_scores['POSITIVE'] > sentiment_scores['NEGATIVE']:
                    overall_sentiment = 'POSITIVE'
                    confidence = sentiment_scores['POSITIVE']
                else:
                    overall_sentiment = 'NEGATIVE'
                    confidence = sentiment_scores['NEGATIVE']
            else:
                # Handle different label formats
                best_result = max(results, key=lambda x: x['score'])
                overall_sentiment = best_result['label']
                confidence = best_result['score']
            
            return {
                'sentiment': overall_sentiment,
                'confidence': confidence,
                'scores': sentiment_scores
            }
        except Exception as e:
            print(f"Error analyzing sentiment: {e}")
            return {
                'sentiment': 'NEUTRAL',
                'confidence': 0.5,
                'scores': {}
            }
    
    def analyze_batch_sentiment(self, texts: List[str]) -> List[Dict]:
        """
        Analyze sentiment for a batch of texts.
        
        Args:
            texts (List[str]): List of texts to analyze
            
        Returns:
            List[Dict]: List of sentiment analysis results
        """
        results = []
        for text in texts:
            result = self.analyze_text_sentiment(text)
            results.append(result)
        return results
    
    def get_news_sentiment(self, symbol: str, api_key: str, 
                          days_back: int = 7) -> pd.DataFrame:
        """
        Get news sentiment for a stock symbol.
        
        Args:
            symbol (str): Stock symbol
            api_key (str): News API key
            days_back (int): Number of days to look back
            
        Returns:
            pd.DataFrame: News sentiment data
        """
        # This is a placeholder implementation
        # In practice, you would use a real news API like NewsAPI, Alpha Vantage, etc.
        
        # Example implementation with NewsAPI
        url = f"https://newsapi.org/v2/everything"
        params = {
            'q': f"{symbol} stock",
            'apiKey': api_key,
            'from': pd.Timestamp.now() - pd.Timedelta(days=days_back),
            'to': pd.Timestamp.now(),
            'sortBy': 'publishedAt',
            'language': 'en'
        }
        
        try:
            response = requests.get(url, params=params)
            data = response.json()
            
            if data['status'] == 'ok':
                articles = data['articles']
                news_data = []
                
                for article in articles:
                    title = article['title']
                    description = article['description']
                    content = f"{title} {description}"
                    
                    sentiment = self.analyze_text_sentiment(content)
                    
                    news_data.append({
                        'date': pd.to_datetime(article['publishedAt']),
                        'title': title,
                        'sentiment': sentiment['sentiment'],
                        'confidence': sentiment['confidence'],
                        'url': article['url']
                    })
                
                return pd.DataFrame(news_data)
            else:
                print(f"News API error: {data.get('message', 'Unknown error')}")
                return pd.DataFrame()
                
        except Exception as e:
            print(f"Error fetching news: {e}")
            return pd.DataFrame()
    
    def calculate_sentiment_score(self, sentiment_data: pd.DataFrame) -> float:
        """
        Calculate overall sentiment score from sentiment data.
        
        Args:
            sentiment_data (pd.DataFrame): Sentiment analysis results
            
        Returns:
            float: Overall sentiment score (-1 to 1)
        """
        if sentiment_data.empty:
            return 0.0
        
        # Map sentiment labels to scores
        sentiment_mapping = {
            'POSITIVE': 1.0,
            'NEGATIVE': -1.0,
            'NEUTRAL': 0.0
        }
        
        # Calculate weighted average sentiment
        sentiment_data['sentiment_score'] = sentiment_data['sentiment'].map(sentiment_mapping)
        sentiment_data['weighted_score'] = sentiment_data['sentiment_score'] * sentiment_data['confidence']
        
        overall_score = sentiment_data['weighted_score'].mean()
        return overall_score
    
    def get_social_media_sentiment(self, symbol: str, platform: str = 'twitter') -> pd.DataFrame:
        """
        Get social media sentiment for a stock symbol.
        
        Args:
            symbol (str): Stock symbol
            platform (str): Social media platform
            
        Returns:
            pd.DataFrame: Social media sentiment data
        """
        # This is a placeholder implementation
        # In practice, you would use APIs like Twitter API, Reddit API, etc.
        
        # For demonstration, return empty DataFrame
        return pd.DataFrame({
            'date': [],
            'text': [],
            'sentiment': [],
            'confidence': []
        })
    
    def create_sentiment_features(self, sentiment_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create sentiment-based features for machine learning.
        
        Args:
            sentiment_data (pd.DataFrame): Sentiment analysis results
            
        Returns:
            pd.DataFrame: Features derived from sentiment data
        """
        if sentiment_data.empty:
            return pd.DataFrame()
        
        # Group by date and calculate daily sentiment metrics
        daily_sentiment = sentiment_data.groupby(sentiment_data['date'].dt.date).agg({
            'sentiment': 'count',
            'confidence': ['mean', 'std']
        }).reset_index()
        
        # Flatten column names
        daily_sentiment.columns = ['date', 'sentiment_count', 'confidence_mean', 'confidence_std']
        
        # Calculate sentiment score
        daily_sentiment['sentiment_score'] = daily_sentiment.apply(
            lambda row: self.calculate_sentiment_score(
                sentiment_data[sentiment_data['date'].dt.date == row['date']]
            ), axis=1
        )
        
        # Create rolling features
        daily_sentiment['sentiment_score_ma_3'] = daily_sentiment['sentiment_score'].rolling(3).mean()
        daily_sentiment['sentiment_score_ma_7'] = daily_sentiment['sentiment_score'].rolling(7).mean()
        daily_sentiment['sentiment_volatility'] = daily_sentiment['sentiment_score'].rolling(7).std()
        
        return daily_sentiment

