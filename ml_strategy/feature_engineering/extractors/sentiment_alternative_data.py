import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import BaseFeatureExtractor
import requests
import json
import re
from datetime import datetime, timedelta
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Try to download NLTK resources, but handle potential errors gracefully
try:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
except Exception as e:
    print(f"Warning: Could not download NLTK resources: {e}")

class NewsSentimentExtractor(BaseFeatureExtractor):
    """
    News Sentiment Analysis feature extractor.
    
    Uses NLP models to analyze news sentiment related to traded assets.
    """
    
    def __init__(self, name: str = "news_sentiment", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the News Sentiment extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - symbol: Trading symbol to analyze (default: None)
                - api_key: API key for news service (default: None)
                - news_source: Source of news data (default: 'mock')
                - lookback_days: Number of days to look back for news (default: 7)
                - sentiment_model: NLP model to use for sentiment analysis (default: 'vader')
                - update_frequency: How often to update sentiment in minutes (default: 60)
                - news_impact_decay: Half-life of news impact in days (default: 1.0)
                - min_articles: Minimum number of articles needed for reliable sentiment (default: 3)
                - custom_keywords: List of custom keywords to track (default: [])
        """
        super().__init__(name, config)
        self.symbol = self.config.get("symbol", None)
        self.api_key = self.config.get("api_key", None)
        self.news_source = self.config.get("news_source", "mock")
        self.lookback_days = self.config.get("lookback_days", 7)
        self.sentiment_model = self.config.get("sentiment_model", "vader")
        self.update_frequency = self.config.get("update_frequency", 60)  # minutes
        self.news_impact_decay = self.config.get("news_impact_decay", 1.0)  # days
        self.min_articles = self.config.get("min_articles", 3)
        self.custom_keywords = self.config.get("custom_keywords", [])
        
        # Initialize sentiment analyzer
        if self.sentiment_model == "vader":
            try:
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
            except Exception as e:
                print(f"Warning: Could not initialize VADER sentiment analyzer: {e}")
                self.sentiment_analyzer = None
        
        # Cache for news data to avoid repeated API calls
        self.news_cache = {}
        self.last_update_time = None
        
    def _fetch_news(self, symbol: str, start_date: datetime, end_date: datetime) -> List[Dict]:
        """
        Fetch news articles for a given symbol and date range.
        
        Args:
            symbol: Trading symbol to fetch news for
            start_date: Start date for news articles
            end_date: End date for news articles
            
        Returns:
            A list of news articles
        """
        # Check if we need to update the cache
        cache_key = f"{symbol}_{start_date.strftime('%Y-%m-%d')}_{end_date.strftime('%Y-%m-%d')}"
        current_time = datetime.now()
        
        if (cache_key in self.news_cache and self.last_update_time is not None and
            (current_time - self.last_update_time).total_seconds() < self.update_frequency * 60):
            return self.news_cache[cache_key]
        
        # If using a real API, we would make the API call here
        if self.news_source == "alpha_vantage" and self.api_key:
            try:
                url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={symbol}&apikey={self.api_key}"
                response = requests.get(url)
                data = response.json()
                articles = data.get("feed", [])
                
                # Process articles
                processed_articles = []
                for article in articles:
                    # Check if article is within date range
                    article_time = datetime.strptime(article.get("time_published", ""), "%Y%m%dT%H%M%S")
                    if start_date <= article_time <= end_date:
                        processed_articles.append({
                            "title": article.get("title", ""),
                            "summary": article.get("summary", ""),
                            "source": article.get("source", ""),
                            "url": article.get("url", ""),
                            "time_published": article_time,
                            "sentiment_score": article.get("overall_sentiment_score", 0),
                            "sentiment_label": article.get("overall_sentiment_label", "neutral")
                        })
                
                # Update cache
                self.news_cache[cache_key] = processed_articles
                self.last_update_time = current_time
                
                return processed_articles
            except Exception as e:
                print(f"Error fetching news from Alpha Vantage: {e}")
                # Fall back to mock data
        
        # Mock data for testing
        mock_articles = []
        current_date = end_date
        sentiment_values = [-0.8, -0.4, -0.1, 0, 0.1, 0.3, 0.7]  # Range of sentiment values
        
        # Generate mock articles with timestamps within the date range
        while current_date >= start_date:
            # Generate 0-3 articles per day with varying sentiment
            num_articles = np.random.randint(0, 4)
            for i in range(num_articles):
                # Random hour and minute
                hour = np.random.randint(0, 24)
                minute = np.random.randint(0, 60)
                article_time = current_date.replace(hour=hour, minute=minute)
                
                # Random sentiment
                sentiment = np.random.choice(sentiment_values)
                sentiment_label = "negative" if sentiment < -0.2 else "neutral" if sentiment < 0.2 else "positive"
                
                # Create mock article
                article = {
                    "title": f"Mock news about {symbol} on {article_time.strftime('%Y-%m-%d')}",
                    "summary": f"This is a mock news article about {symbol} with {sentiment_label} sentiment.",
                    "source": "Mock News",
                    "url": "https://example.com/mock-news",
                    "time_published": article_time,
                    "sentiment_score": sentiment,
                    "sentiment_label": sentiment_label
                }
                mock_articles.append(article)
            
            # Move to previous day
            current_date -= timedelta(days=1)
        
        # Update cache
        self.news_cache[cache_key] = mock_articles
        self.last_update_time = current_time
        
        return mock_articles
    
    def _analyze_sentiment(self, text: str) -> float:
        """
        Analyze sentiment of a text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Sentiment score between -1 (negative) and 1 (positive)
        """
        if not text:
            return 0.0
        
        if self.sentiment_model == "vader":
            if self.sentiment_analyzer:
                sentiment = self.sentiment_analyzer.polarity_scores(text)
                return sentiment["compound"]  # Compound score between -1 and 1
            else:
                # Fall back to TextBlob if VADER is not available
                return TextBlob(text).sentiment.polarity
        elif self.sentiment_model == "textblob":
            return TextBlob(text).sentiment.polarity
        else:
            # Default to neutral sentiment
            return 0.0
    
    def _calculate_weighted_sentiment(self, articles: List[Dict], reference_date: datetime) -> Dict[str, float]:
        """
        Calculate weighted sentiment from a list of articles.
        
        Args:
            articles: List of news articles
            reference_date: Date to calculate sentiment for
            
        Returns:
            Dictionary with sentiment metrics
        """
        if not articles:
            return {
                "sentiment_score": 0.0,
                "sentiment_volume": 0,
                "bullish_ratio": 0.5,
                "sentiment_volatility": 0.0
            }
        
        # Calculate time-weighted sentiment
        total_weight = 0.0
        weighted_sentiment = 0.0
        sentiment_scores = []
        
        for article in articles:
            # Get article time and sentiment
            article_time = article["time_published"]
            
            # Use pre-calculated sentiment if available, otherwise analyze
            if "sentiment_score" in article and article["sentiment_score"] is not None:
                sentiment = article["sentiment_score"]
            else:
                # Combine title and summary for sentiment analysis
                text = f"{article['title']} {article['summary']}"
                sentiment = self._analyze_sentiment(text)
            
            # Calculate time decay weight
            days_diff = (reference_date - article_time).total_seconds() / (24 * 3600)
            time_weight = np.exp(-np.log(2) * days_diff / self.news_impact_decay)
            
            # Apply weight to sentiment
            weighted_sentiment += sentiment * time_weight
            total_weight += time_weight
            sentiment_scores.append(sentiment)
        
        # Normalize weighted sentiment
        if total_weight > 0:
            normalized_sentiment = weighted_sentiment / total_weight
        else:
            normalized_sentiment = 0.0
        
        # Calculate bullish ratio (proportion of positive sentiment articles)
        positive_count = sum(1 for s in sentiment_scores if s > 0.2)
        negative_count = sum(1 for s in sentiment_scores if s < -0.2)
        total_count = len(sentiment_scores)
        
        if positive_count + negative_count > 0:
            bullish_ratio = positive_count / (positive_count + negative_count)
        else:
            bullish_ratio = 0.5  # Neutral if no clear sentiment
        
        # Calculate sentiment volatility (standard deviation of sentiment scores)
        sentiment_volatility = np.std(sentiment_scores) if len(sentiment_scores) > 1 else 0.0
        
        return {
            "sentiment_score": normalized_sentiment,
            "sentiment_volume": len(articles),
            "bullish_ratio": bullish_ratio,
            "sentiment_volatility": sentiment_volatility
        }
    
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract news sentiment features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Get symbol from market data if not provided in config
        symbol = self.symbol
        if symbol is None and 'symbol' in market_data.columns:
            symbol = market_data['symbol'].iloc[0]
        
        if symbol is None:
            print("Warning: No symbol provided for news sentiment analysis")
            return result
        
        # Process each date in the market data
        for date_idx, date in enumerate(market_data.index):
            # Convert date to datetime if it's not already
            if not isinstance(date, datetime):
                try:
                    date = pd.to_datetime(date)
                except:
                    # If conversion fails, use current date
                    date = datetime.now()
            
            # Define date range for news
            end_date = date
            start_date = end_date - timedelta(days=self.lookback_days)
            
            # Fetch news articles
            articles = self._fetch_news(symbol, start_date, end_date)
            
            # Calculate sentiment metrics
            sentiment_metrics = self._calculate_weighted_sentiment(articles, end_date)
            
            # Store sentiment metrics in result DataFrame
            result.loc[market_data.index[date_idx], 'ns_sentiment_score'] = sentiment_metrics["sentiment_score"]
            result.loc[market_data.index[date_idx], 'ns_sentiment_volume'] = sentiment_metrics["sentiment_volume"]
            result.loc[market_data.index[date_idx], 'ns_bullish_ratio'] = sentiment_metrics["bullish_ratio"]
            result.loc[market_data.index[date_idx], 'ns_sentiment_volatility'] = sentiment_metrics["sentiment_volatility"]
            
            # Calculate sentiment signal
            if sentiment_metrics["sentiment_volume"] >= self.min_articles:
                if sentiment_metrics["sentiment_score"] > 0.3:
                    sentiment_signal = 1  # Bullish
                elif sentiment_metrics["sentiment_score"] < -0.3:
                    sentiment_signal = -1  # Bearish
                else:
                    sentiment_signal = 0  # Neutral
            else:
                sentiment_signal = 0  # Not enough data
            
            result.loc[market_data.index[date_idx], 'ns_sentiment_signal'] = sentiment_signal
            
            # Calculate sentiment trend (change in sentiment over time)
            if date_idx > 0:
                prev_sentiment = result.loc[market_data.index[date_idx-1], 'ns_sentiment_score']
                sentiment_change = sentiment_metrics["sentiment_score"] - prev_sentiment
                result.loc[market_data.index[date_idx], 'ns_sentiment_change'] = sentiment_change
            else:
                result.loc[market_data.index[date_idx], 'ns_sentiment_change'] = 0.0
            
            # Check for custom keywords in articles
            if self.custom_keywords:
                keyword_counts = {keyword: 0 for keyword in self.custom_keywords}
                
                for article in articles:
                    text = f"{article['title']} {article['summary']}".lower()
                    for keyword in self.custom_keywords:
                        if keyword.lower() in text:
                            keyword_counts[keyword] += 1
                
                # Store keyword counts
                for keyword, count in keyword_counts.items():
                    result.loc[market_data.index[date_idx], f'ns_keyword_{keyword}'] = count
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'ns_sentiment_score',
            'ns_sentiment_volume',
            'ns_bullish_ratio',
            'ns_sentiment_volatility',
            'ns_sentiment_signal',
            'ns_sentiment_change'
        ]
        
        # Add custom keyword features
        for keyword in self.custom_keywords:
            feature_names.append(f'ns_keyword_{keyword}')
        
        return feature_names


class SocialMediaSentimentExtractor(BaseFeatureExtractor):
    """
    Social Media Sentiment feature extractor.
    
    Tracks social media mentions and sentiment for traded assets.
    """
    
    def __init__(self, name: str = "social_media_sentiment", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Social Media Sentiment extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - symbol: Trading symbol to analyze (default: None)
                - api_key: API key for social media service (default: None)
                - platforms: List of social media platforms to track (default: ['twitter', 'reddit'])
                - lookback_hours: Number of hours to look back for social media data (default: 24)
                - sentiment_model: NLP model to use for sentiment analysis (default: 'vader')
                - update_frequency: How often to update sentiment in minutes (default: 30)
                - min_mentions: Minimum number of mentions needed for reliable sentiment (default: 10)
                - influence_weighting: Whether to weight by user influence (default: True)
                - custom_hashtags: List of custom hashtags to track (default: [])
        """
        super().__init__(name, config)
        self.symbol = self.config.get("symbol", None)
        self.api_key = self.config.get("api_key", None)
        self.platforms = self.config.get("platforms", ['twitter', 'reddit'])
        self.lookback_hours = self.config.get("lookback_hours", 24)
        self.sentiment_model = self.config.get("sentiment_model", "vader")
        self.update_frequency = self.config.get("update_frequency", 30)  # minutes
        self.min_mentions = self.config.get("min_mentions", 10)
        self.influence_weighting = self.config.get("influence_weighting", True)
        self.custom_hashtags = self.config.get("custom_hashtags", [])
        
        # Initialize sentiment analyzer
        if self.sentiment_model == "vader":
            try:
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
            except Exception as e:
                print(f"Warning: Could not initialize VADER sentiment analyzer: {e}")
                self.sentiment_analyzer = None
        
        # Cache for social media data to avoid repeated API calls
        self.social_cache = {}
        self.last_update_time = None
    
    def _fetch_social_media_data(self, symbol: str, platform: str, start_time: datetime, end_time: datetime) -> List[Dict]:
        """
        Fetch social media data for a given symbol, platform, and time range.
        
        Args:
            symbol: Trading symbol to fetch data for
            platform: Social media platform to fetch data from
            start_time: Start time for social media data
            end_time: End time for social media data
            
        Returns:
            A list of social media posts
        """
        # Check if we need to update the cache
        cache_key = f"{symbol}_{platform}_{start_time.strftime('%Y-%m-%d-%H')}_{end_time.strftime('%Y-%m-%d-%H')}"
        current_time = datetime.now()
        
        if (cache_key in self.social_cache and self.last_update_time is not None and
            (current_time - self.last_update_time).total_seconds() < self.update_frequency * 60):
            return self.social_cache[cache_key]
        
        # If using a real API, we would make the API call here
        if platform == "twitter" and self.api_key:
            try:
                # This is a placeholder for a real Twitter API call
                # In a real implementation, you would use the Twitter API
                pass
            except Exception as e:
                print(f"Error fetching data from Twitter: {e}")
                # Fall back to mock data
        
        elif platform == "reddit" and self.api_key:
            try:
                # This is a placeholder for a real Reddit API call
                # In a real implementation, you would use the Reddit API
                pass
            except Exception as e:
                print(f"Error fetching data from Reddit: {e}")
                # Fall back to mock data
        
        # Mock data for testing
        mock_posts = []
        current_time = end_time
        time_step = timedelta(minutes=30)  # Generate posts every 30 minutes
        sentiment_values = [-0.8, -0.5, -0.2, 0, 0.2, 0.5, 0.8]  # Range of sentiment values
        
        # Generate mock posts with timestamps within the time range
        while current_time >= start_time:
            # Generate 0-5 posts per time step with varying sentiment
            num_posts = np.random.randint(0, 6)
            for i in range(num_posts):
                # Random sentiment
                sentiment = np.random.choice(sentiment_values)
                sentiment_label = "negative" if sentiment < -0.2 else "neutral" if sentiment < 0.2 else "positive"
                
                # Random influence/followers
                influence = np.random.randint(10, 10000)
                
                # Create mock post
                post = {
                    "text": f"Mock {platform} post about ${symbol} at {current_time.strftime('%Y-%m-%d %H:%M')}",
                    "platform": platform,
                    "timestamp": current_time,
                    "user_influence": influence,
                    "sentiment_score": sentiment,
                    "sentiment_label": sentiment_label,
                    "likes": np.random.randint(0, 100),
                    "shares": np.random.randint(0, 20)
                }
                mock_posts.append(post)
            
            # Move to previous time step
            current_time -= time_step
        
        # Update cache
        self.social_cache[cache_key] = mock_posts
        self.last_update_time = current_time
        
        return mock_posts
    
    def _analyze_sentiment(self, text: str) -> float:
        """
        Analyze sentiment of a text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Sentiment score between -1 (negative) and 1 (positive)
        """
        if not text:
            return 0.0
        
        if self.sentiment_model == "vader":
            if self.sentiment_analyzer:
                sentiment = self.sentiment_analyzer.polarity_scores(text)
                return sentiment["compound"]  # Compound score between -1 and 1
            else:
                # Fall back to TextBlob if VADER is not available
                return TextBlob(text).sentiment.polarity
        elif self.sentiment_model == "textblob":
            return TextBlob(text).sentiment.polarity
        else:
            # Default to neutral sentiment
            return 0.0
    
    def _calculate_social_metrics(self, posts: List[Dict]) -> Dict[str, float]:
        """
        Calculate social media metrics from a list of posts.
        
        Args:
            posts: List of social media posts
            
        Returns:
            Dictionary with social media metrics
        """
        if not posts:
            return {
                "sentiment_score": 0.0,
                "mention_count": 0,
                "bullish_ratio": 0.5,
                "engagement_score": 0.0,
                "sentiment_volatility": 0.0
            }
        
        # Calculate weighted sentiment
        total_weight = 0.0
        weighted_sentiment = 0.0
        sentiment_scores = []
        total_engagement = 0
        
        for post in posts:
            # Get post sentiment
            sentiment = post["sentiment_score"]
            sentiment_scores.append(sentiment)
            
            # Calculate engagement (likes + shares)
            engagement = post.get("likes", 0) + post.get("shares", 0)
            total_engagement += engagement
            
            # Calculate weight based on user influence and/or engagement
            if self.influence_weighting:
                weight = post.get("user_influence", 1) * (1 + engagement)
            else:
                weight = 1 + engagement
            
            # Apply weight to sentiment
            weighted_sentiment += sentiment * weight
            total_weight += weight
        
        # Normalize weighted sentiment
        if total_weight > 0:
            normalized_sentiment = weighted_sentiment / total_weight
        else:
            normalized_sentiment = 0.0
        
        # Calculate bullish ratio (proportion of positive sentiment posts)
        positive_count = sum(1 for s in sentiment_scores if s > 0.2)
        negative_count = sum(1 for s in sentiment_scores if s < -0.2)
        total_count = len(sentiment_scores)
        
        if positive_count + negative_count > 0:
            bullish_ratio = positive_count / (positive_count + negative_count)
        else:
            bullish_ratio = 0.5  # Neutral if no clear sentiment
        
        # Calculate average engagement per post
        avg_engagement = total_engagement / len(posts) if posts else 0
        
        # Calculate sentiment volatility (standard deviation of sentiment scores)
        sentiment_volatility = np.std(sentiment_scores) if len(sentiment_scores) > 1 else 0.0
        
        return {
            "sentiment_score": normalized_sentiment,
            "mention_count": len(posts),
            "bullish_ratio": bullish_ratio,
            "engagement_score": avg_engagement,
            "sentiment_volatility": sentiment_volatility
        }
    
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract social media sentiment features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Get symbol from market data if not provided in config
        symbol = self.symbol
        if symbol is None and 'symbol' in market_data.columns:
            symbol = market_data['symbol'].iloc[0]
        
        if symbol is None:
            print("Warning: No symbol provided for social media sentiment analysis")
            return result
        
        # Process each date in the market data
        for date_idx, date in enumerate(market_data.index):
            # Convert date to datetime if it's not already
            if not isinstance(date, datetime):
                try:
                    date = pd.to_datetime(date)
                except:
                    # If conversion fails, use current date
                    date = datetime.now()
            
            # Define time range for social media data
            end_time = date
            start_time = end_time - timedelta(hours=self.lookback_hours)
            
            # Initialize metrics for all platforms
            all_posts = []
            platform_metrics = {}
            
            # Fetch data from each platform
            for platform in self.platforms:
                posts = self._fetch_social_media_data(symbol, platform, start_time, end_time)
                all_posts.extend(posts)
                
                # Calculate metrics for this platform
                platform_metrics[platform] = self._calculate_social_metrics(posts)
                
                # Store platform-specific metrics
                for metric_name, metric_value in platform_metrics[platform].items():
                    result.loc[market_data.index[date_idx], f'sms_{platform}_{metric_name}'] = metric_value
            
            # Calculate combined metrics across all platforms
            combined_metrics = self._calculate_social_metrics(all_posts)
            
            # Store combined metrics
            for metric_name, metric_value in combined_metrics.items():
                result.loc[market_data.index[date_idx], f'sms_combined_{metric_name}'] = metric_value
            
            # Calculate sentiment signal
            if combined_metrics["mention_count"] >= self.min_mentions:
                if combined_metrics["sentiment_score"] > 0.3:
                    sentiment_signal = 1  # Bullish
                elif combined_metrics["sentiment_score"] < -0.3:
                    sentiment_signal = -1  # Bearish
                else:
                    sentiment_signal = 0  # Neutral
            else:
                sentiment_signal = 0  # Not enough data
            
            result.loc[market_data.index[date_idx], 'sms_sentiment_signal'] = sentiment_signal
            
            # Calculate sentiment trend (change in sentiment over time)
            if date_idx > 0:
                prev_sentiment = result.loc[market_data.index[date_idx-1], 'sms_combined_sentiment_score']
                sentiment_change = combined_metrics["sentiment_score"] - prev_sentiment
                result.loc[market_data.index[date_idx], 'sms_sentiment_change'] = sentiment_change
            else:
                result.loc[market_data.index[date_idx], 'sms_sentiment_change'] = 0.0
            
            # Check for custom hashtags in posts
            if self.custom_hashtags:
                hashtag_counts = {hashtag: 0 for hashtag in self.custom_hashtags}
                
                for post in all_posts:
                    text = post["text"].lower()
                    for hashtag in self.custom_hashtags:
                        if f"#{hashtag.lower()}" in text:
                            hashtag_counts[hashtag] += 1
                
                # Store hashtag counts
                for hashtag, count in hashtag_counts.items():
                    result.loc[market_data.index[date_idx], f'sms_hashtag_{hashtag}'] = count
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'sms_sentiment_signal',
            'sms_sentiment_change',
            'sms_combined_sentiment_score',
            'sms_combined_mention_count',
            'sms_combined_bullish_ratio',
            'sms_combined_engagement_score',
            'sms_combined_sentiment_volatility'
        ]
        
        # Add platform-specific features
        for platform in self.platforms:
            feature_names.extend([
                f'sms_{platform}_sentiment_score',
                f'sms_{platform}_mention_count',
                f'sms_{platform}_bullish_ratio',
                f'sms_{platform}_engagement_score',
                f'sms_{platform}_sentiment_volatility'
            ])
        
        # Add custom hashtag features
        for hashtag in self.custom_hashtags:
            feature_names.append(f'sms_hashtag_{hashtag}')
        
        return feature_names


class OptionsMarketDataExtractor(BaseFeatureExtractor):
    """
    Options Market Data feature extractor.
    
    Incorporates put/call ratios and implied volatility as predictive features.
    """
    
    def __init__(self, name: str = "options_market_data", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Options Market Data extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - symbol: Trading symbol to analyze (default: None)
                - api_key: API key for options data service (default: None)
                - data_source: Source of options data (default: 'mock')
                - expiry_ranges: List of expiry ranges to analyze in days (default: [7, 30, 90])
                - strike_ranges: List of strike ranges to analyze as percentages (default: [0.9, 0.95, 1.0, 1.05, 1.1])
                - update_frequency: How often to update options data in minutes (default: 60)
                - volume_threshold: Minimum volume for reliable options data (default: 10)
                - use_open_interest: Whether to use open interest in calculations (default: True)
        """
        super().__init__(name, config)
        self.symbol = self.config.get("symbol", None)
        self.api_key = self.config.get("api_key", None)
        self.data_source = self.config.get("data_source", "mock")
        self.expiry_ranges = self.config.get("expiry_ranges", [7, 30, 90])
        self.strike_ranges = self.config.get("strike_ranges", [0.9, 0.95, 1.0, 1.05, 1.1])
        self.update_frequency = self.config.get("update_frequency", 60)  # minutes
        self.volume_threshold = self.config.get("volume_threshold", 10)
        self.use_open_interest = self.config.get("use_open_interest", True)
        
        # Cache for options data to avoid repeated API calls
        self.options_cache = {}
        self.last_update_time = None
    
    def _fetch_options_data(self, symbol: str, date: datetime) -> Dict[str, Any]:
        """
        Fetch options data for a given symbol and date.
        
        Args:
            symbol: Trading symbol to fetch options data for
            date: Date to fetch options data for
            
        Returns:
            Dictionary with options data
        """
        # Check if we need to update the cache
        cache_key = f"{symbol}_{date.strftime('%Y-%m-%d')}"
        current_time = datetime.now()
        
        if (cache_key in self.options_cache and self.last_update_time is not None and
            (current_time - self.last_update_time).total_seconds() < self.update_frequency * 60):
            return self.options_cache[cache_key]
        
        # If using a real API, we would make the API call here
        if self.data_source == "real_api" and self.api_key:
            try:
                # This is a placeholder for a real options data API call
                # In a real implementation, you would use an options data API
                pass
            except Exception as e:
                print(f"Error fetching options data: {e}")
                # Fall back to mock data
        
        # Mock data for testing
        # Get the current price from market data or use a default
        current_price = 100.0  # Default price
        
        # Generate mock options data
        options_data = {
            "underlying_price": current_price,
            "date": date,
            "expiries": {},
            "summary": {
                "total_call_volume": 0,
                "total_put_volume": 0,
                "total_call_oi": 0,
                "total_put_oi": 0
            }
        }
        
        # Generate data for each expiry range
        for days_to_expiry in self.expiry_ranges:
            expiry_date = date + timedelta(days=days_to_expiry)
            expiry_key = expiry_date.strftime("%Y-%m-%d")
            
            # Initialize expiry data
            options_data["expiries"][expiry_key] = {
                "days_to_expiry": days_to_expiry,
                "calls": {},
                "puts": {},
                "call_volume": 0,
                "put_volume": 0,
                "call_oi": 0,
                "put_oi": 0
            }
            
            # Generate data for each strike price
            for strike_pct in self.strike_ranges:
                strike_price = round(current_price * strike_pct, 2)
                
                # Calculate mock implied volatility (higher for further expiries and strikes away from ATM)
                base_iv = 0.2  # 20% base IV
                time_factor = days_to_expiry / 30  # Scale with time to expiry
                strike_factor = abs(strike_pct - 1.0) * 2  # Scale with distance from ATM
                iv = base_iv * (1 + 0.2 * time_factor + 0.5 * strike_factor)
                
                # Add random variation
                iv += np.random.normal(0, 0.05)  # Add noise
                iv = max(0.05, min(1.0, iv))  # Clamp between 5% and 100%
                
                # Calculate mock option prices using a simple approximation
                # In a real implementation, you would use the Black-Scholes model
                time_sqrt = np.sqrt(days_to_expiry / 365)
                call_price = max(0.01, current_price - strike_price + current_price * iv * time_sqrt)
                put_price = max(0.01, strike_price - current_price + current_price * iv * time_sqrt)
                
                # Generate mock volume and open interest
                call_volume = int(np.random.exponential(50) * np.exp(-0.5 * abs(strike_pct - 1.0)))
                put_volume = int(np.random.exponential(50) * np.exp(-0.5 * abs(strike_pct - 1.0)))
                call_oi = int(call_volume * (2 + np.random.random()))
                put_oi = int(put_volume * (2 + np.random.random()))
                
                # Store call data
                options_data["expiries"][expiry_key]["calls"][strike_price] = {
                    "price": call_price,
                    "iv": iv,
                    "volume": call_volume,
                    "open_interest": call_oi,
                    "delta": 0.5 + 0.5 * (1 - strike_pct),  # Simple approximation
                    "gamma": 0.1 * np.exp(-10 * (strike_pct - 1) ** 2),  # Simple approximation
                    "theta": -0.01 * current_price * iv / np.sqrt(days_to_expiry),  # Simple approximation
                    "vega": 0.1 * current_price * time_sqrt  # Simple approximation
                }
                
                # Store put data
                options_data["expiries"][expiry_key]["puts"][strike_price] = {
                    "price": put_price,
                    "iv": iv,
                    "volume": put_volume,
                    "open_interest": put_oi,
                    "delta": -0.5 - 0.5 * (1 - strike_pct),  # Simple approximation
                    "gamma": 0.1 * np.exp(-10 * (strike_pct - 1) ** 2),  # Simple approximation
                    "theta": -0.01 * current_price * iv / np.sqrt(days_to_expiry),  # Simple approximation
                    "vega": 0.1 * current_price * time_sqrt  # Simple approximation
                }
                
                # Update expiry totals
                options_data["expiries"][expiry_key]["call_volume"] += call_volume
                options_data["expiries"][expiry_key]["put_volume"] += put_volume
                options_data["expiries"][expiry_key]["call_oi"] += call_oi
                options_data["expiries"][expiry_key]["put_oi"] += put_oi
                
                # Update summary totals
                options_data["summary"]["total_call_volume"] += call_volume
                options_data["summary"]["total_put_volume"] += put_volume
                options_data["summary"]["total_call_oi"] += call_oi
                options_data["summary"]["total_put_oi"] += put_oi
        
        # Update cache
        self.options_cache[cache_key] = options_data
        self.last_update_time = current_time
        
        return options_data
    
    def _calculate_put_call_ratio(self, options_data: Dict[str, Any], use_oi: bool = False) -> Dict[str, float]:
        """
        Calculate put/call ratio from options data.
        
        Args:
            options_data: Options data dictionary
            use_oi: Whether to use open interest instead of volume
            
        Returns:
            Dictionary with put/call ratios for different expiry ranges
        """
        ratios = {}
        
        # Calculate overall put/call ratio
        if use_oi:
            total_call = options_data["summary"]["total_call_oi"]
            total_put = options_data["summary"]["total_put_oi"]
        else:
            total_call = options_data["summary"]["total_call_volume"]
            total_put = options_data["summary"]["total_put_volume"]
        
        if total_call > self.volume_threshold:
            ratios["overall"] = total_put / total_call
        else:
            ratios["overall"] = 1.0  # Default to neutral if not enough volume
        
        # Calculate put/call ratio for each expiry range
        for expiry_key, expiry_data in options_data["expiries"].items():
            if use_oi:
                call_activity = expiry_data["call_oi"]
                put_activity = expiry_data["put_oi"]
            else:
                call_activity = expiry_data["call_volume"]
                put_activity = expiry_data["put_volume"]
            
            if call_activity > self.volume_threshold:
                ratios[expiry_key] = put_activity / call_activity
            else:
                ratios[expiry_key] = 1.0  # Default to neutral if not enough volume
        
        return ratios
    
    def _calculate_implied_volatility_skew(self, options_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate implied volatility skew from options data.
        
        Args:
            options_data: Options data dictionary
            
        Returns:
            Dictionary with IV skew metrics for different expiry ranges
        """
        skew_metrics = {}
        current_price = options_data["underlying_price"]
        
        # Calculate IV skew for each expiry range
        for expiry_key, expiry_data in options_data["expiries"].items():
            # Find ATM strike price (closest to current price)
            strikes = sorted(list(expiry_data["calls"].keys()))
            atm_strike = min(strikes, key=lambda x: abs(x - current_price))
            
            # Find OTM put and call strikes (25% away from ATM)
            otm_put_strike = min(strikes, key=lambda x: abs(x - current_price * 0.75))
            otm_call_strike = min(strikes, key=lambda x: abs(x - current_price * 1.25))
            
            # Get IVs
            atm_iv = expiry_data["calls"][atm_strike]["iv"]
            otm_put_iv = expiry_data["puts"][otm_put_strike]["iv"]
            otm_call_iv = expiry_data["calls"][otm_call_strike]["iv"]
            
            # Calculate skew metrics
            put_call_skew = otm_put_iv - otm_call_iv
            wings_skew = (otm_put_iv + otm_call_iv) / 2 - atm_iv
            
            skew_metrics[f"{expiry_key}_put_call_skew"] = put_call_skew
            skew_metrics[f"{expiry_key}_wings_skew"] = wings_skew
            
            # Calculate average IV for this expiry
            all_ivs = [option["iv"] for option in expiry_data["calls"].values()]
            all_ivs.extend([option["iv"] for option in expiry_data["puts"].values()])
            avg_iv = np.mean(all_ivs)
            
            skew_metrics[f"{expiry_key}_avg_iv"] = avg_iv
            skew_metrics[f"{expiry_key}_atm_iv"] = atm_iv
        
        return skew_metrics
    
    def _calculate_options_sentiment(self, put_call_ratios: Dict[str, float], iv_skew: Dict[str, float]) -> int:
        """
        Calculate options sentiment signal from put/call ratios and IV skew.
        
        Args:
            put_call_ratios: Dictionary with put/call ratios
            iv_skew: Dictionary with IV skew metrics
            
        Returns:
            Sentiment signal (-1 for bearish, 0 for neutral, 1 for bullish)
        """
        # Get overall put/call ratio
        pc_ratio = put_call_ratios.get("overall", 1.0)
        
        # Get short-term IV skew if available
        short_term_keys = [k for k in iv_skew.keys() if "put_call_skew" in k]
        if short_term_keys:
            # Sort by expiry date (assuming format is YYYY-MM-DD_put_call_skew)
            short_term_keys.sort()
            short_term_skew = iv_skew[short_term_keys[0]]
        else:
            short_term_skew = 0.0
        
        # Calculate sentiment based on put/call ratio and IV skew
        if pc_ratio < 0.7 and short_term_skew < 0.05:
            return 1  # Bullish
        elif pc_ratio > 1.3 or short_term_skew > 0.15:
            return -1  # Bearish
        else:
            return 0  # Neutral
    
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract options market data features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Get symbol from market data if not provided in config
        symbol = self.symbol
        if symbol is None and 'symbol' in market_data.columns:
            symbol = market_data['symbol'].iloc[0]
        
        if symbol is None:
            print("Warning: No symbol provided for options market data analysis")
            return result
        
        # Process each date in the market data
        for date_idx, date in enumerate(market_data.index):
            # Convert date to datetime if it's not already
            if not isinstance(date, datetime):
                try:
                    date = pd.to_datetime(date)
                except:
                    # If conversion fails, use current date
                    date = datetime.now()
            
            # Fetch options data
            options_data = self._fetch_options_data(symbol, date)
            
            # Calculate put/call ratios
            volume_pc_ratios = self._calculate_put_call_ratio(options_data, use_oi=False)
            oi_pc_ratios = self._calculate_put_call_ratio(options_data, use_oi=True)
            
            # Store overall put/call ratios
            result.loc[market_data.index[date_idx], 'omd_pc_ratio_volume'] = volume_pc_ratios["overall"]
            result.loc[market_data.index[date_idx], 'omd_pc_ratio_oi'] = oi_pc_ratios["overall"]
            
            # Store put/call ratios for each expiry range
            for days_to_expiry in self.expiry_ranges:
                expiry_date = date + timedelta(days=days_to_expiry)
                expiry_key = expiry_date.strftime("%Y-%m-%d")
                
                if expiry_key in volume_pc_ratios:
                    result.loc[market_data.index[date_idx], f'omd_pc_ratio_volume_{days_to_expiry}d'] = volume_pc_ratios[expiry_key]
                
                if expiry_key in oi_pc_ratios:
                    result.loc[market_data.index[date_idx], f'omd_pc_ratio_oi_{days_to_expiry}d'] = oi_pc_ratios[expiry_key]
            
            # Calculate implied volatility skew
            iv_skew = self._calculate_implied_volatility_skew(options_data)
            
            # Store IV skew metrics
            for metric_name, metric_value in iv_skew.items():
                # Extract expiry days and metric type from the key
                parts = metric_name.split('_')
                expiry_date = parts[0]
                metric_type = '_'.join(parts[1:])
                
                # Find the corresponding days to expiry
                for days_to_expiry in self.expiry_ranges:
                    expected_date = (date + timedelta(days=days_to_expiry)).strftime("%Y-%m-%d")
                    if expected_date == expiry_date:
                        result.loc[market_data.index[date_idx], f'omd_{metric_type}_{days_to_expiry}d'] = metric_value
                        break
            
            # Calculate options sentiment signal
            sentiment = self._calculate_options_sentiment(volume_pc_ratios, iv_skew)
            result.loc[market_data.index[date_idx], 'omd_sentiment_signal'] = sentiment
            
            # Calculate term structure of implied volatility
            # (Difference between long-term and short-term IV)
            short_term_iv_key = None
            long_term_iv_key = None
            
            for days_to_expiry in sorted(self.expiry_ranges):
                expiry_date = (date + timedelta(days=days_to_expiry)).strftime("%Y-%m-%d")
                iv_key = f"{expiry_date}_avg_iv"
                
                if iv_key in iv_skew:
                    if short_term_iv_key is None:
                        short_term_iv_key = iv_key
                    long_term_iv_key = iv_key
            
            if short_term_iv_key and long_term_iv_key and short_term_iv_key != long_term_iv_key:
                term_structure = iv_skew[long_term_iv_key] - iv_skew[short_term_iv_key]
                result.loc[market_data.index[date_idx], 'omd_iv_term_structure'] = term_structure
            
            # Calculate IV percentile (relative to historical range)
            # In a real implementation, you would compare to historical data
            # Here we just use a random value for demonstration
            result.loc[market_data.index[date_idx], 'omd_iv_percentile'] = np.random.random()
            
            # Calculate options volume and open interest
            result.loc[market_data.index[date_idx], 'omd_total_volume'] = (
                options_data["summary"]["total_call_volume"] + options_data["summary"]["total_put_volume"]
            )
            result.loc[market_data.index[date_idx], 'omd_total_oi'] = (
                options_data["summary"]["total_call_oi"] + options_data["summary"]["total_put_oi"]
            )
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'omd_pc_ratio_volume',
            'omd_pc_ratio_oi',
            'omd_sentiment_signal',
            'omd_iv_term_structure',
            'omd_iv_percentile',
            'omd_total_volume',
            'omd_total_oi'
        ]
        
        # Add expiry-specific features
        for days_to_expiry in self.expiry_ranges:
            feature_names.extend([
                f'omd_pc_ratio_volume_{days_to_expiry}d',
                f'omd_pc_ratio_oi_{days_to_expiry}d',
                f'omd_put_call_skew_{days_to_expiry}d',
                f'omd_wings_skew_{days_to_expiry}d',
                f'omd_avg_iv_{days_to_expiry}d',
                f'omd_atm_iv_{days_to_expiry}d'
            ])
        
        return feature_names


class FundingRatesExtractor(BaseFeatureExtractor):
    """
    Funding Rates feature extractor.
    
    For crypto, includes funding rates as indicators of market sentiment.
    """
    
    def __init__(self, name: str = "funding_rates", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Funding Rates extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - symbol: Trading symbol to analyze (default: None)
                - api_key: API key for exchange API (default: None)
                - exchanges: List of exchanges to fetch funding rates from (default: ['binance', 'ftx', 'bybit'])
                - lookback_periods: Number of funding periods to look back (default: 8)
                - update_frequency: How often to update funding data in minutes (default: 60)
                - normalize: Whether to normalize funding rates across exchanges (default: True)
                - include_predictions: Whether to include funding rate predictions (default: True)
        """
        super().__init__(name, config)
        self.symbol = self.config.get("symbol", None)
        self.api_key = self.config.get("api_key", None)
        self.exchanges = self.config.get("exchanges", ['binance', 'ftx', 'bybit'])
        self.lookback_periods = self.config.get("lookback_periods", 8)
        self.update_frequency = self.config.get("update_frequency", 60)  # minutes
        self.normalize = self.config.get("normalize", True)
        self.include_predictions = self.config.get("include_predictions", True)
        
        # Cache for funding data to avoid repeated API calls
        self.funding_cache = {}
        self.last_update_time = None
    
    def _fetch_funding_rates(self, symbol: str, exchange: str, date: datetime) -> List[Dict]:
        """
        Fetch funding rates for a given symbol, exchange, and date.
        
        Args:
            symbol: Trading symbol to fetch funding rates for
            exchange: Exchange to fetch funding rates from
            date: Date to fetch funding rates for
            
        Returns:
            A list of funding rate data points
        """
        # Check if we need to update the cache
        cache_key = f"{symbol}_{exchange}_{date.strftime('%Y-%m-%d')}"
        current_time = datetime.now()
        
        if (cache_key in self.funding_cache and self.last_update_time is not None and
            (current_time - self.last_update_time).total_seconds() < self.update_frequency * 60):
            return self.funding_cache[cache_key]
        
        # If using a real API, we would make the API call here
        if exchange == "binance" and self.api_key:
            try:
                # This is a placeholder for a real Binance API call
                # In a real implementation, you would use the Binance API
                pass
            except Exception as e:
                print(f"Error fetching funding rates from Binance: {e}")
                # Fall back to mock data
        
        # Mock data for testing
        funding_data = []
        
        # Most exchanges have 8-hour funding periods (3 per day)
        hours_per_period = 8
        periods_per_day = 24 // hours_per_period
        
        # Generate funding rates for the requested date and lookback periods
        for i in range(self.lookback_periods):
            period_offset = i % periods_per_day
            day_offset = i // periods_per_day
            
            # Calculate timestamp for this funding period
            period_time = date.replace(hour=(date.hour // hours_per_period) * hours_per_period, minute=0, second=0, microsecond=0)
            period_time -= timedelta(days=day_offset, hours=period_offset * hours_per_period)
            
            # Generate mock funding rate
            # Base rate varies by exchange
            if exchange == "binance":
                base_rate = 0.01  # 0.01% base rate
            elif exchange == "ftx":
                base_rate = 0.015  # 0.015% base rate
            else:
                base_rate = 0.02  # 0.02% base rate
            
            # Add some randomness and trend
            trend_factor = -0.5 * (i / self.lookback_periods)  # Trending down over time
            random_factor = np.random.normal(0, 0.02)  # Random noise
            
            # Calculate funding rate (in percentage)
            funding_rate = base_rate + trend_factor + random_factor
            
            # Create funding data point
            funding_point = {
                "timestamp": period_time,
                "funding_rate": funding_rate,
                "funding_rate_daily": funding_rate * (24 / hours_per_period),  # Annualized to daily rate
                "predicted": False
            }
            
            funding_data.append(funding_point)
        
        # Add predicted funding rates if requested
        if self.include_predictions:
            # Add next funding period prediction
            next_period_time = funding_data[0]["timestamp"] + timedelta(hours=hours_per_period)
            
            # Predict based on recent trend
            recent_rates = [point["funding_rate"] for point in funding_data[:3]]
            predicted_rate = np.mean(recent_rates) * 0.8  # Slight mean reversion
            
            predicted_point = {
                "timestamp": next_period_time,
                "funding_rate": predicted_rate,
                "funding_rate_daily": predicted_rate * (24 / hours_per_period),
                "predicted": True
            }
            
            funding_data.insert(0, predicted_point)
        
        # Sort by timestamp (newest first)
        funding_data.sort(key=lambda x: x["timestamp"], reverse=True)
        
        # Update cache
        self.funding_cache[cache_key] = funding_data
        self.last_update_time = current_time
        
        return funding_data
    
    def _calculate_funding_metrics(self, funding_data: List[Dict]) -> Dict[str, float]:
        """
        Calculate funding rate metrics from funding data.
        
        Args:
            funding_data: List of funding rate data points
            
        Returns:
            Dictionary with funding rate metrics
        """
        if not funding_data:
            return {
                "current_rate": 0.0,
                "daily_rate": 0.0,
                "mean_rate": 0.0,
                "rate_trend": 0.0,
                "rate_volatility": 0.0,
                "predicted_rate": None
            }
        
        # Extract rates and timestamps
        rates = [point["funding_rate"] for point in funding_data if not point["predicted"]]
        daily_rates = [point["funding_rate_daily"] for point in funding_data if not point["predicted"]]
        
        # Get current and predicted rates
        current_rate = rates[0] if rates else 0.0
        daily_rate = daily_rates[0] if daily_rates else 0.0
        
        predicted_rate = None
        for point in funding_data:
            if point["predicted"]:
                predicted_rate = point["funding_rate"]
                break
        
        # Calculate mean rate
        mean_rate = np.mean(rates) if rates else 0.0
        
        # Calculate rate trend (slope of linear regression)
        if len(rates) > 1:
            x = np.arange(len(rates))
            slope, _ = np.polyfit(x, rates, 1)
            rate_trend = slope
        else:
            rate_trend = 0.0
        
        # Calculate rate volatility (standard deviation)
        rate_volatility = np.std(rates) if len(rates) > 1 else 0.0
        
        return {
            "current_rate": current_rate,
            "daily_rate": daily_rate,
            "mean_rate": mean_rate,
            "rate_trend": rate_trend,
            "rate_volatility": rate_volatility,
            "predicted_rate": predicted_rate
        }
    
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract funding rate features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Get symbol from market data if not provided in config
        symbol = self.symbol
        if symbol is None and 'symbol' in market_data.columns:
            symbol = market_data['symbol'].iloc[0]
        
        if symbol is None:
            print("Warning: No symbol provided for funding rates analysis")
            return result
        
        # Process each date in the market data
        for date_idx, date in enumerate(market_data.index):
            # Convert date to datetime if it's not already
            if not isinstance(date, datetime):
                try:
                    date = pd.to_datetime(date)
                except:
                    # If conversion fails, use current date
                    date = datetime.now()
            
            # Initialize metrics for all exchanges
            exchange_metrics = {}
            all_current_rates = []
            
            # Fetch data from each exchange
            for exchange in self.exchanges:
                funding_data = self._fetch_funding_rates(symbol, exchange, date)
                
                # Calculate metrics for this exchange
                exchange_metrics[exchange] = self._calculate_funding_metrics(funding_data)
                
                # Store exchange-specific metrics
                for metric_name, metric_value in exchange_metrics[exchange].items():
                    if metric_value is not None:
                        result.loc[market_data.index[date_idx], f'fr_{exchange}_{metric_name}'] = metric_value
                
                # Add current rate to list for cross-exchange metrics
                if exchange_metrics[exchange]["current_rate"] is not None:
                    all_current_rates.append(exchange_metrics[exchange]["current_rate"])
            
            # Calculate cross-exchange metrics
            if all_current_rates:
                # Calculate average funding rate across exchanges
                avg_rate = np.mean(all_current_rates)
                result.loc[market_data.index[date_idx], 'fr_avg_rate'] = avg_rate
                
                # Calculate funding rate dispersion (standard deviation across exchanges)
                rate_dispersion = np.std(all_current_rates) if len(all_current_rates) > 1 else 0.0
                result.loc[market_data.index[date_idx], 'fr_rate_dispersion'] = rate_dispersion
                
                # Calculate funding rate z-score (if we had historical data)
                # In a real implementation, you would compare to historical distribution
                # Here we just use a random value for demonstration
                result.loc[market_data.index[date_idx], 'fr_rate_zscore'] = (avg_rate - 0.01) / 0.02
                
                # Calculate funding rate sentiment signal
                if avg_rate < -0.01:
                    sentiment_signal = -1  # Bearish (negative funding rate)
                elif avg_rate > 0.01:
                    sentiment_signal = 1  # Bullish (positive funding rate)
                else:
                    sentiment_signal = 0  # Neutral
                
                result.loc[market_data.index[date_idx], 'fr_sentiment_signal'] = sentiment_signal
                
                # Calculate funding rate arbitrage opportunity
                if len(all_current_rates) > 1:
                    min_rate = min(all_current_rates)
                    max_rate = max(all_current_rates)
                    arb_opportunity = max_rate - min_rate
                    result.loc[market_data.index[date_idx], 'fr_arb_opportunity'] = arb_opportunity
            
            # Calculate funding payments impact
            # In a real implementation, you would calculate the impact of funding payments on position P&L
            # Here we just use a simple approximation
            if 'fr_avg_rate' in result.columns:
                avg_rate = result.loc[market_data.index[date_idx], 'fr_avg_rate']
                # Assuming 3x leverage
                leverage = 3.0
                funding_impact = avg_rate * leverage
                result.loc[market_data.index[date_idx], 'fr_funding_impact'] = funding_impact
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'fr_avg_rate',
            'fr_rate_dispersion',
            'fr_rate_zscore',
            'fr_sentiment_signal',
            'fr_arb_opportunity',
            'fr_funding_impact'
        ]
        
        # Add exchange-specific features
        for exchange in self.exchanges:
            feature_names.extend([
                f'fr_{exchange}_current_rate',
                f'fr_{exchange}_daily_rate',
                f'fr_{exchange}_mean_rate',
                f'fr_{exchange}_rate_trend',
                f'fr_{exchange}_rate_volatility'
            ])
            
            if self.include_predictions:
                feature_names.append(f'fr_{exchange}_predicted_rate')
        
        return feature_names