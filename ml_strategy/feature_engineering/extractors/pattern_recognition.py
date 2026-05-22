import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import BaseFeatureExtractor, TechnicalIndicatorExtractor


class CandlestickPatternExtractor(BaseFeatureExtractor):
    """
    Candlestick Pattern feature extractor.
    
    Identifies common candlestick patterns that can signal potential market reversals or continuation.
    """
    
    def __init__(self, name: str = "candlestick_patterns", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Candlestick Pattern extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - open_column: The column name for open price data (default: 'open')
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
                - patterns: List of patterns to detect (default: all)
        """
        super().__init__(name, config)
        self.open_column = self.config.get("open_column", "open")
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")
        self.patterns = self.config.get("patterns", None)  # None means all patterns
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Extract candlestick pattern features from market data."""
        required_columns = [self.open_column, self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")
        
        open_price = market_data[self.open_column]
        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Calculate basic candlestick properties
        body_size = abs(close - open_price)
        upper_shadow = high - np.maximum(open_price, close)
        lower_shadow = np.minimum(open_price, close) - low
        total_range = high - low
        
        # Normalize sizes by the average range
        avg_range = total_range.rolling(window=14).mean()
        norm_body = body_size / avg_range
        norm_upper_shadow = upper_shadow / avg_range
        norm_lower_shadow = lower_shadow / avg_range
        
        # Bullish or bearish candle
        is_bullish = close > open_price
        
        # Detect patterns
        
        # 1. Doji
        doji = (norm_body < 0.1) & (total_range > 0)
        
        # 2. Hammer
        hammer = (
            (norm_body < 0.3) & 
            (norm_lower_shadow > 2 * norm_body) & 
            (norm_upper_shadow < 0.1)
        )
        
        # 3. Inverted Hammer
        inverted_hammer = (
            (norm_body < 0.3) & 
            (norm_upper_shadow > 2 * norm_body) & 
            (norm_lower_shadow < 0.1)
        )
        
        # 4. Bullish Engulfing
        bullish_engulfing = (
            is_bullish & 
            ~is_bullish.shift(1) & 
            (open_price < close.shift(1)) & 
            (close > open_price.shift(1))
        )
        
        # 5. Bearish Engulfing
        bearish_engulfing = (
            ~is_bullish & 
            is_bullish.shift(1) & 
            (open_price > close.shift(1)) & 
            (close < open_price.shift(1))
        )
        
        # 6. Morning Star (simplified)
        morning_star = (
            is_bullish & 
            (norm_body > 0.5) & 
            (norm_body.shift(1) < 0.2) & 
            ~is_bullish.shift(2) & 
            (norm_body.shift(2) > 0.5) & 
            (close > (open_price.shift(2) + close.shift(2)) / 2)
        )
        
        # 7. Evening Star (simplified)
        evening_star = (
            ~is_bullish & 
            (norm_body > 0.5) & 
            (norm_body.shift(1) < 0.2) & 
            is_bullish.shift(2) & 
            (norm_body.shift(2) > 0.5) & 
            (close < (open_price.shift(2) + close.shift(2)) / 2)
        )
        
        # 8. Shooting Star
        shooting_star = (
            ~is_bullish & 
            (norm_body < 0.3) & 
            (norm_upper_shadow > 2 * norm_body) & 
            (norm_lower_shadow < 0.1) & 
            is_bullish.shift(1)
        )
        
        # 9. Hanging Man
        hanging_man = (
            ~is_bullish & 
            (norm_body < 0.3) & 
            (norm_lower_shadow > 2 * norm_body) & 
            (norm_upper_shadow < 0.1) & 
            is_bullish.shift(1)
        )
        
        # 10. Three White Soldiers
        three_white_soldiers = (
            is_bullish & 
            is_bullish.shift(1) & 
            is_bullish.shift(2) & 
            (close > close.shift(1)) & 
            (close.shift(1) > close.shift(2)) & 
            (open_price > open_price.shift(1)) & 
            (open_price.shift(1) > open_price.shift(2)) & 
            (norm_upper_shadow < 0.2) & 
            (norm_upper_shadow.shift(1) < 0.2) & 
            (norm_upper_shadow.shift(2) < 0.2)
        )
        
        # 11. Three Black Crows
        three_black_crows = (
            ~is_bullish & 
            ~is_bullish.shift(1) & 
            ~is_bullish.shift(2) & 
            (close < close.shift(1)) & 
            (close.shift(1) < close.shift(2)) & 
            (open_price < open_price.shift(1)) & 
            (open_price.shift(1) < open_price.shift(2)) & 
            (norm_lower_shadow < 0.2) & 
            (norm_lower_shadow.shift(1) < 0.2) & 
            (norm_lower_shadow.shift(2) < 0.2)
        )
        
        # Store pattern detection results
        result['doji'] = doji.astype(int)
        result['hammer'] = hammer.astype(int)
        result['inverted_hammer'] = inverted_hammer.astype(int)
        result['bullish_engulfing'] = bullish_engulfing.astype(int)
        result['bearish_engulfing'] = bearish_engulfing.astype(int)
        result['morning_star'] = morning_star.astype(int)
        result['evening_star'] = evening_star.astype(int)
        result['shooting_star'] = shooting_star.astype(int)
        result['hanging_man'] = hanging_man.astype(int)
        result['three_white_soldiers'] = three_white_soldiers.astype(int)
        result['three_black_crows'] = three_black_crows.astype(int)
        
        # Calculate bullish and bearish pattern counts
        bullish_patterns = (
            result['hammer'] + 
            result['inverted_hammer'] + 
            result['bullish_engulfing'] + 
            result['morning_star'] + 
            result['three_white_soldiers']
        )
        
        bearish_patterns = (
            result['shooting_star'] + 
            result['hanging_man'] + 
            result['bearish_engulfing'] + 
            result['evening_star'] + 
            result['three_black_crows']
        )
        
        result['bullish_pattern_count'] = bullish_patterns
        result['bearish_pattern_count'] = bearish_patterns
        result['pattern_signal'] = bullish_patterns - bearish_patterns
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return [
            'doji', 'hammer', 'inverted_hammer', 'bullish_engulfing', 'bearish_engulfing',
            'morning_star', 'evening_star', 'shooting_star', 'hanging_man',
            'three_white_soldiers', 'three_black_crows',
            'bullish_pattern_count', 'bearish_pattern_count', 'pattern_signal'
        ]


class ChartPatternExtractor(BaseFeatureExtractor):
    """
    Chart Pattern feature extractor.
    
    Identifies common chart patterns such as head and shoulders, double tops/bottoms, etc.
    """
    
    def __init__(self, name: str = "chart_patterns", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Chart Pattern extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for pattern detection (default: 20)
                - price_column: The column name for price data (default: 'close')
                - threshold: Threshold for peak detection (default: 0.03)
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 20)
        self.price_column = self.config.get("price_column", "close")
        self.threshold = self.config.get("threshold", 0.03)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Extract chart pattern features from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")
        
        price = market_data[self.price_column]
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Detect peaks and troughs
        peaks, troughs = self._detect_peaks_and_troughs(price)
        
        # Detect patterns
        double_top = self._detect_double_top(price, peaks)
        double_bottom = self._detect_double_bottom(price, troughs)
        head_and_shoulders = self._detect_head_and_shoulders(price, peaks, troughs)
        inverse_head_and_shoulders = self._detect_inverse_head_and_shoulders(price, peaks, troughs)
        
        # Store pattern detection results
        result['double_top'] = double_top.astype(int)
        result['double_bottom'] = double_bottom.astype(int)
        result['head_and_shoulders'] = head_and_shoulders.astype(int)
        result['inverse_head_and_shoulders'] = inverse_head_and_shoulders.astype(int)
        
        # Calculate bullish and bearish pattern counts
        bullish_patterns = result['double_bottom'] + result['inverse_head_and_shoulders']
        bearish_patterns = result['double_top'] + result['head_and_shoulders']
        
        result['chart_bullish_count'] = bullish_patterns
        result['chart_bearish_count'] = bearish_patterns
        result['chart_pattern_signal'] = bullish_patterns - bearish_patterns
        
        return result
    
    def _detect_peaks_and_troughs(self, price: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """
        Detect peaks and troughs in the price series.
        
        Args:
            price: Price series
            
        Returns:
            Tuple of (peaks, troughs) series
        """
        # Calculate rolling max and min
        rolling_max = price.rolling(window=self.window, center=True).max()
        rolling_min = price.rolling(window=self.window, center=True).min()
        
        # Detect peaks
        peaks = (price == rolling_max) & (price.shift(self.window//2) < price) & (price.shift(-self.window//2) < price)
        
        # Detect troughs
        troughs = (price == rolling_min) & (price.shift(self.window//2) > price) & (price.shift(-self.window//2) > price)
        
        return peaks, troughs
    
    def _detect_double_top(self, price: pd.Series, peaks: pd.Series) -> pd.Series:
        """
        Detect double top pattern.
        
        Args:
            price: Price series
            peaks: Series indicating peaks
            
        Returns:
            Series indicating double top pattern
        """
        double_top = pd.Series(False, index=price.index)
        
        # Get peak indices
        peak_indices = peaks[peaks].index
        
        # Need at least 2 peaks
        if len(peak_indices) < 2:
            return double_top
        
        # Check for double tops
        for i in range(1, len(peak_indices)):
            idx1 = peak_indices[i-1]
            idx2 = peak_indices[i]
            
            # Check if peaks are within threshold
            if abs(price[idx1] - price[idx2]) / price[idx1] < self.threshold:
                # Check if there's a trough between the peaks
                between_indices = price[idx1:idx2].idxmin()
                if between_indices and price[between_indices] < min(price[idx1], price[idx2]) * 0.97:
                    double_top[idx2] = True
        
        return double_top
    
    def _detect_double_bottom(self, price: pd.Series, troughs: pd.Series) -> pd.Series:
        """
        Detect double bottom pattern.
        
        Args:
            price: Price series
            troughs: Series indicating troughs
            
        Returns:
            Series indicating double bottom pattern
        """
        double_bottom = pd.Series(False, index=price.index)
        
        # Get trough indices
        trough_indices = troughs[troughs].index
        
        # Need at least 2 troughs
        if len(trough_indices) < 2:
            return double_bottom
        
        # Check for double bottoms
        for i in range(1, len(trough_indices)):
            idx1 = trough_indices[i-1]
            idx2 = trough_indices[i]
            
            # Check if troughs are within threshold
            if abs(price[idx1] - price[idx2]) / price[idx1] < self.threshold:
                # Check if there's a peak between the troughs
                between_indices = price[idx1:idx2].idxmax()
                if between_indices and price[between_indices] > max(price[idx1], price[idx2]) * 1.03:
                    double_bottom[idx2] = True
        
        return double_bottom
    
    def _detect_head_and_shoulders(self, price: pd.Series, peaks: pd.Series, troughs: pd.Series) -> pd.Series:
        """
        Detect head and shoulders pattern.
        
        Args:
            price: Price series
            peaks: Series indicating peaks
            troughs: Series indicating troughs
            
        Returns:
            Series indicating head and shoulders pattern
        """
        head_and_shoulders = pd.Series(False, index=price.index)
        
        # Get peak and trough indices
        peak_indices = peaks[peaks].index
        trough_indices = troughs[troughs].index
        
        # Need at least 3 peaks and 2 troughs
        if len(peak_indices) < 3 or len(trough_indices) < 2:
            return head_and_shoulders
        
        # Check for head and shoulders pattern
        for i in range(2, len(peak_indices)):
            left_shoulder_idx = peak_indices[i-2]
            head_idx = peak_indices[i-1]
            right_shoulder_idx = peak_indices[i]
            
            # Check if head is higher than shoulders
            if (price[head_idx] > price[left_shoulder_idx] and 
                price[head_idx] > price[right_shoulder_idx] and
                abs(price[left_shoulder_idx] - price[right_shoulder_idx]) / price[left_shoulder_idx] < self.threshold):
                
                # Check if there are troughs between peaks
                left_trough = None
                right_trough = None
                
                for t_idx in trough_indices:
                    if left_shoulder_idx < t_idx < head_idx:
                        left_trough = t_idx
                    elif head_idx < t_idx < right_shoulder_idx:
                        right_trough = t_idx
                
                if left_trough and right_trough and abs(price[left_trough] - price[right_trough]) / price[left_trough] < self.threshold:
                    head_and_shoulders[right_shoulder_idx] = True
        
        return head_and_shoulders
    
    def _detect_inverse_head_and_shoulders(self, price: pd.Series, peaks: pd.Series, troughs: pd.Series) -> pd.Series:
        """
        Detect inverse head and shoulders pattern.
        
        Args:
            price: Price series
            peaks: Series indicating peaks
            troughs: Series indicating troughs
            
        Returns:
            Series indicating inverse head and shoulders pattern
        """
        inverse_head_and_shoulders = pd.Series(False, index=price.index)
        
        # Get peak and trough indices
        peak_indices = peaks[peaks].index
        trough_indices = troughs[troughs].index
        
        # Need at least 3 troughs and 2 peaks
        if len(trough_indices) < 3 or len(peak_indices) < 2:
            return inverse_head_and_shoulders
        
        # Check for inverse head and shoulders pattern
        for i in range(2, len(trough_indices)):
            left_shoulder_idx = trough_indices[i-2]
            head_idx = trough_indices[i-1]
            right_shoulder_idx = trough_indices[i]
            
            # Check if head is lower than shoulders
            if (price[head_idx] < price[left_shoulder_idx] and 
                price[head_idx] < price[right_shoulder_idx] and
                abs(price[left_shoulder_idx] - price[right_shoulder_idx]) / price[left_shoulder_idx] < self.threshold):
                
                # Check if there are peaks between troughs
                left_peak = None
                right_peak = None
                
                for p_idx in peak_indices:
                    if left_shoulder_idx < p_idx < head_idx:
                        left_peak = p_idx
                    elif head_idx < p_idx < right_shoulder_idx:
                        right_peak = p_idx
                
                if left_peak and right_peak and abs(price[left_peak] - price[right_peak]) / price[left_peak] < self.threshold:
                    inverse_head_and_shoulders[right_shoulder_idx] = True
        
        return inverse_head_and_shoulders
    
    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return [
            'double_top', 'double_bottom', 'head_and_shoulders', 'inverse_head_and_shoulders',
            'chart_bullish_count', 'chart_bearish_count', 'chart_pattern_signal'
        ]