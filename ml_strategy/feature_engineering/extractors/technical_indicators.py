import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import TechnicalIndicatorExtractor


class RSIExtractor(TechnicalIndicatorExtractor):
    """
    Relative Strength Index (RSI) feature extractor.

    RSI is a momentum oscillator that measures the speed and change of price movements.
    It oscillates between 0 and 100 and is typically used to identify overbought or oversold
    conditions in a market.
    """

    def __init__(self, name: str = "rsi", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the RSI extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for RSI calculation (default: 14)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 14)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the RSI indicator from market data.

        Args:
            market_data: A pandas DataFrame containing market data with a price column

        Returns:
            A pandas DataFrame containing the RSI values
        """
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate price changes
        delta = market_data[self.price_column].diff()

        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Calculate average gain and loss over the period
        avg_gain = gain.rolling(window=self.period).mean()
        avg_loss = loss.rolling(window=self.period).mean()

        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result[f'rsi_{self.period}'] = rsi

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [f'rsi_{self.period}']


class MACDExtractor(TechnicalIndicatorExtractor):
    """
    Moving Average Convergence Divergence (MACD) feature extractor.

    MACD is a trend-following momentum indicator that shows the relationship
    between two moving averages of a security's price.
    """

    def __init__(self, name: str = "macd", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the MACD extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - fast_period: The period for the fast EMA (default: 12)
                - slow_period: The period for the slow EMA (default: 26)
                - signal_period: The period for the signal line (default: 9)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.fast_period = self.config.get("fast_period", 12)
        self.slow_period = self.config.get("slow_period", 26)
        self.signal_period = self.config.get("signal_period", 9)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the MACD indicator from market data.

        Args:
            market_data: A pandas DataFrame containing market data with a price column

        Returns:
            A pandas DataFrame containing the MACD values
        """
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate fast and slow EMAs
        fast_ema = market_data[self.price_column].ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = market_data[self.price_column].ewm(span=self.slow_period, adjust=False).mean()

        # Calculate MACD line
        macd_line = fast_ema - slow_ema

        # Calculate signal line
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()

        # Calculate histogram
        histogram = macd_line - signal_line

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result[f'macd_line'] = macd_line
        result[f'macd_signal'] = signal_line
        result[f'macd_histogram'] = histogram

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return ['macd_line', 'macd_signal', 'macd_histogram']


class BollingerBandsExtractor(TechnicalIndicatorExtractor):
    """
    Bollinger Bands feature extractor.

    Bollinger Bands are a type of statistical chart characterizing the prices and volatility
    over time of a financial instrument, using a formulaic method propounded by John Bollinger.
    """

    def __init__(self, name: str = "bollinger_bands", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Bollinger Bands extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for the moving average (default: 20)
                - num_std: The number of standard deviations for the bands (default: 2)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 20)
        self.num_std = self.config.get("num_std", 2)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the Bollinger Bands indicator from market data.

        Args:
            market_data: A pandas DataFrame containing market data with a price column

        Returns:
            A pandas DataFrame containing the Bollinger Bands values
        """
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate middle band (simple moving average)
        middle_band = market_data[self.price_column].rolling(window=self.period).mean()

        # Calculate standard deviation
        std_dev = market_data[self.price_column].rolling(window=self.period).std()

        # Calculate upper and lower bands
        upper_band = middle_band + (std_dev * self.num_std)
        lower_band = middle_band - (std_dev * self.num_std)

        # Calculate bandwidth and %B
        bandwidth = (upper_band - lower_band) / middle_band
        percent_b = (market_data[self.price_column] - lower_band) / (upper_band - lower_band)

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result[f'bb_middle'] = middle_band
        result[f'bb_upper'] = upper_band
        result[f'bb_lower'] = lower_band
        result[f'bb_bandwidth'] = bandwidth
        result[f'bb_percent_b'] = percent_b

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return ['bb_middle', 'bb_upper', 'bb_lower', 'bb_bandwidth', 'bb_percent_b']


class AdaptiveRSIExtractor(TechnicalIndicatorExtractor):
    """
    Adaptive Relative Strength Index (RSI) feature extractor.

    Automatically adjusts the RSI period based on market volatility.
    """

    def __init__(self, name: str = "adaptive_rsi", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Adaptive RSI extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - base_period: The base period for RSI calculation (default: 14)
                - volatility_window: Window for volatility calculation (default: 20)
                - min_period: Minimum RSI period (default: 5)
                - max_period: Maximum RSI period (default: 30)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.base_period = self.config.get("base_period", 14)
        self.volatility_window = self.config.get("volatility_window", 20)
        self.min_period = self.config.get("min_period", 5)
        self.max_period = self.config.get("max_period", 30)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Adaptive RSI indicator from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate price volatility (using ATR-like approach)
        high = market_data['high'] if 'high' in market_data.columns else market_data[self.price_column]
        low = market_data['low'] if 'low' in market_data.columns else market_data[self.price_column]
        close = market_data[self.price_column]

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.volatility_window).mean()

        # Normalize ATR to get volatility factor (0-1)
        volatility_factor = atr / close
        volatility_factor = volatility_factor / volatility_factor.rolling(window=100).max().fillna(volatility_factor)

        # Calculate adaptive period
        adaptive_period = self.min_period + (self.max_period - self.min_period) * (1 - volatility_factor)
        adaptive_period = adaptive_period.round().astype(int).clip(self.min_period, self.max_period)

        # Calculate RSI with adaptive period (this is a simplified approach)
        delta = market_data[self.price_column].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Use exponential moving average with adaptive period
        avg_gain = gain.ewm(span=adaptive_period, min_periods=1).mean()
        avg_loss = loss.ewm(span=adaptive_period, min_periods=1).mean()

        rs = avg_gain / avg_loss.replace(0, 1e-9)  # Avoid division by zero
        rsi = 100 - (100 / (1 + rs))

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['adaptive_rsi'] = rsi
        result['adaptive_period'] = adaptive_period

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['adaptive_rsi', 'adaptive_period']


class AdaptiveMAExtractor(TechnicalIndicatorExtractor):
    """
    Adaptive Moving Average feature extractor.

    Automatically adjusts the moving average period based on market volatility.
    """

    def __init__(self, name: str = "adaptive_ma", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Adaptive MA extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - base_period: The base period for MA calculation (default: 20)
                - volatility_window: Window for volatility calculation (default: 20)
                - min_period: Minimum MA period (default: 5)
                - max_period: Maximum MA period (default: 50)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.base_period = self.config.get("base_period", 20)
        self.volatility_window = self.config.get("volatility_window", 20)
        self.min_period = self.config.get("min_period", 5)
        self.max_period = self.config.get("max_period", 50)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Adaptive Moving Average indicator from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate price volatility using standard deviation
        volatility = market_data[self.price_column].rolling(window=self.volatility_window).std()

        # Normalize volatility to get volatility factor (0-1)
        volatility_factor = volatility / market_data[self.price_column]
        volatility_factor = volatility_factor / volatility_factor.rolling(window=100).max().fillna(volatility_factor)

        # Calculate adaptive period
        adaptive_period = self.min_period + (self.max_period - self.min_period) * (1 - volatility_factor)
        adaptive_period = adaptive_period.round().astype(int).clip(self.min_period, self.max_period)

        # Calculate adaptive moving average
        # We'll use a weighted approach since we can't have variable window sizes per row
        adaptive_ma = pd.Series(index=market_data.index, dtype=float)

        for i in range(len(market_data)):
            if i < self.min_period:
                adaptive_ma.iloc[i] = np.nan
                continue

            period = min(i, adaptive_period.iloc[i])
            adaptive_ma.iloc[i] = market_data[self.price_column].iloc[i-period:i+1].mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['adaptive_ma'] = adaptive_ma
        result['adaptive_period'] = adaptive_period

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['adaptive_ma', 'adaptive_period']


class KAMAExtractor(TechnicalIndicatorExtractor):
    """
    Kaufman Adaptive Moving Average (KAMA) feature extractor.

    KAMA is a moving average designed to account for market noise or volatility.
    """

    def __init__(self, name: str = "kama", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the KAMA extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for efficiency ratio calculation (default: 10)
                - fast_ema: Fast EMA period (default: 2)
                - slow_ema: Slow EMA period (default: 30)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 10)
        self.fast_ema = self.config.get("fast_ema", 2)
        self.slow_ema = self.config.get("slow_ema", 30)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the KAMA indicator from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        close = market_data[self.price_column]

        # Calculate direction (price change)
        direction = abs(close - close.shift(self.period))

        # Calculate volatility (sum of absolute price changes)
        volatility = abs(close.diff()).rolling(window=self.period).sum()

        # Calculate efficiency ratio
        efficiency_ratio = direction / volatility
        efficiency_ratio = efficiency_ratio.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Calculate smoothing constant
        fast_alpha = 2 / (self.fast_ema + 1)
        slow_alpha = 2 / (self.slow_ema + 1)
        smoothing_constant = (efficiency_ratio * (fast_alpha - slow_alpha) + slow_alpha) ** 2

        # Calculate KAMA
        kama = pd.Series(index=close.index, dtype=float)
        kama.iloc[self.period - 1] = close.iloc[self.period - 1]  # Initialize KAMA with the first available price

        for i in range(self.period, len(close)):
            kama.iloc[i] = kama.iloc[i-1] + smoothing_constant.iloc[i] * (close.iloc[i] - kama.iloc[i-1])

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['kama'] = kama
        result['efficiency_ratio'] = efficiency_ratio

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['kama', 'efficiency_ratio']


class OBVExtractor(TechnicalIndicatorExtractor):
    """
    On-Balance Volume (OBV) feature extractor.

    OBV measures buying and selling pressure as a cumulative indicator that adds volume on up days
    and subtracts volume on down days.
    """

    def __init__(self, name: str = "obv", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the OBV extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: The column name for price data (default: 'close')
                - volume_column: The column name for volume data (default: 'volume')
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.volume_column = self.config.get("volume_column", "volume")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the OBV indicator from market data."""
        required_columns = [self.price_column, self.volume_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        close = market_data[self.price_column]
        volume = market_data[self.volume_column]

        # Calculate price direction
        price_direction = np.sign(close.diff())

        # Calculate OBV
        obv = (volume * price_direction).fillna(0).cumsum()

        # Calculate OBV EMA for signal line
        obv_ema = obv.ewm(span=20, adjust=False).mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['obv'] = obv
        result['obv_ema'] = obv_ema
        result['obv_slope'] = obv.diff(5) / 5  # 5-period slope

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['obv', 'obv_ema', 'obv_slope']


class AccumulationDistributionExtractor(TechnicalIndicatorExtractor):
    """
    Accumulation/Distribution Line feature extractor.

    The A/D Line measures the cumulative flow of money into and out of a security.
    It uses price and volume to determine whether a stock is being accumulated or distributed.
    """

    def __init__(self, name: str = "accum_dist", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Accumulation/Distribution extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
                - volume_column: The column name for volume data (default: 'volume')
        """
        super().__init__(name, config)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")
        self.volume_column = self.config.get("volume_column", "volume")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Accumulation/Distribution Line from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column, self.volume_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]
        volume = market_data[self.volume_column]

        # Calculate Money Flow Multiplier
        money_flow_multiplier = ((close - low) - (high - close)) / (high - low)
        money_flow_multiplier = money_flow_multiplier.replace([np.inf, -np.inf], 0).fillna(0)

        # Calculate Money Flow Volume
        money_flow_volume = money_flow_multiplier * volume

        # Calculate Accumulation/Distribution Line
        ad_line = money_flow_volume.cumsum()

        # Calculate A/D EMA for signal line
        ad_ema = ad_line.ewm(span=20, adjust=False).mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['ad_line'] = ad_line
        result['ad_ema'] = ad_ema
        result['ad_slope'] = ad_line.diff(5) / 5  # 5-period slope

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['ad_line', 'ad_ema', 'ad_slope']


class MFIExtractor(TechnicalIndicatorExtractor):
    """
    Money Flow Index (MFI) feature extractor.

    MFI is a momentum indicator that measures the flow of money into and out of a security over time.
    It is also known as volume-weighted RSI.
    """

    def __init__(self, name: str = "mfi", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the MFI extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for MFI calculation (default: 14)
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
                - volume_column: The column name for volume data (default: 'volume')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 14)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")
        self.volume_column = self.config.get("volume_column", "volume")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the MFI indicator from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column, self.volume_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]
        volume = market_data[self.volume_column]

        # Calculate typical price
        typical_price = (high + low + close) / 3

        # Calculate raw money flow
        raw_money_flow = typical_price * volume

        # Calculate money flow ratio
        positive_flow = pd.Series(0, index=market_data.index)
        negative_flow = pd.Series(0, index=market_data.index)

        # Determine positive and negative money flow
        price_change = typical_price.diff()
        positive_flow[price_change > 0] = raw_money_flow[price_change > 0]
        negative_flow[price_change < 0] = raw_money_flow[price_change < 0]

        # Calculate positive and negative money flow sums
        positive_flow_sum = positive_flow.rolling(window=self.period).sum()
        negative_flow_sum = negative_flow.rolling(window=self.period).sum()

        # Calculate money flow ratio
        money_flow_ratio = positive_flow_sum / negative_flow_sum.replace(0, 1e-9)  # Avoid division by zero

        # Calculate MFI
        mfi = 100 - (100 / (1 + money_flow_ratio))

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['mfi'] = mfi

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['mfi']


class ATRExtractor(TechnicalIndicatorExtractor):
    """
    Average True Range (ATR) feature extractor.

    ATR measures market volatility by decomposing the entire range of an asset price for a period.
    """

    def __init__(self, name: str = "atr", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the ATR extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for ATR calculation (default: 14)
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 14)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the ATR indicator from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]

        # Calculate true range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Calculate ATR
        atr = true_range.rolling(window=self.period).mean()

        # Calculate normalized ATR (ATR as percentage of price)
        normalized_atr = atr / close * 100

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['atr'] = atr
        result['normalized_atr'] = normalized_atr

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['atr', 'normalized_atr']


class KeltnerChannelsExtractor(TechnicalIndicatorExtractor):
    """
    Keltner Channels feature extractor.

    Keltner Channels are volatility-based envelopes set above and below an EMA.
    """

    def __init__(self, name: str = "keltner_channels", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Keltner Channels extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - ema_period: The period for the EMA calculation (default: 20)
                - atr_period: The period for the ATR calculation (default: 10)
                - multiplier: The multiplier for the ATR (default: 2)
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
        """
        super().__init__(name, config)
        self.ema_period = self.config.get("ema_period", 20)
        self.atr_period = self.config.get("atr_period", 10)
        self.multiplier = self.config.get("multiplier", 2)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Keltner Channels indicator from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]

        # Calculate EMA
        middle_line = close.ewm(span=self.ema_period, adjust=False).mean()

        # Calculate ATR
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.atr_period).mean()

        # Calculate upper and lower bands
        upper_band = middle_line + (atr * self.multiplier)
        lower_band = middle_line - (atr * self.multiplier)

        # Calculate width and position
        width = (upper_band - lower_band) / middle_line
        position = (close - lower_band) / (upper_band - lower_band)

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['keltner_middle'] = middle_line
        result['keltner_upper'] = upper_band
        result['keltner_lower'] = lower_band
        result['keltner_width'] = width
        result['keltner_position'] = position

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['keltner_middle', 'keltner_upper', 'keltner_lower', 'keltner_width', 'keltner_position']


class HistoricalVolatilityExtractor(TechnicalIndicatorExtractor):
    """
    Historical Volatility feature extractor.

    Historical Volatility measures the dispersion of returns for a given security or market index.
    """

    def __init__(self, name: str = "historical_volatility", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Historical Volatility extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for volatility calculation (default: 20)
                - price_column: The column name for price data (default: 'close')
                - annualization_factor: Factor to annualize volatility (default: 252 for daily data)
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 20)
        self.price_column = self.config.get("price_column", "close")
        self.annualization_factor = self.config.get("annualization_factor", 252)

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Historical Volatility indicator from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        # Calculate daily returns
        returns = market_data[self.price_column].pct_change()

        # Calculate rolling standard deviation of returns
        rolling_std = returns.rolling(window=self.period).std()

        # Calculate annualized volatility
        annualized_volatility = rolling_std * np.sqrt(self.annualization_factor)

        # Calculate volatility ratio (current volatility / historical volatility)
        volatility_ratio = rolling_std / rolling_std.rolling(window=100).mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['historical_volatility'] = annualized_volatility * 100  # Convert to percentage
        result['volatility_ratio'] = volatility_ratio

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['historical_volatility', 'volatility_ratio']


class StochasticOscillatorExtractor(TechnicalIndicatorExtractor):
    """
    Stochastic Oscillator feature extractor.

    The Stochastic Oscillator is a momentum indicator that shows the location of the close
    relative to the high-low range over a set number of periods.
    """

    def __init__(self, name: str = "stochastic", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Stochastic Oscillator extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - k_period: The period for %K calculation (default: 14)
                - d_period: The period for %D calculation (default: 3)
                - slowing: The slowing period (default: 3)
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
        """
        super().__init__(name, config)
        self.k_period = self.config.get("k_period", 14)
        self.d_period = self.config.get("d_period", 3)
        self.slowing = self.config.get("slowing", 3)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Stochastic Oscillator indicator from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]

        # Calculate %K (Fast Stochastic)
        lowest_low = low.rolling(window=self.k_period).min()
        highest_high = high.rolling(window=self.k_period).max()

        # Handle case where highest_high equals lowest_low
        range_diff = highest_high - lowest_low
        range_diff = range_diff.replace(0, 1e-9)  # Avoid division by zero

        fast_k = 100 * ((close - lowest_low) / range_diff)

        # Apply slowing if specified
        if self.slowing > 1:
            slow_k = fast_k.rolling(window=self.slowing).mean()
        else:
            slow_k = fast_k

        # Calculate %D (Slow Stochastic)
        slow_d = slow_k.rolling(window=self.d_period).mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['stoch_k'] = slow_k
        result['stoch_d'] = slow_d

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['stoch_k', 'stoch_d']


class WilliamsRExtractor(TechnicalIndicatorExtractor):
    """
    Williams %R feature extractor.

    Williams %R is a momentum indicator that measures overbought and oversold levels.
    It is similar to the Stochastic Oscillator but with a reversed scale.
    """

    def __init__(self, name: str = "williams_r", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Williams %R extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for calculation (default: 14)
                - high_column: The column name for high price data (default: 'high')
                - low_column: The column name for low price data (default: 'low')
                - close_column: The column name for close price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 14)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the Williams %R indicator from market data."""
        required_columns = [self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]

        # Calculate highest high and lowest low
        highest_high = high.rolling(window=self.period).max()
        lowest_low = low.rolling(window=self.period).min()

        # Handle case where highest_high equals lowest_low
        range_diff = highest_high - lowest_low
        range_diff = range_diff.replace(0, 1e-9)  # Avoid division by zero

        # Calculate Williams %R
        williams_r = -100 * ((highest_high - close) / range_diff)

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['williams_r'] = williams_r

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['williams_r']


class ROCExtractor(TechnicalIndicatorExtractor):
    """
    Rate of Change (ROC) feature extractor.

    ROC measures the percentage change in price between the current price and the price n periods ago.
    """

    def __init__(self, name: str = "roc", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the ROC extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - period: The period for ROC calculation (default: 10)
                - price_column: The column name for price data (default: 'close')
        """
        super().__init__(name, config)
        self.period = self.config.get("period", 10)
        self.price_column = self.config.get("price_column", "close")

    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate the ROC indicator from market data."""
        if self.price_column not in market_data.columns:
            raise ValueError(f"Price column '{self.price_column}' not found in market data")

        price = market_data[self.price_column]

        # Calculate ROC
        roc = ((price / price.shift(self.period)) - 1) * 100

        # Calculate ROC moving average
        roc_ma = roc.rolling(window=self.period).mean()

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        result['roc'] = roc
        result['roc_ma'] = roc_ma

        return result

    def get_feature_names(self) -> List[str]:
        """Get the names of the features that this extractor produces."""
        return ['roc', 'roc_ma']
