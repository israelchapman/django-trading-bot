import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import BaseFeatureExtractor
from scipy.stats import percentileofscore


class OrderBookImbalanceExtractor(BaseFeatureExtractor):
    """
    Order Book Imbalance feature extractor.

    Extracts features related to the imbalance between buy and sell orders in the order book,
    which can provide insights into short-term price movements.
    """

    def __init__(self, name: str = "order_book_imbalance", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Order Book Imbalance extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - levels: Number of price levels to consider (default: 10)
                - bid_column_prefix: Prefix for bid columns (default: 'bid_')
                - ask_column_prefix: Prefix for ask columns (default: 'ask_')
                - volume_suffix: Suffix for volume columns (default: '_volume')
        """
        super().__init__(name, config)
        self.levels = self.config.get("levels", 10)
        self.bid_prefix = self.config.get("bid_column_prefix", "bid_")
        self.ask_prefix = self.config.get("ask_column_prefix", "ask_")
        self.volume_suffix = self.config.get("volume_suffix", "_volume")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract order book imbalance features from market data.

        Args:
            market_data: A pandas DataFrame containing order book data with bid and ask columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = []
        for i in range(1, self.levels + 1):
            required_columns.extend([
                f"{self.bid_prefix}{i}", 
                f"{self.bid_prefix}{i}{self.volume_suffix}",
                f"{self.ask_prefix}{i}", 
                f"{self.ask_prefix}{i}{self.volume_suffix}"
            ])

        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Calculate total bid and ask volumes
        bid_volumes = sum(market_data[f"{self.bid_prefix}{i}{self.volume_suffix}"] for i in range(1, self.levels + 1))
        ask_volumes = sum(market_data[f"{self.ask_prefix}{i}{self.volume_suffix}"] for i in range(1, self.levels + 1))

        # Calculate volume imbalance
        total_volume = bid_volumes + ask_volumes
        volume_imbalance = (bid_volumes - ask_volumes) / total_volume

        # Calculate weighted mid price
        bid_prices = np.array([market_data[f"{self.bid_prefix}{i}"] for i in range(1, self.levels + 1)])
        ask_prices = np.array([market_data[f"{self.ask_prefix}{i}"] for i in range(1, self.levels + 1)])
        bid_volumes_array = np.array([market_data[f"{self.bid_prefix}{i}{self.volume_suffix}"] for i in range(1, self.levels + 1)])
        ask_volumes_array = np.array([market_data[f"{self.ask_prefix}{i}{self.volume_suffix}"] for i in range(1, self.levels + 1)])

        weighted_bid = np.sum(bid_prices * bid_volumes_array, axis=0) / np.sum(bid_volumes_array, axis=0)
        weighted_ask = np.sum(ask_prices * ask_volumes_array, axis=0) / np.sum(ask_volumes_array, axis=0)
        weighted_mid = (weighted_bid + weighted_ask) / 2

        # Calculate price imbalance
        price_imbalance = (weighted_bid - weighted_ask) / weighted_mid

        # Calculate order book slope
        bid_slope = (market_data[f"{self.bid_prefix}1"] - market_data[f"{self.bid_prefix}{self.levels}"]) / self.levels
        ask_slope = (market_data[f"{self.ask_prefix}{self.levels}"] - market_data[f"{self.ask_prefix}1"]) / self.levels
        slope_imbalance = bid_slope - ask_slope

        # Store results
        result['ob_volume_imbalance'] = volume_imbalance
        result['ob_price_imbalance'] = price_imbalance
        result['ob_weighted_mid'] = weighted_mid
        result['ob_bid_slope'] = bid_slope
        result['ob_ask_slope'] = ask_slope
        result['ob_slope_imbalance'] = slope_imbalance

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'ob_volume_imbalance', 
            'ob_price_imbalance', 
            'ob_weighted_mid',
            'ob_bid_slope',
            'ob_ask_slope',
            'ob_slope_imbalance'
        ]


class OrderBookDepthExtractor(BaseFeatureExtractor):
    """
    Order Book Depth feature extractor.

    Extracts features related to the depth of the order book at various price levels,
    which can provide insights into market liquidity and potential price support/resistance.
    """

    def __init__(self, name: str = "order_book_depth", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Order Book Depth extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - levels: Number of price levels to consider (default: 10)
                - depth_levels: List of depth levels to calculate (default: [5, 10])
                - bid_column_prefix: Prefix for bid columns (default: 'bid_')
                - ask_column_prefix: Prefix for ask columns (default: 'ask_')
                - volume_suffix: Suffix for volume columns (default: '_volume')
                - price_column: Column name for reference price (default: 'close')
        """
        super().__init__(name, config)
        self.levels = self.config.get("levels", 10)
        self.depth_levels = self.config.get("depth_levels", [5, 10])
        self.bid_prefix = self.config.get("bid_column_prefix", "bid_")
        self.ask_prefix = self.config.get("ask_column_prefix", "ask_")
        self.volume_suffix = self.config.get("volume_suffix", "_volume")
        self.price_column = self.config.get("price_column", "close")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract order book depth features from market data.

        Args:
            market_data: A pandas DataFrame containing order book data with bid and ask columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.price_column]
        for i in range(1, self.levels + 1):
            required_columns.extend([
                f"{self.bid_prefix}{i}", 
                f"{self.bid_prefix}{i}{self.volume_suffix}",
                f"{self.ask_prefix}{i}", 
                f"{self.ask_prefix}{i}{self.volume_suffix}"
            ])

        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Calculate depth at various levels
        for depth in self.depth_levels:
            depth = min(depth, self.levels)

            # Calculate bid depth (volume)
            bid_depth_volume = sum(market_data[f"{self.bid_prefix}{i}{self.volume_suffix}"] for i in range(1, depth + 1))

            # Calculate ask depth (volume)
            ask_depth_volume = sum(market_data[f"{self.ask_prefix}{i}{self.volume_suffix}"] for i in range(1, depth + 1))

            # Calculate total depth
            total_depth_volume = bid_depth_volume + ask_depth_volume

            # Calculate depth imbalance
            depth_imbalance = (bid_depth_volume - ask_depth_volume) / total_depth_volume

            # Calculate depth as percentage of price
            reference_price = market_data[self.price_column]
            normalized_depth = total_depth_volume / reference_price

            # Calculate price range covered by depth
            bid_price_range = market_data[f"{self.bid_prefix}1"] - market_data[f"{self.bid_prefix}{depth}"]
            ask_price_range = market_data[f"{self.ask_prefix}{depth}"] - market_data[f"{self.ask_prefix}1"]
            total_price_range = bid_price_range + ask_price_range

            # Calculate depth density (volume per price unit)
            bid_density = bid_depth_volume / bid_price_range.replace(0, np.nan).fillna(1e-9)
            ask_density = ask_depth_volume / ask_price_range.replace(0, np.nan).fillna(1e-9)
            total_density = total_depth_volume / total_price_range.replace(0, np.nan).fillna(1e-9)

            # Store results
            result[f'ob_bid_depth_{depth}'] = bid_depth_volume
            result[f'ob_ask_depth_{depth}'] = ask_depth_volume
            result[f'ob_total_depth_{depth}'] = total_depth_volume
            result[f'ob_depth_imbalance_{depth}'] = depth_imbalance
            result[f'ob_normalized_depth_{depth}'] = normalized_depth
            result[f'ob_bid_density_{depth}'] = bid_density
            result[f'ob_ask_density_{depth}'] = ask_density
            result[f'ob_total_density_{depth}'] = total_density

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        feature_names = []
        for depth in self.depth_levels:
            feature_names.extend([
                f'ob_bid_depth_{depth}',
                f'ob_ask_depth_{depth}',
                f'ob_total_depth_{depth}',
                f'ob_depth_imbalance_{depth}',
                f'ob_normalized_depth_{depth}',
                f'ob_bid_density_{depth}',
                f'ob_ask_density_{depth}',
                f'ob_total_density_{depth}'
            ])
        return feature_names


class OrderBookSpreadExtractor(BaseFeatureExtractor):
    """
    Order Book Spread feature extractor.

    Extracts features related to the spread between bid and ask prices in the order book,
    which can provide insights into market liquidity and transaction costs.
    """

    def __init__(self, name: str = "order_book_spread", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Order Book Spread extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - bid_column_prefix: Prefix for bid columns (default: 'bid_')
                - ask_column_prefix: Prefix for ask columns (default: 'ask_')
                - volume_suffix: Suffix for volume columns (default: '_volume')
                - price_column: Column name for reference price (default: 'close')
                - window: Window size for rolling calculations (default: 20)
        """
        super().__init__(name, config)
        self.bid_prefix = self.config.get("bid_column_prefix", "bid_")
        self.ask_prefix = self.config.get("ask_column_prefix", "ask_")
        self.volume_suffix = self.config.get("volume_suffix", "_volume")
        self.price_column = self.config.get("price_column", "close")
        self.window = self.config.get("window", 20)

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract order book spread features from market data.

        Args:
            market_data: A pandas DataFrame containing order book data with bid and ask columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [
            self.price_column,
            f"{self.bid_prefix}1",
            f"{self.ask_prefix}1",
            f"{self.bid_prefix}1{self.volume_suffix}",
            f"{self.ask_prefix}1{self.volume_suffix}"
        ]

        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Calculate basic spread metrics
        best_bid = market_data[f"{self.bid_prefix}1"]
        best_ask = market_data[f"{self.ask_prefix}1"]
        mid_price = (best_bid + best_ask) / 2

        # Absolute spread
        absolute_spread = best_ask - best_bid

        # Relative spread (as percentage of mid price)
        relative_spread = absolute_spread / mid_price * 100

        # Relative spread (as percentage of reference price)
        reference_spread = absolute_spread / market_data[self.price_column] * 100

        # Calculate volume-weighted spread
        bid_volume = market_data[f"{self.bid_prefix}1{self.volume_suffix}"]
        ask_volume = market_data[f"{self.ask_prefix}1{self.volume_suffix}"]
        total_volume = bid_volume + ask_volume

        volume_weighted_spread = absolute_spread * (bid_volume * ask_volume) / (total_volume ** 2)

        # Calculate rolling spread metrics
        rolling_mean_spread = absolute_spread.rolling(window=self.window).mean()
        rolling_min_spread = absolute_spread.rolling(window=self.window).min()
        rolling_max_spread = absolute_spread.rolling(window=self.window).max()
        rolling_std_spread = absolute_spread.rolling(window=self.window).std()

        # Calculate spread volatility
        spread_volatility = rolling_std_spread / rolling_mean_spread

        # Calculate spread percentile (current spread relative to historical range)
        spread_range = rolling_max_spread - rolling_min_spread
        spread_percentile = (absolute_spread - rolling_min_spread) / spread_range.replace(0, np.nan).fillna(1)

        # Store results
        result['ob_absolute_spread'] = absolute_spread
        result['ob_relative_spread'] = relative_spread
        result['ob_reference_spread'] = reference_spread
        result['ob_volume_weighted_spread'] = volume_weighted_spread
        result['ob_rolling_mean_spread'] = rolling_mean_spread
        result['ob_rolling_min_spread'] = rolling_min_spread
        result['ob_rolling_max_spread'] = rolling_max_spread
        result['ob_rolling_std_spread'] = rolling_std_spread
        result['ob_spread_volatility'] = spread_volatility
        result['ob_spread_percentile'] = spread_percentile

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'ob_absolute_spread',
            'ob_relative_spread',
            'ob_reference_spread',
            'ob_volume_weighted_spread',
            'ob_rolling_mean_spread',
            'ob_rolling_min_spread',
            'ob_rolling_max_spread',
            'ob_rolling_std_spread',
            'ob_spread_volatility',
            'ob_spread_percentile'
        ]


class TradeFlowImbalanceExtractor(BaseFeatureExtractor):
    """
    Trade Flow Imbalance feature extractor.

    Extracts features related to the imbalance between buy and sell trades,
    which can provide insights into market sentiment and potential price movements.
    """

    def __init__(self, name: str = "trade_flow_imbalance", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Trade Flow Imbalance extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating trade flow metrics (default: 100)
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract trade flow imbalance features from market data.

        Args:
            market_data: A pandas DataFrame containing trade data with side, volume, and price columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.side_column, self.volume_column, self.price_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Calculate buy and sell volumes
        buy_volume = market_data[self.volume_column].where(is_buy, 0)
        sell_volume = market_data[self.volume_column].where(~is_buy, 0)

        # Calculate volume imbalance over window
        buy_volume_sum = buy_volume.rolling(window=self.window).sum()
        sell_volume_sum = sell_volume.rolling(window=self.window).sum()
        total_volume_sum = buy_volume_sum + sell_volume_sum
        volume_imbalance = (buy_volume_sum - sell_volume_sum) / total_volume_sum

        # Calculate trade count imbalance
        buy_count = is_buy.rolling(window=self.window).sum()
        sell_count = (~is_buy).rolling(window=self.window).sum()
        total_count = buy_count + sell_count
        count_imbalance = (buy_count - sell_count) / total_count

        # Calculate volume-weighted average price (VWAP)
        vwap_buy = (market_data[self.price_column] * buy_volume).rolling(window=self.window).sum() / buy_volume_sum
        vwap_sell = (market_data[self.price_column] * sell_volume).rolling(window=self.window).sum() / sell_volume_sum
        vwap_diff = vwap_buy - vwap_sell

        # Calculate average trade size
        avg_buy_size = buy_volume_sum / buy_count
        avg_sell_size = sell_volume_sum / sell_count
        size_imbalance = avg_buy_size / avg_sell_size - 1

        # Store results
        result['tf_volume_imbalance'] = volume_imbalance
        result['tf_count_imbalance'] = count_imbalance
        result['tf_vwap_diff'] = vwap_diff
        result['tf_size_imbalance'] = size_imbalance

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'tf_volume_imbalance', 
            'tf_count_imbalance', 
            'tf_vwap_diff',
            'tf_size_imbalance'
        ]


class TradeSizeDistributionExtractor(BaseFeatureExtractor):
    """
    Trade Size Distribution feature extractor.

    Extracts features related to the distribution of trade sizes,
    which can provide insights into market participation and potential price movements.
    """

    def __init__(self, name: str = "trade_size_distribution", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Trade Size Distribution extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating distribution metrics (default: 100)
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - side_column: Column name for trade side (default: 'side')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
                - size_percentiles: List of percentiles to calculate (default: [25, 50, 75, 90])
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.side_column = self.config.get("side_column", "side")
        self.buy_value = self.config.get("buy_value", "buy")
        self.size_percentiles = self.config.get("size_percentiles", [25, 50, 75, 90])

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract trade size distribution features from market data.

        Args:
            market_data: A pandas DataFrame containing trade data with volume and price columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.volume_column, self.price_column]
        if self.side_column:
            required_columns.append(self.side_column)

        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Calculate basic statistics
        volume = market_data[self.volume_column]

        # Calculate rolling statistics
        rolling_mean = volume.rolling(window=self.window).mean()
        rolling_median = volume.rolling(window=self.window).median()
        rolling_std = volume.rolling(window=self.window).std()
        rolling_skew = volume.rolling(window=self.window).skew()
        rolling_kurtosis = volume.rolling(window=self.window).kurt()

        # Calculate coefficient of variation (CV)
        cv = rolling_std / rolling_mean

        # Calculate percentiles
        percentiles = {}
        for p in self.size_percentiles:
            percentiles[p] = volume.rolling(window=self.window).quantile(p/100)

        # Calculate interquartile range (IQR)
        if 25 in self.size_percentiles and 75 in self.size_percentiles:
            iqr = percentiles[75] - percentiles[25]
        else:
            q25 = volume.rolling(window=self.window).quantile(0.25)
            q75 = volume.rolling(window=self.window).quantile(0.75)
            iqr = q75 - q25

        # Calculate relative size (current volume relative to rolling mean)
        relative_size = volume / rolling_mean

        # Calculate size percentile (current volume's percentile in the distribution)
        def rolling_percentile_rank(x, window):
            result = pd.Series(index=x.index, dtype=float)
            for i in range(window, len(x)):
                window_data = x.iloc[i-window:i]
                result.iloc[i] = percentileofscore(window_data, x.iloc[i])
            return result / 100

        # Calculate separate statistics for buy and sell trades if side column is available
        if self.side_column in market_data.columns:
            is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

            buy_volume = volume.where(is_buy, np.nan)
            sell_volume = volume.where(~is_buy, np.nan)

            # Calculate rolling statistics for buy trades
            buy_rolling_mean = buy_volume.rolling(window=self.window).mean()
            buy_rolling_median = buy_volume.rolling(window=self.window).median()
            buy_rolling_std = buy_volume.rolling(window=self.window).std()

            # Calculate rolling statistics for sell trades
            sell_rolling_mean = sell_volume.rolling(window=self.window).mean()
            sell_rolling_median = sell_volume.rolling(window=self.window).median()
            sell_rolling_std = sell_volume.rolling(window=self.window).std()

            # Calculate size ratio (buy/sell)
            size_ratio = buy_rolling_mean / sell_rolling_mean

            # Store buy/sell results
            result['tsd_buy_mean'] = buy_rolling_mean
            result['tsd_buy_median'] = buy_rolling_median
            result['tsd_buy_std'] = buy_rolling_std
            result['tsd_sell_mean'] = sell_rolling_mean
            result['tsd_sell_median'] = sell_rolling_median
            result['tsd_sell_std'] = sell_rolling_std
            result['tsd_size_ratio'] = size_ratio

        # Store results
        result['tsd_mean'] = rolling_mean
        result['tsd_median'] = rolling_median
        result['tsd_std'] = rolling_std
        result['tsd_cv'] = cv
        result['tsd_skew'] = rolling_skew
        result['tsd_kurtosis'] = rolling_kurtosis
        result['tsd_iqr'] = iqr
        result['tsd_relative_size'] = relative_size

        # Store percentiles
        for p in self.size_percentiles:
            result[f'tsd_percentile_{p}'] = percentiles[p]

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        feature_names = [
            'tsd_mean', 'tsd_median', 'tsd_std', 'tsd_cv',
            'tsd_skew', 'tsd_kurtosis', 'tsd_iqr', 'tsd_relative_size'
        ]

        # Add percentile feature names
        for p in self.size_percentiles:
            feature_names.append(f'tsd_percentile_{p}')

        # Add buy/sell feature names if side column is available
        if self.side_column:
            feature_names.extend([
                'tsd_buy_mean', 'tsd_buy_median', 'tsd_buy_std',
                'tsd_sell_mean', 'tsd_sell_median', 'tsd_sell_std',
                'tsd_size_ratio'
            ])

        return feature_names


class BuySellPressureExtractor(BaseFeatureExtractor):
    """
    Buy/Sell Pressure feature extractor.

    Extracts features related to the buying and selling pressure in the market,
    which can provide insights into market sentiment and potential price movements.
    """

    def __init__(self, name: str = "buy_sell_pressure", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Buy/Sell Pressure extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - short_window: Short window size for calculating pressure metrics (default: 20)
                - long_window: Long window size for calculating pressure metrics (default: 100)
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
                - bid_column: Column name for best bid price (default: 'bid_1')
                - ask_column: Column name for best ask price (default: 'ask_1')
        """
        super().__init__(name, config)
        self.short_window = self.config.get("short_window", 20)
        self.long_window = self.config.get("long_window", 100)
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")
        self.bid_column = self.config.get("bid_column", "bid_1")
        self.ask_column = self.config.get("ask_column", "ask_1")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract buy/sell pressure features from market data.

        Args:
            market_data: A pandas DataFrame containing trade data with side, volume, and price columns

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.side_column, self.volume_column, self.price_column]
        if self.bid_column and self.ask_column:
            required_columns.extend([self.bid_column, self.ask_column])

        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Calculate buy and sell volumes
        buy_volume = market_data[self.volume_column].where(is_buy, 0)
        sell_volume = market_data[self.volume_column].where(~is_buy, 0)

        # Calculate short-term pressure metrics
        short_buy_volume = buy_volume.rolling(window=self.short_window).sum()
        short_sell_volume = sell_volume.rolling(window=self.short_window).sum()
        short_total_volume = short_buy_volume + short_sell_volume
        short_pressure = (short_buy_volume - short_sell_volume) / short_total_volume

        # Calculate long-term pressure metrics
        long_buy_volume = buy_volume.rolling(window=self.long_window).sum()
        long_sell_volume = sell_volume.rolling(window=self.long_window).sum()
        long_total_volume = long_buy_volume + long_sell_volume
        long_pressure = (long_buy_volume - long_sell_volume) / long_total_volume

        # Calculate pressure momentum (change in pressure)
        pressure_momentum = short_pressure - long_pressure

        # Calculate price impact of pressure
        price_returns = market_data[self.price_column].pct_change()
        pressure_impact = price_returns.rolling(window=self.short_window).corr(short_pressure)

        # Calculate aggressive trade metrics if bid/ask columns are available
        if self.bid_column in market_data.columns and self.ask_column in market_data.columns:
            # Aggressive buy: buy trade at or above ask
            # Aggressive sell: sell trade at or below bid
            is_aggressive_buy = is_buy & (market_data[self.price_column] >= market_data[self.ask_column])
            is_aggressive_sell = (~is_buy) & (market_data[self.price_column] <= market_data[self.bid_column])

            # Calculate aggressive volumes
            aggressive_buy_volume = market_data[self.volume_column].where(is_aggressive_buy, 0)
            aggressive_sell_volume = market_data[self.volume_column].where(is_aggressive_sell, 0)

            # Calculate short-term aggressive pressure
            short_aggressive_buy = aggressive_buy_volume.rolling(window=self.short_window).sum()
            short_aggressive_sell = aggressive_sell_volume.rolling(window=self.short_window).sum()
            short_aggressive_total = short_aggressive_buy + short_aggressive_sell
            short_aggressive_pressure = (short_aggressive_buy - short_aggressive_sell) / short_aggressive_total

            # Calculate long-term aggressive pressure
            long_aggressive_buy = aggressive_buy_volume.rolling(window=self.long_window).sum()
            long_aggressive_sell = aggressive_sell_volume.rolling(window=self.long_window).sum()
            long_aggressive_total = long_aggressive_buy + long_aggressive_sell
            long_aggressive_pressure = (long_aggressive_buy - long_aggressive_sell) / long_aggressive_total

            # Calculate aggressive pressure momentum
            aggressive_pressure_momentum = short_aggressive_pressure - long_aggressive_pressure

            # Calculate aggression ratio (aggressive trades / all trades)
            buy_aggression_ratio = short_aggressive_buy / short_buy_volume
            sell_aggression_ratio = short_aggressive_sell / short_sell_volume

            # Store aggressive results
            result['bsp_short_aggressive_pressure'] = short_aggressive_pressure
            result['bsp_long_aggressive_pressure'] = long_aggressive_pressure
            result['bsp_aggressive_momentum'] = aggressive_pressure_momentum
            result['bsp_buy_aggression_ratio'] = buy_aggression_ratio
            result['bsp_sell_aggression_ratio'] = sell_aggression_ratio

        # Store results
        result['bsp_short_pressure'] = short_pressure
        result['bsp_long_pressure'] = long_pressure
        result['bsp_pressure_momentum'] = pressure_momentum
        result['bsp_pressure_impact'] = pressure_impact

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        feature_names = [
            'bsp_short_pressure',
            'bsp_long_pressure',
            'bsp_pressure_momentum',
            'bsp_pressure_impact'
        ]

        # Add aggressive feature names if bid/ask columns are available
        if self.bid_column and self.ask_column:
            feature_names.extend([
                'bsp_short_aggressive_pressure',
                'bsp_long_aggressive_pressure',
                'bsp_aggressive_momentum',
                'bsp_buy_aggression_ratio',
                'bsp_sell_aggression_ratio'
            ])

        return feature_names


class LiquidityClassifierExtractor(BaseFeatureExtractor):
    """
    Liquidity Provision/Consumption Classifier feature extractor.

    Extracts features that help classify trades as liquidity providing or consuming,
    which can provide insights into market dynamics and potential price movements.
    """

    def __init__(self, name: str = "liquidity_classifier", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Liquidity Classifier extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating liquidity metrics (default: 100)
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
                - bid_column: Column name for best bid price (default: 'bid_1')
                - ask_column: Column name for best ask price (default: 'ask_1')
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")
        self.bid_column = self.config.get("bid_column", "bid_1")
        self.ask_column = self.config.get("ask_column", "ask_1")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract liquidity classification features from market data.

        Args:
            market_data: A pandas DataFrame containing trade and order book data

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [
            self.side_column, self.volume_column, self.price_column,
            self.bid_column, self.ask_column
        ]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Classify trades as aggressive (liquidity taking) or passive (liquidity providing)
        # Aggressive buy: price >= ask
        # Aggressive sell: price <= bid
        is_aggressive_buy = is_buy & (market_data[self.price_column] >= market_data[self.ask_column])
        is_aggressive_sell = (~is_buy) & (market_data[self.price_column] <= market_data[self.bid_column])
        is_aggressive = is_aggressive_buy | is_aggressive_sell

        # Calculate liquidity metrics
        aggressive_volume = market_data[self.volume_column].where(is_aggressive, 0)
        passive_volume = market_data[self.volume_column].where(~is_aggressive, 0)

        # Calculate volume ratios over window
        aggressive_volume_sum = aggressive_volume.rolling(window=self.window).sum()
        passive_volume_sum = passive_volume.rolling(window=self.window).sum()
        total_volume_sum = aggressive_volume_sum + passive_volume_sum

        # Liquidity consumption ratio
        liquidity_consumption_ratio = aggressive_volume_sum / total_volume_sum

        # Calculate trade count ratios
        aggressive_count = is_aggressive.rolling(window=self.window).sum()
        passive_count = (~is_aggressive).rolling(window=self.window).sum()
        total_count = aggressive_count + passive_count

        # Aggressive trade ratio
        aggressive_trade_ratio = aggressive_count / total_count

        # Calculate average trade sizes
        avg_aggressive_size = aggressive_volume_sum / aggressive_count
        avg_passive_size = passive_volume_sum / passive_count
        size_ratio = avg_aggressive_size / avg_passive_size

        # Calculate buy-side aggression
        aggressive_buy_volume = market_data[self.volume_column].where(is_aggressive_buy, 0)
        aggressive_sell_volume = market_data[self.volume_column].where(is_aggressive_sell, 0)

        aggressive_buy_sum = aggressive_buy_volume.rolling(window=self.window).sum()
        aggressive_sell_sum = aggressive_sell_volume.rolling(window=self.window).sum()

        buy_aggression_ratio = aggressive_buy_sum / (aggressive_buy_sum + aggressive_sell_sum)

        # Store results
        result['lc_consumption_ratio'] = liquidity_consumption_ratio
        result['lc_aggressive_trade_ratio'] = aggressive_trade_ratio
        result['lc_size_ratio'] = size_ratio
        result['lc_buy_aggression_ratio'] = buy_aggression_ratio

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'lc_consumption_ratio', 
            'lc_aggressive_trade_ratio', 
            'lc_size_ratio',
            'lc_buy_aggression_ratio'
        ]


class EffectiveSpreadExtractor(BaseFeatureExtractor):
    """
    Effective Spread feature extractor.

    Extracts features related to the effective spread, which measures the actual transaction
    cost incurred by market participants and provides insights into market liquidity.
    """

    def __init__(self, name: str = "effective_spread", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Effective Spread extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating spread metrics (default: 100)
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
                - bid_column: Column name for best bid price (default: 'bid_1')
                - ask_column: Column name for best ask price (default: 'ask_1')
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")
        self.bid_column = self.config.get("bid_column", "bid_1")
        self.ask_column = self.config.get("ask_column", "ask_1")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract effective spread features from market data.

        Args:
            market_data: A pandas DataFrame containing trade and order book data

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [
            self.side_column, self.volume_column, self.price_column,
            self.bid_column, self.ask_column
        ]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Calculate mid price
        mid_price = (market_data[self.bid_column] + market_data[self.ask_column]) / 2

        # Calculate quoted spread
        quoted_spread = market_data[self.ask_column] - market_data[self.bid_column]
        relative_quoted_spread = quoted_spread / mid_price

        # Calculate effective spread
        # For buys: 2 * (price - mid) / mid
        # For sells: 2 * (mid - price) / mid
        buy_effective_spread = 2 * (market_data[self.price_column] - mid_price) / mid_price
        sell_effective_spread = 2 * (mid_price - market_data[self.price_column]) / mid_price

        effective_spread = buy_effective_spread.where(is_buy, sell_effective_spread)

        # Calculate absolute effective spread
        absolute_effective_spread = effective_spread * mid_price

        # Calculate volume-weighted effective spread
        volume_weighted_effective_spread = (effective_spread * market_data[self.volume_column]).rolling(window=self.window).sum() / market_data[self.volume_column].rolling(window=self.window).sum()

        # Calculate realized spread (assuming price impact is half of effective spread for simplicity)
        # In a real implementation, you would need to track future price movements
        realized_spread = effective_spread / 2

        # Calculate price impact (assuming price impact is half of effective spread for simplicity)
        # In a real implementation, you would need to track future price movements
        price_impact = effective_spread / 2

        # Calculate spread statistics
        mean_effective_spread = effective_spread.rolling(window=self.window).mean()
        std_effective_spread = effective_spread.rolling(window=self.window).std()
        min_effective_spread = effective_spread.rolling(window=self.window).min()
        max_effective_spread = effective_spread.rolling(window=self.window).max()

        # Calculate spread efficiency (realized spread / effective spread)
        spread_efficiency = realized_spread / effective_spread

        # Calculate spread ratio (effective spread / quoted spread)
        spread_ratio = effective_spread / relative_quoted_spread

        # Store results
        result['es_quoted_spread'] = quoted_spread
        result['es_relative_quoted_spread'] = relative_quoted_spread
        result['es_effective_spread'] = effective_spread
        result['es_absolute_effective_spread'] = absolute_effective_spread
        result['es_volume_weighted_spread'] = volume_weighted_effective_spread
        result['es_realized_spread'] = realized_spread
        result['es_price_impact'] = price_impact
        result['es_mean_spread'] = mean_effective_spread
        result['es_std_spread'] = std_effective_spread
        result['es_min_spread'] = min_effective_spread
        result['es_max_spread'] = max_effective_spread
        result['es_spread_efficiency'] = spread_efficiency
        result['es_spread_ratio'] = spread_ratio

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'es_quoted_spread',
            'es_relative_quoted_spread',
            'es_effective_spread',
            'es_absolute_effective_spread',
            'es_volume_weighted_spread',
            'es_realized_spread',
            'es_price_impact',
            'es_mean_spread',
            'es_std_spread',
            'es_min_spread',
            'es_max_spread',
            'es_spread_efficiency',
            'es_spread_ratio'
        ]


class MarketImpactCostExtractor(BaseFeatureExtractor):
    """
    Market Impact Cost feature extractor.

    Extracts features related to the market impact cost, which measures the price movement
    caused by a trade and provides insights into market liquidity and depth.
    """

    def __init__(self, name: str = "market_impact_cost", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Market Impact Cost extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating impact metrics (default: 100)
                - impact_window: Window size for measuring price impact (default: 5)
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
                - bid_column: Column name for best bid price (default: 'bid_1')
                - ask_column: Column name for best ask price (default: 'ask_1')
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.impact_window = self.config.get("impact_window", 5)
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")
        self.bid_column = self.config.get("bid_column", "bid_1")
        self.ask_column = self.config.get("ask_column", "ask_1")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract market impact cost features from market data.

        Args:
            market_data: A pandas DataFrame containing trade and order book data

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [
            self.side_column, self.volume_column, self.price_column,
            self.bid_column, self.ask_column
        ]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Calculate mid price
        mid_price = (market_data[self.bid_column] + market_data[self.ask_column]) / 2

        # Calculate temporary price impact
        # For buys: (price - mid) / mid
        # For sells: (mid - price) / mid
        buy_temp_impact = (market_data[self.price_column] - mid_price) / mid_price
        sell_temp_impact = (mid_price - market_data[self.price_column]) / mid_price

        temp_impact = buy_temp_impact.where(is_buy, sell_temp_impact)

        # Calculate future price changes for permanent impact
        future_mid_price = mid_price.shift(-self.impact_window)
        future_price_change = (future_mid_price - mid_price) / mid_price

        # Calculate permanent price impact
        # For buys: future price change
        # For sells: -future price change
        buy_perm_impact = future_price_change
        sell_perm_impact = -future_price_change

        perm_impact = buy_perm_impact.where(is_buy, sell_perm_impact)

        # Calculate impact ratio (permanent / temporary)
        impact_ratio = perm_impact / temp_impact.replace(0, np.nan)

        # Calculate volume-normalized impact
        normalized_temp_impact = temp_impact / market_data[self.volume_column]
        normalized_perm_impact = perm_impact / market_data[self.volume_column]

        # Calculate average impacts
        avg_temp_impact = temp_impact.rolling(window=self.window).mean()
        avg_perm_impact = perm_impact.rolling(window=self.window).mean()
        avg_impact_ratio = impact_ratio.rolling(window=self.window).mean()

        # Calculate impact volatility
        temp_impact_vol = temp_impact.rolling(window=self.window).std()
        perm_impact_vol = perm_impact.rolling(window=self.window).std()

        # Calculate market impact cost (MIC)
        # MIC = temporary impact + permanent impact
        market_impact_cost = temp_impact + perm_impact

        # Calculate volume-weighted average impact
        vw_temp_impact = (temp_impact * market_data[self.volume_column]).rolling(window=self.window).sum() / market_data[self.volume_column].rolling(window=self.window).sum()
        vw_perm_impact = (perm_impact * market_data[self.volume_column]).rolling(window=self.window).sum() / market_data[self.volume_column].rolling(window=self.window).sum()
        vw_market_impact_cost = vw_temp_impact + vw_perm_impact

        # Store results
        result['mic_temporary_impact'] = temp_impact
        result['mic_permanent_impact'] = perm_impact
        result['mic_impact_ratio'] = impact_ratio
        result['mic_normalized_temp_impact'] = normalized_temp_impact
        result['mic_normalized_perm_impact'] = normalized_perm_impact
        result['mic_avg_temp_impact'] = avg_temp_impact
        result['mic_avg_perm_impact'] = avg_perm_impact
        result['mic_avg_impact_ratio'] = avg_impact_ratio
        result['mic_temp_impact_vol'] = temp_impact_vol
        result['mic_perm_impact_vol'] = perm_impact_vol
        result['mic_market_impact_cost'] = market_impact_cost
        result['mic_vw_temp_impact'] = vw_temp_impact
        result['mic_vw_perm_impact'] = vw_perm_impact
        result['mic_vw_market_impact_cost'] = vw_market_impact_cost

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        return [
            'mic_temporary_impact',
            'mic_permanent_impact',
            'mic_impact_ratio',
            'mic_normalized_temp_impact',
            'mic_normalized_perm_impact',
            'mic_avg_temp_impact',
            'mic_avg_perm_impact',
            'mic_avg_impact_ratio',
            'mic_temp_impact_vol',
            'mic_perm_impact_vol',
            'mic_market_impact_cost',
            'mic_vw_temp_impact',
            'mic_vw_perm_impact',
            'mic_vw_market_impact_cost'
        ]


class OrderBookResilienceExtractor(BaseFeatureExtractor):
    """
    Order Book Resilience feature extractor.

    Extracts features related to the resilience of the order book, which measures how quickly
    the order book recovers after a large trade and provides insights into market liquidity.
    """

    def __init__(self, name: str = "order_book_resilience", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Order Book Resilience extractor.

        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - window: Window size for calculating resilience metrics (default: 100)
                - recovery_windows: List of windows to measure recovery (default: [1, 5, 10])
                - bid_column_prefix: Prefix for bid columns (default: 'bid_')
                - ask_column_prefix: Prefix for ask columns (default: 'ask_')
                - volume_suffix: Suffix for volume columns (default: '_volume')
                - side_column: Column name for trade side (default: 'side')
                - volume_column: Column name for trade volume (default: 'volume')
                - price_column: Column name for trade price (default: 'price')
                - buy_value: Value in side_column that indicates a buy trade (default: 'buy')
        """
        super().__init__(name, config)
        self.window = self.config.get("window", 100)
        self.recovery_windows = self.config.get("recovery_windows", [1, 5, 10])
        self.bid_prefix = self.config.get("bid_column_prefix", "bid_")
        self.ask_prefix = self.config.get("ask_column_prefix", "ask_")
        self.volume_suffix = self.config.get("volume_suffix", "_volume")
        self.side_column = self.config.get("side_column", "side")
        self.volume_column = self.config.get("volume_column", "volume")
        self.price_column = self.config.get("price_column", "price")
        self.buy_value = self.config.get("buy_value", "buy")

    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract order book resilience features from market data.

        Args:
            market_data: A pandas DataFrame containing order book and trade data

        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [
            self.side_column, self.volume_column, self.price_column,
            f"{self.bid_prefix}1", f"{self.ask_prefix}1",
            f"{self.bid_prefix}1{self.volume_suffix}", f"{self.ask_prefix}1{self.volume_suffix}"
        ]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")

        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)

        # Identify buy and sell trades
        is_buy = market_data[self.side_column].str.lower() == self.buy_value.lower()

        # Calculate spread
        spread = market_data[f"{self.ask_prefix}1"] - market_data[f"{self.bid_prefix}1"]

        # Calculate top of book volume
        bid_volume = market_data[f"{self.bid_prefix}1{self.volume_suffix}"]
        ask_volume = market_data[f"{self.ask_prefix}1{self.volume_suffix}"]

        # Calculate volume imbalance
        volume_imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)

        # Calculate future spread and volume changes for each recovery window
        for window in self.recovery_windows:
            # Future spread
            future_spread = spread.shift(-window)
            spread_change = (future_spread - spread) / spread

            # Future volume
            future_bid_volume = bid_volume.shift(-window)
            future_ask_volume = ask_volume.shift(-window)

            bid_volume_change = (future_bid_volume - bid_volume) / bid_volume
            ask_volume_change = (future_ask_volume - ask_volume) / ask_volume

            # Future volume imbalance
            future_volume_imbalance = (future_bid_volume - future_ask_volume) / (future_bid_volume + future_ask_volume)
            imbalance_change = future_volume_imbalance - volume_imbalance

            # Calculate resilience metrics

            # Spread resilience: how quickly spread returns to normal
            # Positive values indicate spread is narrowing (good resilience)
            # Negative values indicate spread is widening (poor resilience)
            spread_resilience = -spread_change

            # Volume resilience: how quickly volume returns after a trade
            # For buy trades, we care about ask volume recovery
            # For sell trades, we care about bid volume recovery
            buy_volume_resilience = ask_volume_change
            sell_volume_resilience = bid_volume_change

            volume_resilience = buy_volume_resilience.where(is_buy, sell_volume_resilience)

            # Imbalance resilience: how quickly imbalance returns to previous state
            # We use absolute change as we care about magnitude, not direction
            imbalance_resilience = -abs(imbalance_change)

            # Calculate average resilience metrics
            avg_spread_resilience = spread_resilience.rolling(window=self.window).mean()
            avg_volume_resilience = volume_resilience.rolling(window=self.window).mean()
            avg_imbalance_resilience = imbalance_resilience.rolling(window=self.window).mean()

            # Calculate composite resilience score
            # Higher values indicate better resilience
            composite_resilience = (
                spread_resilience + 
                volume_resilience + 
                imbalance_resilience
            ) / 3

            avg_composite_resilience = composite_resilience.rolling(window=self.window).mean()

            # Store results
            result[f'obr_spread_resilience_{window}'] = spread_resilience
            result[f'obr_volume_resilience_{window}'] = volume_resilience
            result[f'obr_imbalance_resilience_{window}'] = imbalance_resilience
            result[f'obr_avg_spread_resilience_{window}'] = avg_spread_resilience
            result[f'obr_avg_volume_resilience_{window}'] = avg_volume_resilience
            result[f'obr_avg_imbalance_resilience_{window}'] = avg_imbalance_resilience
            result[f'obr_composite_resilience_{window}'] = composite_resilience
            result[f'obr_avg_composite_resilience_{window}'] = avg_composite_resilience

        # Calculate overall resilience metrics (average across all windows)
        resilience_columns = [col for col in result.columns if col.startswith('obr_composite_resilience_')]
        if resilience_columns:
            result['obr_overall_resilience'] = result[resilience_columns].mean(axis=1)

        return result

    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.

        Returns:
            A list of feature names
        """
        feature_names = []

        for window in self.recovery_windows:
            feature_names.extend([
                f'obr_spread_resilience_{window}',
                f'obr_volume_resilience_{window}',
                f'obr_imbalance_resilience_{window}',
                f'obr_avg_spread_resilience_{window}',
                f'obr_avg_volume_resilience_{window}',
                f'obr_avg_imbalance_resilience_{window}',
                f'obr_composite_resilience_{window}',
                f'obr_avg_composite_resilience_{window}'
            ])

        feature_names.append('obr_overall_resilience')

        return feature_names
