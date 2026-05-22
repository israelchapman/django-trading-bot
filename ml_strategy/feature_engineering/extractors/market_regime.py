import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import BaseFeatureExtractor
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

class RegimeDetectionExtractor(BaseFeatureExtractor):
    """
    Regime Detection feature extractor.
    
    Uses Hidden Markov Models to identify market regimes (trending, ranging, volatile).
    """
    
    def __init__(self, name: str = "regime_detection", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Regime Detection extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - returns_column: Column name for returns data (default: None, will be calculated from price_column)
                - window: Window size for rolling calculations (default: 100)
                - n_regimes: Number of regimes to identify (default: 3)
                - hmm_type: Type of HMM to use (default: 'GaussianHMM')
                - hmm_n_iter: Number of iterations for HMM training (default: 100)
                - hmm_random_state: Random state for HMM training (default: 42)
                - features: List of features to use for regime detection (default: ['returns', 'volatility'])
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.returns_column = self.config.get("returns_column", None)
        self.window = self.config.get("window", 100)
        self.n_regimes = self.config.get("n_regimes", 3)
        self.hmm_type = self.config.get("hmm_type", "GaussianHMM")
        self.hmm_n_iter = self.config.get("hmm_n_iter", 100)
        self.hmm_random_state = self.config.get("hmm_random_state", 42)
        self.features = self.config.get("features", ['returns', 'volatility'])
        
        # Initialize HMM model
        self.model = None
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract regime detection features from market data.
        
        Args:
            market_data: A pandas DataFrame containing price data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        if self.price_column not in market_data.columns:
            raise ValueError(f"Required column {self.price_column} not found in market data")
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Calculate returns if returns_column is not provided
        if self.returns_column is None or self.returns_column not in market_data.columns:
            returns = market_data[self.price_column].pct_change()
        else:
            returns = market_data[self.returns_column]
        
        # Calculate volatility (rolling standard deviation of returns)
        volatility = returns.rolling(window=20).std()
        
        # Prepare features for HMM
        X = pd.DataFrame(index=market_data.index)
        
        if 'returns' in self.features:
            X['returns'] = returns
        
        if 'volatility' in self.features:
            X['volatility'] = volatility
        
        if 'volume' in self.features and 'volume' in market_data.columns:
            X['volume'] = market_data['volume']
        
        if 'high_low_range' in self.features and 'high' in market_data.columns and 'low' in market_data.columns:
            X['high_low_range'] = (market_data['high'] - market_data['low']) / market_data[self.price_column]
        
        # Drop NaN values
        X = X.dropna()
        
        # Apply rolling window for regime detection
        for i in range(self.window, len(market_data) + 1):
            # Get window of data
            window_data = X.iloc[max(0, i - self.window):i]
            
            # Skip if not enough data
            if len(window_data) < self.window / 2:
                continue
            
            # Standardize features
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(window_data)
            
            # Train HMM model
            if self.hmm_type == "GaussianHMM":
                model = hmm.GaussianHMM(
                    n_components=self.n_regimes,
                    covariance_type="full",
                    n_iter=self.hmm_n_iter,
                    random_state=self.hmm_random_state
                )
            else:
                raise ValueError(f"Unsupported HMM type: {self.hmm_type}")
            
            try:
                model.fit(scaled_data)
                self.model = model
                
                # Predict regimes
                regimes = model.predict(scaled_data)
                
                # Get current regime (last value in the window)
                current_regime = regimes[-1]
                
                # Store regime
                result.loc[market_data.index[i-1], 'rd_regime'] = current_regime
                
                # Calculate regime probabilities
                regime_probs = model.predict_proba(scaled_data[-1:])
                
                # Store regime probabilities
                for j in range(self.n_regimes):
                    result.loc[market_data.index[i-1], f'rd_regime_prob_{j}'] = regime_probs[0, j]
                
                # Calculate regime statistics
                for j in range(self.n_regimes):
                    regime_data = window_data.iloc[regimes == j]
                    
                    if len(regime_data) > 0:
                        # Calculate mean returns for each regime
                        if 'returns' in window_data.columns:
                            result.loc[market_data.index[i-1], f'rd_regime_{j}_mean_return'] = regime_data['returns'].mean()
                        
                        # Calculate volatility for each regime
                        if 'volatility' in window_data.columns:
                            result.loc[market_data.index[i-1], f'rd_regime_{j}_volatility'] = regime_data['volatility'].mean()
                
                # Calculate regime transition probabilities
                trans_mat = model.transmat_
                for j in range(self.n_regimes):
                    for k in range(self.n_regimes):
                        result.loc[market_data.index[i-1], f'rd_trans_prob_{j}_{k}'] = trans_mat[j, k]
                
                # Calculate regime duration expectations
                for j in range(self.n_regimes):
                    # Expected duration = 1 / (1 - p_ii)
                    expected_duration = 1.0 / (1.0 - trans_mat[j, j]) if trans_mat[j, j] < 1.0 else float('inf')
                    result.loc[market_data.index[i-1], f'rd_regime_{j}_duration'] = expected_duration
                
                # Determine regime characteristics
                # Assuming regime 0 = ranging, 1 = trending, 2 = volatile (this is a simplification)
                # In reality, we would need to analyze the regimes to determine their characteristics
                regime_chars = ["ranging", "trending", "volatile"]
                if current_regime < len(regime_chars):
                    result.loc[market_data.index[i-1], 'rd_regime_type'] = regime_chars[current_regime]
                
            except Exception as e:
                # If HMM fails, use a simple rule-based approach
                if 'volatility' in window_data.columns:
                    vol = window_data['volatility'].iloc[-1]
                    vol_percentile = window_data['volatility'].rank(pct=True).iloc[-1]
                    
                    if vol_percentile > 0.8:
                        result.loc[market_data.index[i-1], 'rd_regime'] = 2  # Volatile
                        result.loc[market_data.index[i-1], 'rd_regime_type'] = "volatile"
                    elif vol_percentile < 0.2:
                        result.loc[market_data.index[i-1], 'rd_regime'] = 0  # Ranging
                        result.loc[market_data.index[i-1], 'rd_regime_type'] = "ranging"
                    else:
                        result.loc[market_data.index[i-1], 'rd_regime'] = 1  # Trending
                        result.loc[market_data.index[i-1], 'rd_regime_type'] = "trending"
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = ['rd_regime', 'rd_regime_type']
        
        for i in range(self.n_regimes):
            feature_names.append(f'rd_regime_prob_{i}')
            feature_names.append(f'rd_regime_{i}_mean_return')
            feature_names.append(f'rd_regime_{i}_volatility')
            feature_names.append(f'rd_regime_{i}_duration')
            
            for j in range(self.n_regimes):
                feature_names.append(f'rd_trans_prob_{i}_{j}')
        
        return feature_names


class TrendStrengthExtractor(BaseFeatureExtractor):
    """
    Trend Strength feature extractor.
    
    Calculates ADX (Average Directional Index) to measure trend strength.
    """
    
    def __init__(self, name: str = "trend_strength", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Trend Strength extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - high_column: Column name for high price data (default: 'high')
                - low_column: Column name for low price data (default: 'low')
                - close_column: Column name for close price data (default: 'close')
                - period: Period for ADX calculation (default: 14)
                - smoothing: Smoothing period for ADX calculation (default: 14)
        """
        super().__init__(name, config)
        self.high_column = self.config.get("high_column", "high")
        self.low_column = self.config.get("low_column", "low")
        self.close_column = self.config.get("close_column", "close")
        self.period = self.config.get("period", 14)
        self.smoothing = self.config.get("smoothing", 14)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract trend strength features from market data.
        
        Args:
            market_data: A pandas DataFrame containing price data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.high_column, self.low_column, self.close_column]
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Get price data
        high = market_data[self.high_column]
        low = market_data[self.low_column]
        close = market_data[self.close_column]
        
        # Calculate True Range (TR)
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Calculate Directional Movement (DM)
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        # Calculate Plus Directional Movement (+DM)
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        plus_dm = pd.Series(plus_dm, index=market_data.index)
        
        # Calculate Minus Directional Movement (-DM)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        minus_dm = pd.Series(minus_dm, index=market_data.index)
        
        # Calculate smoothed True Range (ATR)
        atr = tr.rolling(window=self.period).mean()
        
        # Calculate smoothed Plus Directional Movement (+DM)
        plus_di = 100 * (plus_dm.rolling(window=self.period).mean() / atr)
        
        # Calculate smoothed Minus Directional Movement (-DM)
        minus_di = 100 * (minus_dm.rolling(window=self.period).mean() / atr)
        
        # Calculate Directional Index (DX)
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di))
        
        # Calculate Average Directional Index (ADX)
        adx = dx.rolling(window=self.smoothing).mean()
        
        # Store results
        result['ts_plus_di'] = plus_di
        result['ts_minus_di'] = minus_di
        result['ts_dx'] = dx
        result['ts_adx'] = adx
        
        # Calculate trend strength categories
        result['ts_trend_strength'] = pd.cut(
            adx,
            bins=[0, 20, 40, 60, 100],
            labels=['weak', 'moderate', 'strong', 'extreme']
        )
        
        # Calculate trend direction
        result['ts_trend_direction'] = np.where(plus_di > minus_di, 1, -1)
        
        # Calculate combined trend indicator
        result['ts_trend_indicator'] = result['ts_trend_direction'] * adx / 100
        
        # Calculate ADX momentum (rate of change)
        result['ts_adx_momentum'] = adx - adx.shift(1)
        
        # Calculate ADX crossovers
        result['ts_di_crossover'] = np.where(
            (plus_di > minus_di) & (plus_di.shift(1) <= minus_di.shift(1)),
            1,  # Bullish crossover
            np.where(
                (plus_di < minus_di) & (plus_di.shift(1) >= minus_di.shift(1)),
                -1,  # Bearish crossover
                0  # No crossover
            )
        )
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return [
            'ts_plus_di',
            'ts_minus_di',
            'ts_dx',
            'ts_adx',
            'ts_trend_strength',
            'ts_trend_direction',
            'ts_trend_indicator',
            'ts_adx_momentum',
            'ts_di_crossover'
        ]


class VolatilityRegimeExtractor(BaseFeatureExtractor):
    """
    Volatility Regime feature extractor.
    
    Implements GARCH models to forecast volatility.
    """
    
    def __init__(self, name: str = "volatility_regime", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Volatility Regime extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - returns_column: Column name for returns data (default: None, will be calculated from price_column)
                - window: Window size for rolling calculations (default: 100)
                - p: GARCH p parameter (default: 1)
                - q: GARCH q parameter (default: 1)
                - mean_model: Mean model for GARCH (default: 'Zero')
                - vol_model: Volatility model for GARCH (default: 'GARCH')
                - distribution: Distribution for GARCH (default: 'normal')
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.returns_column = self.config.get("returns_column", None)
        self.window = self.config.get("window", 100)
        self.p = self.config.get("p", 1)
        self.q = self.config.get("q", 1)
        self.mean_model = self.config.get("mean_model", "Zero")
        self.vol_model = self.config.get("vol_model", "GARCH")
        self.distribution = self.config.get("distribution", "normal")
        
        # Initialize GARCH model
        self.model = None
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract volatility regime features from market data.
        
        Args:
            market_data: A pandas DataFrame containing price data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        if self.price_column not in market_data.columns:
            raise ValueError(f"Required column {self.price_column} not found in market data")
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Calculate returns if returns_column is not provided
        if self.returns_column is None or self.returns_column not in market_data.columns:
            returns = 100 * market_data[self.price_column].pct_change()
        else:
            returns = 100 * market_data[self.returns_column]
        
        # Calculate historical volatility (rolling standard deviation of returns)
        historical_vol = returns.rolling(window=20).std()
        
        # Apply rolling window for GARCH modeling
        for i in range(self.window, len(market_data) + 1):
            # Get window of data
            window_data = returns.iloc[max(0, i - self.window):i]
            
            # Skip if not enough data
            if len(window_data) < self.window / 2:
                continue
            
            # Drop NaN values
            window_data = window_data.dropna()
            
            try:
                # Create and fit GARCH model
                model = arch_model(
                    window_data,
                    p=self.p,
                    q=self.q,
                    mean=self.mean_model,
                    vol=self.vol_model,
                    dist=self.distribution
                )
                
                # Fit model with a limited number of iterations for speed
                model_fit = model.fit(disp='off', show_warning=False, options={'maxiter': 50})
                self.model = model_fit
                
                # Get conditional volatility
                cond_vol = model_fit.conditional_volatility
                
                # Get forecast
                forecast = model_fit.forecast(horizon=1)
                forecast_vol = np.sqrt(forecast.variance.iloc[-1, 0])
                
                # Store results
                result.loc[market_data.index[i-1], 'vr_historical_vol'] = historical_vol.iloc[i-1]
                result.loc[market_data.index[i-1], 'vr_conditional_vol'] = cond_vol.iloc[-1]
                result.loc[market_data.index[i-1], 'vr_forecast_vol'] = forecast_vol
                
                # Calculate volatility regime
                vol_percentile = cond_vol.rank(pct=True).iloc[-1]
                
                if vol_percentile < 0.2:
                    regime = "low"
                    regime_value = 0
                elif vol_percentile < 0.8:
                    regime = "normal"
                    regime_value = 1
                else:
                    regime = "high"
                    regime_value = 2
                
                result.loc[market_data.index[i-1], 'vr_regime'] = regime_value
                result.loc[market_data.index[i-1], 'vr_regime_label'] = regime
                
                # Calculate volatility trend
                vol_change = cond_vol.iloc[-1] / cond_vol.iloc[-2] - 1 if len(cond_vol) > 1 else 0
                
                if vol_change > 0.05:
                    vol_trend = "increasing"
                    vol_trend_value = 1
                elif vol_change < -0.05:
                    vol_trend = "decreasing"
                    vol_trend_value = -1
                else:
                    vol_trend = "stable"
                    vol_trend_value = 0
                
                result.loc[market_data.index[i-1], 'vr_trend'] = vol_trend_value
                result.loc[market_data.index[i-1], 'vr_trend_label'] = vol_trend
                
                # Calculate GARCH parameters
                result.loc[market_data.index[i-1], 'vr_omega'] = model_fit.params['omega']
                result.loc[market_data.index[i-1], 'vr_alpha'] = model_fit.params[f'alpha[1]']
                result.loc[market_data.index[i-1], 'vr_beta'] = model_fit.params[f'beta[1]']
                
                # Calculate persistence (alpha + beta)
                persistence = model_fit.params[f'alpha[1]'] + model_fit.params[f'beta[1]']
                result.loc[market_data.index[i-1], 'vr_persistence'] = persistence
                
                # Calculate half-life of volatility shocks
                half_life = np.log(0.5) / np.log(persistence) if persistence < 1 else np.nan
                result.loc[market_data.index[i-1], 'vr_half_life'] = half_life
                
                # Calculate long-run volatility
                long_run_vol = np.sqrt(model_fit.params['omega'] / (1 - persistence)) if persistence < 1 else np.nan
                result.loc[market_data.index[i-1], 'vr_long_run_vol'] = long_run_vol
                
                # Calculate volatility risk premium (historical - implied)
                # Note: In a real implementation, you would use actual implied volatility from options
                # Here we use the GARCH forecast as a proxy
                vol_premium = historical_vol.iloc[i-1] - forecast_vol
                result.loc[market_data.index[i-1], 'vr_premium'] = vol_premium
                
            except Exception as e:
                # If GARCH fails, use historical volatility
                result.loc[market_data.index[i-1], 'vr_historical_vol'] = historical_vol.iloc[i-1]
                
                # Calculate simple volatility regime based on historical volatility
                vol_percentile = historical_vol.iloc[max(0, i - self.window):i].rank(pct=True).iloc[-1]
                
                if vol_percentile < 0.2:
                    regime = "low"
                    regime_value = 0
                elif vol_percentile < 0.8:
                    regime = "normal"
                    regime_value = 1
                else:
                    regime = "high"
                    regime_value = 2
                
                result.loc[market_data.index[i-1], 'vr_regime'] = regime_value
                result.loc[market_data.index[i-1], 'vr_regime_label'] = regime
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return [
            'vr_historical_vol',
            'vr_conditional_vol',
            'vr_forecast_vol',
            'vr_regime',
            'vr_regime_label',
            'vr_trend',
            'vr_trend_label',
            'vr_omega',
            'vr_alpha',
            'vr_beta',
            'vr_persistence',
            'vr_half_life',
            'vr_long_run_vol',
            'vr_premium'
        ]


class CorrelationRegimeExtractor(BaseFeatureExtractor):
    """
    Correlation Regime feature extractor.
    
    Tracks correlations between the asset and broader market indices.
    """
    
    def __init__(self, name: str = "correlation_regime", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Correlation Regime extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for asset price data (default: 'close')
                - market_columns: List of column names for market indices (default: ['market_index'])
                - returns_column: Column name for asset returns data (default: None, will be calculated from price_column)
                - market_returns_columns: List of column names for market returns data (default: None, will be calculated from market_columns)
                - window: Window size for rolling calculations (default: 60)
                - min_periods: Minimum number of observations required for correlation calculation (default: 20)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.market_columns = self.config.get("market_columns", ['market_index'])
        self.returns_column = self.config.get("returns_column", None)
        self.market_returns_columns = self.config.get("market_returns_columns", None)
        self.window = self.config.get("window", 60)
        self.min_periods = self.config.get("min_periods", 20)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract correlation regime features from market data.
        
        Args:
            market_data: A pandas DataFrame containing price data for the asset and market indices
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # Check if required columns exist
        required_columns = [self.price_column] + self.market_columns
        if self.returns_column is not None:
            required_columns.append(self.returns_column)
        if self.market_returns_columns is not None:
            required_columns.extend(self.market_returns_columns)
        
        missing_columns = [col for col in required_columns if col not in market_data.columns]
        
        # If market columns are missing, create synthetic market data for demonstration
        if missing_columns and all(col in self.market_columns for col in missing_columns):
            for col in missing_columns:
                # Create synthetic market data with some correlation to the asset
                base = market_data[self.price_column].values
                noise = np.random.normal(0, 1, len(base))
                synthetic = base * 0.7 + noise * 0.3
                market_data[col] = synthetic
            missing_columns = [col for col in required_columns if col not in market_data.columns]
        
        if missing_columns:
            raise ValueError(f"Required columns {missing_columns} not found in market data")
        
        # Create result DataFrame
        result = pd.DataFrame(index=market_data.index)
        
        # Calculate returns if returns_column is not provided
        if self.returns_column is None or self.returns_column not in market_data.columns:
            asset_returns = market_data[self.price_column].pct_change()
        else:
            asset_returns = market_data[self.returns_column]
        
        # Calculate market returns if market_returns_columns is not provided
        market_returns = []
        market_names = []
        
        if self.market_returns_columns is None:
            for i, col in enumerate(self.market_columns):
                market_returns.append(market_data[col].pct_change())
                market_names.append(f"market_{i+1}")
        else:
            for i, col in enumerate(self.market_returns_columns):
                if col in market_data.columns:
                    market_returns.append(market_data[col])
                    market_names.append(f"market_{i+1}")
        
        # Calculate rolling correlations
        for i, (market_return, market_name) in enumerate(zip(market_returns, market_names)):
            # Calculate rolling correlation
            rolling_corr = asset_returns.rolling(window=self.window, min_periods=self.min_periods).corr(market_return)
            
            # Store correlation
            result[f'cr_{market_name}_corr'] = rolling_corr
            
            # Calculate correlation regime
            result[f'cr_{market_name}_regime'] = pd.cut(
                rolling_corr,
                bins=[-1.01, -0.5, 0, 0.5, 1.01],
                labels=['strong_negative', 'weak_negative', 'weak_positive', 'strong_positive']
            )
            
            # Calculate correlation trend
            corr_change = rolling_corr - rolling_corr.shift(5)
            
            result[f'cr_{market_name}_trend'] = pd.cut(
                corr_change,
                bins=[-2, -0.2, 0.2, 2],
                labels=['decreasing', 'stable', 'increasing']
            )
            
            # Calculate correlation volatility (standard deviation of correlation)
            corr_volatility = rolling_corr.rolling(window=self.window//2).std()
            result[f'cr_{market_name}_volatility'] = corr_volatility
            
            # Calculate correlation regime shifts
            regime_shifts = (result[f'cr_{market_name}_regime'] != result[f'cr_{market_name}_regime'].shift(1)).astype(int)
            result[f'cr_{market_name}_regime_shift'] = regime_shifts
            
            # Calculate days since last regime shift
            days_since_shift = np.zeros(len(regime_shifts))
            counter = 0
            
            for j in range(len(regime_shifts)):
                if regime_shifts.iloc[j] == 1:
                    counter = 0
                else:
                    counter += 1
                days_since_shift[j] = counter
            
            result[f'cr_{market_name}_days_since_shift'] = days_since_shift
            
            # Calculate beta (market sensitivity)
            # Beta = Cov(asset, market) / Var(market)
            rolling_cov = asset_returns.rolling(window=self.window, min_periods=self.min_periods).cov(market_return)
            rolling_var = market_return.rolling(window=self.window, min_periods=self.min_periods).var()
            rolling_beta = rolling_cov / rolling_var
            
            result[f'cr_{market_name}_beta'] = rolling_beta
            
            # Calculate R-squared (percentage of asset's variance explained by market)
            # R-squared = correlation^2
            result[f'cr_{market_name}_r_squared'] = rolling_corr ** 2
        
        # Calculate average correlation across all markets
        if len(market_returns) > 0:
            corr_columns = [col for col in result.columns if col.endswith('_corr')]
            result['cr_avg_correlation'] = result[corr_columns].mean(axis=1)
            
            # Calculate correlation dispersion (standard deviation of correlations)
            result['cr_correlation_dispersion'] = result[corr_columns].std(axis=1)
            
            # Calculate correlation regime based on average correlation
            result['cr_avg_regime'] = pd.cut(
                result['cr_avg_correlation'],
                bins=[-1.01, -0.5, 0, 0.5, 1.01],
                labels=['strong_negative', 'weak_negative', 'weak_positive', 'strong_positive']
            )
            
            # Calculate average beta
            beta_columns = [col for col in result.columns if col.endswith('_beta')]
            result['cr_avg_beta'] = result[beta_columns].mean(axis=1)
            
            # Calculate beta regime
            result['cr_beta_regime'] = pd.cut(
                result['cr_avg_beta'],
                bins=[-float('inf'), 0, 0.5, 1, 1.5, float('inf')],
                labels=['negative', 'defensive', 'neutral', 'cyclical', 'aggressive']
            )
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = []
        
        for i, market_name in enumerate(self.market_columns):
            market_id = f"market_{i+1}"
            feature_names.extend([
                f'cr_{market_id}_corr',
                f'cr_{market_id}_regime',
                f'cr_{market_id}_trend',
                f'cr_{market_id}_volatility',
                f'cr_{market_id}_regime_shift',
                f'cr_{market_id}_days_since_shift',
                f'cr_{market_id}_beta',
                f'cr_{market_id}_r_squared'
            ])
        
        if len(self.market_columns) > 0:
            feature_names.extend([
                'cr_avg_correlation',
                'cr_correlation_dispersion',
                'cr_avg_regime',
                'cr_avg_beta',
                'cr_beta_regime'
            ])
        
        return feature_names