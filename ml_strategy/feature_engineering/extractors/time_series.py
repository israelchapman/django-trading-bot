import pandas as pd
import numpy as np
import pywt
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.stats import linregress
from statsmodels.tsa.stattools import acf, pacf
from typing import Dict, Any, List, Optional, Union, Tuple
from .base import BaseFeatureExtractor


class WaveletTransformExtractor(BaseFeatureExtractor):
    """
    Wavelet Transform feature extractor.
    
    Decomposes price series into different frequency components to identify trends
    at multiple time scales.
    """
    
    def __init__(self, name: str = "wavelet_transform", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Wavelet Transform extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - wavelet: Wavelet to use (default: 'db8')
                - level: Decomposition level (default: 5)
                - mode: Signal extension mode (default: 'symmetric')
                - window: Window size for rolling calculations (default: 100)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.wavelet = self.config.get("wavelet", "db8")
        self.level = self.config.get("level", 5)
        self.mode = self.config.get("mode", "symmetric")
        self.window = self.config.get("window", 100)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract wavelet transform features from market data.
        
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
        
        # Get price data
        price = market_data[self.price_column].values
        
        # Apply wavelet transform
        # We need a sufficient number of data points for the wavelet transform
        if len(price) < 2**self.level:
            raise ValueError(f"Not enough data points for wavelet transform with level {self.level}")
        
        # Perform wavelet decomposition
        coeffs = pywt.wavedec(price, self.wavelet, mode=self.mode, level=self.level)
        
        # Extract approximation and detail coefficients
        cA = coeffs[0]  # Approximation coefficients
        cD = coeffs[1:]  # Detail coefficients
        
        # Reconstruct signals from coefficients
        reconstructed = []
        for i in range(self.level):
            # Create coefficient list with zeros except for the current level
            coeff_list = [None] * (self.level + 1)
            coeff_list[0] = None  # Set approximation coefficients to None
            for j in range(1, self.level + 1):
                if j == i + 1:
                    coeff_list[j] = coeffs[j]  # Keep only the current level
                else:
                    coeff_list[j] = np.zeros_like(coeffs[j])  # Zero out other levels
            
            # Reconstruct signal for the current level
            reconstructed.append(pywt.waverec(coeff_list, self.wavelet, mode=self.mode))
        
        # Ensure all reconstructed signals have the same length as the original price
        for i in range(len(reconstructed)):
            if len(reconstructed[i]) > len(price):
                reconstructed[i] = reconstructed[i][:len(price)]
            elif len(reconstructed[i]) < len(price):
                # Pad with zeros if necessary
                reconstructed[i] = np.pad(reconstructed[i], (0, len(price) - len(reconstructed[i])))
        
        # Calculate features from wavelet coefficients
        for i in range(self.level):
            # Store reconstructed signal
            result[f'wt_detail_{i+1}'] = reconstructed[i]
            
            # Calculate energy of detail coefficients
            energy = np.sum(coeffs[i+1]**2)
            result[f'wt_energy_{i+1}'] = energy
            
            # Calculate rolling statistics of detail coefficients
            detail_series = pd.Series(reconstructed[i])
            result[f'wt_mean_{i+1}'] = detail_series.rolling(window=self.window).mean().values
            result[f'wt_std_{i+1}'] = detail_series.rolling(window=self.window).std().values
            result[f'wt_max_{i+1}'] = detail_series.rolling(window=self.window).max().values
            result[f'wt_min_{i+1}'] = detail_series.rolling(window=self.window).min().values
        
        # Calculate trend strength (ratio of approximation energy to total energy)
        approx_energy = np.sum(cA**2)
        total_energy = approx_energy + sum(np.sum(d**2) for d in cD)
        result['wt_trend_strength'] = approx_energy / total_energy
        
        # Calculate multi-scale trend indicator
        # Positive values indicate uptrend, negative values indicate downtrend
        result['wt_trend_indicator'] = np.sign(reconstructed[0])
        
        # Calculate multi-scale volatility indicator
        # Higher values indicate higher volatility
        volatility = np.zeros_like(price)
        for i in range(self.level):
            volatility += np.abs(reconstructed[i])
        result['wt_volatility_indicator'] = volatility
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = ['wt_trend_strength', 'wt_trend_indicator', 'wt_volatility_indicator']
        
        for i in range(self.level):
            feature_names.extend([
                f'wt_detail_{i+1}',
                f'wt_energy_{i+1}',
                f'wt_mean_{i+1}',
                f'wt_std_{i+1}',
                f'wt_max_{i+1}',
                f'wt_min_{i+1}'
            ])
        
        return feature_names


class FourierTransformExtractor(BaseFeatureExtractor):
    """
    Fourier Transform feature extractor.
    
    Identifies cyclical patterns and seasonality in price movements.
    """
    
    def __init__(self, name: str = "fourier_transform", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Fourier Transform extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - window: Window size for rolling calculations (default: 252)
                - n_harmonics: Number of dominant harmonics to extract (default: 5)
                - detrend: Whether to detrend the data before FFT (default: True)
                - sampling_frequency: Sampling frequency in Hz (default: 1.0)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.window = self.config.get("window", 252)  # Default to 1 year of daily data
        self.n_harmonics = self.config.get("n_harmonics", 5)
        self.detrend = self.config.get("detrend", True)
        self.sampling_frequency = self.config.get("sampling_frequency", 1.0)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract Fourier transform features from market data.
        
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
        
        # Get price data
        price = market_data[self.price_column].values
        
        # Apply rolling FFT
        for i in range(self.window, len(price) + 1):
            # Get window of data
            window_data = price[i - self.window:i]
            
            # Detrend data if specified
            if self.detrend:
                window_data = signal.detrend(window_data)
            
            # Apply FFT
            fft_values = fft(window_data)
            fft_freq = fftfreq(len(window_data), 1.0 / self.sampling_frequency)
            
            # Get positive frequencies only
            positive_freq_idx = np.where(fft_freq > 0)[0]
            positive_fft_values = fft_values[positive_freq_idx]
            positive_fft_freq = fft_freq[positive_freq_idx]
            
            # Get magnitudes of FFT values
            magnitudes = np.abs(positive_fft_values)
            
            # Find dominant frequencies
            dominant_idx = np.argsort(magnitudes)[-self.n_harmonics:]
            dominant_freq = positive_fft_freq[dominant_idx]
            dominant_magnitudes = magnitudes[dominant_idx]
            dominant_phases = np.angle(positive_fft_values[dominant_idx])
            
            # Store dominant frequencies, magnitudes, and phases
            for j in range(min(self.n_harmonics, len(dominant_idx))):
                result.loc[market_data.index[i-1], f'ft_freq_{j+1}'] = dominant_freq[j]
                result.loc[market_data.index[i-1], f'ft_magnitude_{j+1}'] = dominant_magnitudes[j]
                result.loc[market_data.index[i-1], f'ft_phase_{j+1}'] = dominant_phases[j]
            
            # Calculate spectral entropy (measure of randomness)
            normalized_magnitudes = magnitudes / np.sum(magnitudes)
            spectral_entropy = -np.sum(normalized_magnitudes * np.log2(normalized_magnitudes + 1e-10))
            result.loc[market_data.index[i-1], 'ft_spectral_entropy'] = spectral_entropy
            
            # Calculate spectral centroid (weighted mean of frequencies)
            spectral_centroid = np.sum(positive_fft_freq * magnitudes) / np.sum(magnitudes)
            result.loc[market_data.index[i-1], 'ft_spectral_centroid'] = spectral_centroid
            
            # Calculate spectral spread (weighted standard deviation of frequencies)
            spectral_spread = np.sqrt(np.sum(((positive_fft_freq - spectral_centroid) ** 2) * magnitudes) / np.sum(magnitudes))
            result.loc[market_data.index[i-1], 'ft_spectral_spread'] = spectral_spread
            
            # Calculate spectral flatness (ratio of geometric mean to arithmetic mean)
            geometric_mean = np.exp(np.mean(np.log(magnitudes + 1e-10)))
            arithmetic_mean = np.mean(magnitudes)
            spectral_flatness = geometric_mean / arithmetic_mean
            result.loc[market_data.index[i-1], 'ft_spectral_flatness'] = spectral_flatness
            
            # Calculate spectral rolloff (frequency below which 85% of the magnitude distribution is concentrated)
            cumsum = np.cumsum(magnitudes)
            rolloff_idx = np.where(cumsum >= 0.85 * np.sum(magnitudes))[0][0]
            spectral_rolloff = positive_fft_freq[rolloff_idx]
            result.loc[market_data.index[i-1], 'ft_spectral_rolloff'] = spectral_rolloff
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'ft_spectral_entropy',
            'ft_spectral_centroid',
            'ft_spectral_spread',
            'ft_spectral_flatness',
            'ft_spectral_rolloff'
        ]
        
        for i in range(self.n_harmonics):
            feature_names.extend([
                f'ft_freq_{i+1}',
                f'ft_magnitude_{i+1}',
                f'ft_phase_{i+1}'
            ])
        
        return feature_names


class FractalDimensionExtractor(BaseFeatureExtractor):
    """
    Fractal Dimension feature extractor.
    
    Measures the complexity and self-similarity of price movements.
    """
    
    def __init__(self, name: str = "fractal_dimension", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Fractal Dimension extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - window: Window size for rolling calculations (default: 100)
                - min_box_size: Minimum box size for box counting (default: 2)
                - max_box_size: Maximum box size for box counting (default: 20)
                - step_size: Step size for box counting (default: 2)
                - higuchi_kmax: Maximum k value for Higuchi method (default: 10)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.window = self.config.get("window", 100)
        self.min_box_size = self.config.get("min_box_size", 2)
        self.max_box_size = self.config.get("max_box_size", 20)
        self.step_size = self.config.get("step_size", 2)
        self.higuchi_kmax = self.config.get("higuchi_kmax", 10)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract fractal dimension features from market data.
        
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
        
        # Get price data
        price = market_data[self.price_column].values
        
        # Calculate box-counting fractal dimension
        for i in range(self.window, len(price) + 1):
            # Get window of data
            window_data = price[i - self.window:i]
            
            # Calculate box-counting dimension
            box_dim = self._box_counting_dimension(window_data)
            result.loc[market_data.index[i-1], 'fd_box_dimension'] = box_dim
            
            # Calculate Higuchi fractal dimension
            higuchi_dim = self._higuchi_dimension(window_data)
            result.loc[market_data.index[i-1], 'fd_higuchi_dimension'] = higuchi_dim
            
            # Calculate Katz fractal dimension
            katz_dim = self._katz_dimension(window_data)
            result.loc[market_data.index[i-1], 'fd_katz_dimension'] = katz_dim
            
            # Calculate Petrosian fractal dimension
            petrosian_dim = self._petrosian_dimension(window_data)
            result.loc[market_data.index[i-1], 'fd_petrosian_dimension'] = petrosian_dim
            
            # Calculate complexity measures
            # Approximate Entropy
            approx_entropy = self._approximate_entropy(window_data)
            result.loc[market_data.index[i-1], 'fd_approximate_entropy'] = approx_entropy
            
            # Sample Entropy
            sample_entropy = self._sample_entropy(window_data)
            result.loc[market_data.index[i-1], 'fd_sample_entropy'] = sample_entropy
            
            # Lempel-Ziv complexity
            lz_complexity = self._lempel_ziv_complexity(window_data)
            result.loc[market_data.index[i-1], 'fd_lz_complexity'] = lz_complexity
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def _box_counting_dimension(self, data: np.ndarray) -> float:
        """
        Calculate the box-counting fractal dimension of a time series.
        
        Args:
            data: A numpy array containing the time series data
            
        Returns:
            The box-counting fractal dimension
        """
        # Normalize data to [0, 1]
        min_val = np.min(data)
        max_val = np.max(data)
        if max_val == min_val:
            return 1.0  # Flat line has dimension 1
        
        normalized_data = (data - min_val) / (max_val - min_val)
        
        # Calculate box counts for different box sizes
        box_sizes = []
        box_counts = []
        
        for box_size in range(self.min_box_size, self.max_box_size + 1, self.step_size):
            # Calculate box count for current box size
            box_count = 0
            for i in range(0, len(data) - box_size + 1, box_size):
                # Check if box contains data
                if np.max(normalized_data[i:i+box_size]) > 0:
                    box_count += 1
            
            # Store box size and count
            box_sizes.append(box_size)
            box_counts.append(box_count)
        
        # Calculate fractal dimension using linear regression
        if len(box_sizes) < 2 or len(box_counts) < 2:
            return 1.0  # Not enough data points
        
        log_box_sizes = np.log(1.0 / np.array(box_sizes))
        log_box_counts = np.log(np.array(box_counts))
        
        # Linear regression
        slope, _, _, _, _ = linregress(log_box_sizes, log_box_counts)
        
        return slope
    
    def _higuchi_dimension(self, data: np.ndarray) -> float:
        """
        Calculate the Higuchi fractal dimension of a time series.
        
        Args:
            data: A numpy array containing the time series data
            
        Returns:
            The Higuchi fractal dimension
        """
        N = len(data)
        L = []
        x = []
        
        for k in range(1, self.higuchi_kmax + 1):
            Lk = 0
            for m in range(k):
                # Calculate length of curve
                Lmk = 0
                for i in range(1, int((N - m) / k) + 1):
                    Lmk += abs(data[m + i * k] - data[m + (i - 1) * k])
                
                Lmk = Lmk * (N - 1) / (int((N - m) / k) * k)
                Lk += Lmk
            
            Lk = Lk / k
            L.append(np.log(Lk))
            x.append(np.log(1.0 / k))
        
        # Linear regression
        slope, _, _, _, _ = linregress(x, L)
        
        return slope
    
    def _katz_dimension(self, data: np.ndarray) -> float:
        """
        Calculate the Katz fractal dimension of a time series.
        
        Args:
            data: A numpy array containing the time series data
            
        Returns:
            The Katz fractal dimension
        """
        N = len(data)
        
        # Calculate the length of the curve
        L = 0
        for i in range(1, N):
            L += abs(data[i] - data[i-1])
        
        # Calculate the maximum distance from the first point
        d = np.max(np.abs(data - data[0]))
        
        if d == 0:
            return 1.0  # Flat line has dimension 1
        
        # Calculate Katz fractal dimension
        return np.log10(N) / (np.log10(d / L) + np.log10(N))
    
    def _petrosian_dimension(self, data: np.ndarray) -> float:
        """
        Calculate the Petrosian fractal dimension of a time series.
        
        Args:
            data: A numpy array containing the time series data
            
        Returns:
            The Petrosian fractal dimension
        """
        N = len(data)
        
        # Calculate the number of sign changes
        diff = np.diff(data)
        sign_changes = len(np.where(diff[:-1] * diff[1:] < 0)[0])
        
        # Calculate Petrosian fractal dimension
        return np.log10(N) / (np.log10(N) + np.log10(N / (N + 0.4 * sign_changes)))
    
    def _approximate_entropy(self, data: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculate the approximate entropy of a time series.
        
        Args:
            data: A numpy array containing the time series data
            m: Embedding dimension
            r: Tolerance
            
        Returns:
            The approximate entropy
        """
        N = len(data)
        if N < m + 1:
            return 0.0
        
        # Normalize data
        data = (data - np.mean(data)) / np.std(data)
        
        # Set tolerance
        r = r * np.std(data)
        
        # Create embedding vectors
        def create_vectors(m):
            vectors = []
            for i in range(N - m + 1):
                vectors.append(data[i:i+m])
            return np.array(vectors)
        
        # Calculate correlation integral
        def correlation_integral(vectors, r):
            N = len(vectors)
            C = 0
            for i in range(N):
                # Count vectors within tolerance
                count = np.sum(np.max(np.abs(vectors - vectors[i]), axis=1) <= r)
                C += np.log(count / N)
            return C / N
        
        # Calculate approximate entropy
        phi_m = correlation_integral(create_vectors(m), r)
        phi_m_plus_1 = correlation_integral(create_vectors(m + 1), r)
        
        return phi_m - phi_m_plus_1
    
    def _sample_entropy(self, data: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculate the sample entropy of a time series.
        
        Args:
            data: A numpy array containing the time series data
            m: Embedding dimension
            r: Tolerance
            
        Returns:
            The sample entropy
        """
        N = len(data)
        if N < m + 1:
            return 0.0
        
        # Normalize data
        data = (data - np.mean(data)) / np.std(data)
        
        # Set tolerance
        r = r * np.std(data)
        
        # Create embedding vectors
        def create_vectors(m):
            vectors = []
            for i in range(N - m + 1):
                vectors.append(data[i:i+m])
            return np.array(vectors)
        
        # Calculate number of matches
        def count_matches(vectors, r):
            N = len(vectors)
            B = 0
            for i in range(N):
                # Count vectors within tolerance (excluding self-matches)
                count = np.sum(np.max(np.abs(vectors - vectors[i]), axis=1) <= r) - 1
                B += count
            return B / (N * (N - 1))
        
        # Calculate sample entropy
        B_m = count_matches(create_vectors(m), r)
        B_m_plus_1 = count_matches(create_vectors(m + 1), r)
        
        if B_m == 0 or B_m_plus_1 == 0:
            return 0.0
        
        return -np.log(B_m_plus_1 / B_m)
    
    def _lempel_ziv_complexity(self, data: np.ndarray) -> float:
        """
        Calculate the Lempel-Ziv complexity of a time series.
        
        Args:
            data: A numpy array containing the time series data
            
        Returns:
            The Lempel-Ziv complexity
        """
        # Binarize data
        binary = np.zeros_like(data, dtype=int)
        binary[data > np.median(data)] = 1
        
        # Convert to string
        binary_str = ''.join(map(str, binary))
        
        # Calculate complexity
        i, c = 0, 1
        k, l = 1, 1
        n = len(binary_str)
        
        while k + l <= n:
            if binary_str[i+l-1] == binary_str[k+l-1]:
                l += 1
            else:
                i += 1
                if i == k:
                    c += 1
                    k += l
                    l = 1
                    i = 0
                else:
                    l = 1
        
        # Normalize by log(n)
        return c / (n / np.log2(n))
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return [
            'fd_box_dimension',
            'fd_higuchi_dimension',
            'fd_katz_dimension',
            'fd_petrosian_dimension',
            'fd_approximate_entropy',
            'fd_sample_entropy',
            'fd_lz_complexity'
        ]


class HurstExponentExtractor(BaseFeatureExtractor):
    """
    Hurst Exponent feature extractor.
    
    Determines if price movements exhibit mean-reversion or trend-following characteristics.
    """
    
    def __init__(self, name: str = "hurst_exponent", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Hurst Exponent extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - window: Window size for rolling calculations (default: 100)
                - min_lag: Minimum lag for R/S analysis (default: 2)
                - max_lag: Maximum lag for R/S analysis (default: 20)
                - step_size: Step size for lag values (default: 2)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.window = self.config.get("window", 100)
        self.min_lag = self.config.get("min_lag", 2)
        self.max_lag = self.config.get("max_lag", 20)
        self.step_size = self.config.get("step_size", 2)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract Hurst exponent features from market data.
        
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
        
        # Get price data
        price = market_data[self.price_column].values
        
        # Calculate rolling Hurst exponent
        for i in range(self.window, len(price) + 1):
            # Get window of data
            window_data = price[i - self.window:i]
            
            # Calculate returns
            returns = np.diff(np.log(window_data))
            
            # Calculate Hurst exponent using R/S analysis
            hurst = self._hurst_rs(returns)
            result.loc[market_data.index[i-1], 'he_hurst'] = hurst
            
            # Calculate Hurst exponent using DFA
            hurst_dfa = self._hurst_dfa(returns)
            result.loc[market_data.index[i-1], 'he_hurst_dfa'] = hurst_dfa
            
            # Calculate mean-reversion strength
            # H < 0.5 indicates mean-reversion, H > 0.5 indicates trend-following
            mean_reversion_strength = 0.5 - hurst
            result.loc[market_data.index[i-1], 'he_mean_reversion_strength'] = mean_reversion_strength
            
            # Calculate trend-following strength
            trend_following_strength = hurst - 0.5
            result.loc[market_data.index[i-1], 'he_trend_following_strength'] = trend_following_strength
            
            # Calculate market efficiency measure
            # H = 0.5 indicates efficient market (random walk)
            market_efficiency = 1.0 - 2.0 * abs(hurst - 0.5)
            result.loc[market_data.index[i-1], 'he_market_efficiency'] = market_efficiency
            
            # Calculate predictability index
            # Higher values indicate more predictable time series
            predictability = abs(hurst - 0.5) * 2.0
            result.loc[market_data.index[i-1], 'he_predictability'] = predictability
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def _hurst_rs(self, returns: np.ndarray) -> float:
        """
        Calculate the Hurst exponent using R/S analysis.
        
        Args:
            returns: A numpy array containing the returns
            
        Returns:
            The Hurst exponent
        """
        # Calculate R/S values for different lags
        lags = range(self.min_lag, min(self.max_lag, len(returns) // 4), self.step_size)
        rs_values = []
        
        for lag in lags:
            # Split returns into non-overlapping segments
            segments = len(returns) // lag
            rs_array = np.zeros(segments)
            
            for i in range(segments):
                segment = returns[i * lag:(i + 1) * lag]
                
                # Calculate mean-adjusted series
                mean_adj = segment - np.mean(segment)
                
                # Calculate cumulative sum
                cum_sum = np.cumsum(mean_adj)
                
                # Calculate range (max - min of cumulative sum)
                r = np.max(cum_sum) - np.min(cum_sum)
                
                # Calculate standard deviation
                s = np.std(segment)
                
                if s == 0:
                    rs_array[i] = 0  # Avoid division by zero
                else:
                    rs_array[i] = r / s
            
            # Calculate average R/S value for current lag
            rs_values.append(np.mean(rs_array))
        
        # Calculate Hurst exponent using linear regression
        if len(lags) < 2 or len(rs_values) < 2:
            return 0.5  # Not enough data points
        
        log_lags = np.log10(lags)
        log_rs = np.log10(rs_values)
        
        # Linear regression
        slope, _, _, _, _ = linregress(log_lags, log_rs)
        
        return slope
    
    def _hurst_dfa(self, returns: np.ndarray) -> float:
        """
        Calculate the Hurst exponent using Detrended Fluctuation Analysis (DFA).
        
        Args:
            returns: A numpy array containing the returns
            
        Returns:
            The Hurst exponent
        """
        # Calculate cumulative sum of returns
        y = np.cumsum(returns - np.mean(returns))
        
        # Calculate F(n) for different window sizes
        lags = range(self.min_lag, min(self.max_lag, len(returns) // 4), self.step_size)
        fluctuations = []
        
        for lag in lags:
            # Split time series into non-overlapping segments
            segments = len(y) // lag
            f_array = np.zeros(segments)
            
            for i in range(segments):
                segment = y[i * lag:(i + 1) * lag]
                
                # Calculate local trend using linear regression
                x = np.arange(lag)
                slope, intercept, _, _, _ = linregress(x, segment)
                trend = intercept + slope * x
                
                # Calculate root-mean-square fluctuation
                f_array[i] = np.sqrt(np.mean((segment - trend) ** 2))
            
            # Calculate average fluctuation for current window size
            fluctuations.append(np.mean(f_array))
        
        # Calculate Hurst exponent using linear regression
        if len(lags) < 2 or len(fluctuations) < 2:
            return 0.5  # Not enough data points
        
        log_lags = np.log10(lags)
        log_f = np.log10(fluctuations)
        
        # Linear regression
        slope, _, _, _, _ = linregress(log_lags, log_f)
        
        return slope
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return [
            'he_hurst',
            'he_hurst_dfa',
            'he_mean_reversion_strength',
            'he_trend_following_strength',
            'he_market_efficiency',
            'he_predictability'
        ]


class AutocorrelationExtractor(BaseFeatureExtractor):
    """
    Autocorrelation feature extractor.
    
    Captures temporal dependencies in price movements.
    """
    
    def __init__(self, name: str = "autocorrelation", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Autocorrelation extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
                - price_column: Column name for price data (default: 'close')
                - window: Window size for rolling calculations (default: 100)
                - max_lag: Maximum lag for autocorrelation (default: 20)
                - returns: Whether to use returns instead of prices (default: True)
                - abs_returns: Whether to use absolute returns (default: False)
                - squared_returns: Whether to use squared returns (default: False)
        """
        super().__init__(name, config)
        self.price_column = self.config.get("price_column", "close")
        self.window = self.config.get("window", 100)
        self.max_lag = self.config.get("max_lag", 20)
        self.returns = self.config.get("returns", True)
        self.abs_returns = self.config.get("abs_returns", False)
        self.squared_returns = self.config.get("squared_returns", False)
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract autocorrelation features from market data.
        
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
        
        # Get price data
        price = market_data[self.price_column].values
        
        # Calculate returns if specified
        if self.returns:
            data = np.diff(np.log(price))
            # Pad with a zero at the beginning to maintain the same length
            data = np.insert(data, 0, 0)
        else:
            data = price
        
        # Calculate absolute returns if specified
        if self.abs_returns:
            data = np.abs(data)
        
        # Calculate squared returns if specified
        if self.squared_returns:
            data = data ** 2
        
        # Calculate rolling autocorrelation
        for i in range(self.window, len(data) + 1):
            # Get window of data
            window_data = data[i - self.window:i]
            
            # Calculate autocorrelation
            acf_values = acf(window_data, nlags=self.max_lag, fft=True)[1:]  # Exclude lag 0
            
            # Store autocorrelation values
            for j in range(min(self.max_lag, len(acf_values))):
                result.loc[market_data.index[i-1], f'ac_lag_{j+1}'] = acf_values[j]
            
            # Calculate partial autocorrelation
            pacf_values = pacf(window_data, nlags=self.max_lag, method='ols')[1:]  # Exclude lag 0
            
            # Store partial autocorrelation values
            for j in range(min(self.max_lag, len(pacf_values))):
                result.loc[market_data.index[i-1], f'pac_lag_{j+1}'] = pacf_values[j]
            
            # Calculate autocorrelation decay
            if len(acf_values) > 1:
                # Fit exponential decay: acf(k) = exp(-lambda * k)
                lags = np.arange(1, len(acf_values) + 1)
                # Use absolute values for fitting
                abs_acf = np.abs(acf_values)
                # Add small constant to avoid log(0)
                abs_acf = np.maximum(abs_acf, 1e-10)
                log_acf = np.log(abs_acf)
                
                # Linear regression
                slope, intercept, _, _, _ = linregress(lags, log_acf)
                
                # Store decay rate (negative slope)
                result.loc[market_data.index[i-1], 'ac_decay_rate'] = -slope
                
                # Store half-life
                if slope < 0:
                    half_life = -np.log(2) / slope
                    result.loc[market_data.index[i-1], 'ac_half_life'] = half_life
                else:
                    result.loc[market_data.index[i-1], 'ac_half_life'] = np.nan
            
            # Calculate autocorrelation integral (sum of absolute autocorrelations)
            ac_integral = np.sum(np.abs(acf_values))
            result.loc[market_data.index[i-1], 'ac_integral'] = ac_integral
            
            # Calculate autocorrelation ratio (ratio of positive to negative autocorrelations)
            pos_count = np.sum(acf_values > 0)
            neg_count = np.sum(acf_values < 0)
            if neg_count > 0:
                ac_ratio = pos_count / neg_count
            else:
                ac_ratio = pos_count if pos_count > 0 else 0
            result.loc[market_data.index[i-1], 'ac_ratio'] = ac_ratio
            
            # Calculate Ljung-Box statistic (test for autocorrelation)
            lb_stat = self._ljung_box(window_data, self.max_lag)
            result.loc[market_data.index[i-1], 'ac_ljung_box'] = lb_stat
        
        # Forward fill NaN values for the first window
        result = result.fillna(method='ffill')
        
        return result
    
    def _ljung_box(self, data: np.ndarray, lags: int) -> float:
        """
        Calculate the Ljung-Box statistic for testing autocorrelation.
        
        Args:
            data: A numpy array containing the time series data
            lags: Number of lags to include
            
        Returns:
            The Ljung-Box statistic
        """
        n = len(data)
        acf_values = acf(data, nlags=lags, fft=True)[1:]  # Exclude lag 0
        
        # Calculate Ljung-Box statistic
        lb_stat = n * (n + 2) * np.sum([(acf_values[k] ** 2) / (n - k - 1) for k in range(len(acf_values))])
        
        return lb_stat
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        feature_names = [
            'ac_decay_rate',
            'ac_half_life',
            'ac_integral',
            'ac_ratio',
            'ac_ljung_box'
        ]
        
        for i in range(self.max_lag):
            feature_names.extend([
                f'ac_lag_{i+1}',
                f'pac_lag_{i+1}'
            ])
        
        return feature_names