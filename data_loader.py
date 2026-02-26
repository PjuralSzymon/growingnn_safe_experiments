"""
Data Loader for UCR/UEA Time Series Datasets from Local Files

Classes:
- TimeSeriesLoader: Load datasets from various file formats
- TimeSeriesAugmenter: Augment time series with jittering and time warping

Supports loading from:
- .ts files (sktime time series format)
- .arff files (WEKA format)
- .txt files (simple format: label followed by values)

Author: Auto-generated
"""

import os
import logging
import numpy as np
from typing import Tuple, Optional, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ===================== TimeSeriesLoader Class =====================

class TimeSeriesLoader:
    """
    Load time series datasets from local files.
    
    Supports .ts, .arff, and .txt file formats commonly used for UCR/UEA datasets.
    
    Parameters
    ----------
    dataset_path : str
        Root path containing dataset folders (default: 'dataset')
    normalize : bool or str
        Normalization method to apply on load:
        - False: No normalization
        - True or 'zscore': Z-normalization (mean=0, std=1) - standard for SAX/SAFE
        - 'minmax': Min-max scaling to [0, 1]
        - 'minmax_symmetric': Min-max scaling to [-1, 1]
        - 'robust': Robust scaling using median and IQR
        
    Example
    -------
    >>> loader = TimeSeriesLoader(dataset_path='dataset', normalize='zscore')
    >>> X_train, y_train = loader.load('Adiac', split='train')
    >>> X_test, y_test = loader.load('Adiac', split='test')
    """
    
    # Normalization method constants
    NORM_ZSCORE = 'zscore'
    NORM_MINMAX = 'minmax'
    NORM_MINMAX_SYMMETRIC = 'minmax_symmetric'
    NORM_ROBUST = 'robust'
    
    def __init__(self, dataset_path: str = 'dataset', normalize: bool = True):
        self.dataset_path = dataset_path
        # Handle boolean for backward compatibility
        if normalize is True:
            self.normalize = self.NORM_ZSCORE
        elif normalize is False:
            self.normalize = None
        else:
            self.normalize = normalize
        
    def load(self, dataset_name: str, split: str = 'train') -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a dataset by name and split.
        
        Parameters
        ----------
        dataset_name : str
            Name of the dataset (e.g., 'Adiac', 'Coffee')
        split : str
            'train' or 'test'
            
        Returns
        -------
        X : numpy.ndarray
            Time series data of shape (n_samples, n_timesteps)
        y : numpy.ndarray
            Labels for each time series
        """
        split_suffix = "TRAIN" if split.lower() == "train" else "TEST"
        
        # Try different file formats in order of preference
        file_formats = [
            (f"{dataset_name}_{split_suffix}.arff", self._load_arff),
            (f"{dataset_name}_{split_suffix}.ts", self._load_ts),
            (f"{dataset_name}_{split_suffix}.txt", self._load_txt),
        ]
        
        X, y = None, None
        
        for filename, loader_func in file_formats:
            filepath = os.path.join(self.dataset_path, dataset_name, filename)
            
            if os.path.exists(filepath):
                logging.info(f"Loading dataset from: {filepath}")
                try:
                    X, y = loader_func(filepath)
                    logging.info(f"Successfully loaded {len(X)} samples from {filename}")
                    break
                except Exception as e:
                    logging.warning(f"Failed to load {filename}: {e}")
                    continue
        
        if X is None or len(X) == 0:
            raise FileNotFoundError(
                f"Could not load dataset '{dataset_name}' ({split}) from {self.dataset_path}. "
                f"Expected files: {[f[0] for f in file_formats]}"
            )
        
        # Normalize if requested
        if self.normalize:
            X = self.normalize_data(X, method=self.normalize)
        
        logging.info(f"Dataset '{dataset_name}' ({split}): {X.shape[0]} samples, {X.shape[1]} timesteps")
        
        return X, y
    
    def load_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load from a specific file path.
        
        Parameters
        ----------
        filepath : str
            Full path to the file
            
        Returns
        -------
        X : numpy.ndarray
            Time series data
        y : numpy.ndarray
            Labels
        """
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext == '.arff':
            X, y = self._load_arff(filepath)
        elif ext == '.ts':
            X, y = self._load_ts(filepath)
        elif ext == '.txt':
            X, y = self._load_txt(filepath)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        
        if self.normalize:
            X = self.normalize_data(X, method=self.normalize)
            
        return X, y
    
    def normalize_data(self, X: np.ndarray, method: str = 'zscore') -> np.ndarray:
        """
        Normalize time series data using the specified method.
        
        Each time series is normalized independently (instance normalization).
        
        Parameters
        ----------
        X : numpy.ndarray
            Time series data of shape (n_samples, n_timesteps)
        method : str
            Normalization method:
            - 'zscore': Z-normalization (x - mean) / std → mean=0, std=1
              Best for SAX/SAFE as it assumes N(0,1) distribution
            - 'minmax': Min-max scaling → [0, 1]
            - 'minmax_symmetric': Min-max scaling → [-1, 1]
            - 'robust': Robust scaling using median and IQR
              Better for data with outliers
              
        Returns
        -------
        X_normalized : numpy.ndarray
            Normalized time series data
        """
        X = np.array(X, dtype=float)
        
        if method == self.NORM_ZSCORE or method == 'z-score':
            return self._normalize_zscore(X)
        elif method == self.NORM_MINMAX:
            return self._normalize_minmax(X, symmetric=False)
        elif method == self.NORM_MINMAX_SYMMETRIC:
            return self._normalize_minmax(X, symmetric=True)
        elif method == self.NORM_ROBUST:
            return self._normalize_robust(X)
        else:
            logging.warning(f"Unknown normalization method '{method}', using zscore")
            return self._normalize_zscore(X)
    
    def _normalize_zscore(self, X: np.ndarray) -> np.ndarray:
        """
        Z-normalization (standardization): (x - mean) / std
        
        Standard method for time series, especially for SAX/SAFE.
        Assumes data follows approximately normal distribution.
        Result has mean=0 and std=1.
        """
        X_norm = []
        for series in X:
            mu = np.mean(series)
            sigma = np.std(series)
            if sigma == 0:
                normalized = series - mu
            else:
                normalized = (series - mu) / sigma
            X_norm.append(normalized)
        return np.array(X_norm)
    
    def _normalize_minmax(self, X: np.ndarray, symmetric: bool = False) -> np.ndarray:
        """
        Min-max normalization: scales to [0, 1] or [-1, 1].
        
        Preserves the shape of the distribution.
        Sensitive to outliers.
        """
        X_norm = []
        for series in X:
            min_val = np.min(series)
            max_val = np.max(series)
            range_val = max_val - min_val
            
            if range_val == 0:
                normalized = np.zeros_like(series)
            else:
                normalized = (series - min_val) / range_val
                if symmetric:
                    normalized = normalized * 2 - 1  # Scale to [-1, 1]
            X_norm.append(normalized)
        return np.array(X_norm)
    
    def _normalize_robust(self, X: np.ndarray) -> np.ndarray:
        """
        Robust normalization using median and IQR.
        
        (x - median) / IQR
        
        More robust to outliers than z-normalization.
        Good for data with extreme values.
        """
        X_norm = []
        for series in X:
            median = np.median(series)
            q75, q25 = np.percentile(series, [75, 25])
            iqr = q75 - q25
            
            if iqr == 0:
                normalized = series - median
            else:
                normalized = (series - median) / iqr
            X_norm.append(normalized)
        return np.array(X_norm)
    
    def _load_ts(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load from .ts file format."""
        X = []
        y = []
        
        with open(filepath, 'r') as f:
            in_data_section = False
            
            for line in f:
                line = line.strip()
                
                if not line:
                    continue
                    
                if line.lower() == '@data':
                    in_data_section = True
                    continue
                
                if line.startswith('@'):
                    continue
                
                if in_data_section:
                    if ':' in line:
                        parts = line.split(':')
                        if len(parts) >= 2:
                            values_str = parts[-1]
                            values = [float(v) for v in values_str.split(',') if v.strip()]
                            try:
                                label = parts[0]
                                X.append(values)
                                y.append(label)
                            except:
                                continue
                    else:
                        values = line.split(',')
                        if len(values) > 1:
                            try:
                                series = [float(v) for v in values[:-1]]
                                label = values[-1].strip()
                                X.append(series)
                                y.append(label)
                            except ValueError:
                                try:
                                    label = values[0].strip()
                                    series = [float(v) for v in values[1:]]
                                    X.append(series)
                                    y.append(label)
                                except:
                                    continue
        
        return np.array(X), np.array(y)
    
    def _load_arff(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load from .arff file format."""
        X = []
        y = []
        
        class_index = -1
        
        with open(filepath, 'r') as f:
            in_data_section = False
            attribute_count = 0
            
            for line in f:
                line = line.strip()
                
                if not line or line.startswith('%'):
                    continue
                
                if line.lower().startswith('@attribute'):
                    if 'class' in line.lower() or '{' in line:
                        class_index = attribute_count
                    attribute_count += 1
                    continue
                
                if line.lower() == '@data':
                    in_data_section = True
                    if class_index == -1:
                        class_index = attribute_count - 1
                    continue
                
                if line.startswith('@'):
                    continue
                
                if in_data_section:
                    values = line.split(',')
                    if len(values) > 1:
                        try:
                            label = values[class_index].strip()
                            series = []
                            for i, v in enumerate(values):
                                if i != class_index:
                                    series.append(float(v.strip()))
                            X.append(series)
                            y.append(label)
                        except (ValueError, IndexError):
                            continue
        
        return np.array(X), np.array(y)
    
    def _load_txt(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load from .txt file format (UCR format)."""
        X = []
        y = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                values = line.split()
                if len(values) > 1:
                    try:
                        label = values[0]
                        series = [float(v) for v in values[1:]]
                        X.append(series)
                        y.append(label)
                    except ValueError:
                        continue
        
        return np.array(X), np.array(y)


# ===================== TimeSeriesAugmenter Class =====================

class TimeSeriesAugmenter:
    """
    Augment time series data using jittering (noise), time warping, and Random Guided Warping.
    
    Parameters
    ----------
    jitter_level : float
        Noise intensity 0-1 (default: 0.1)
        - 0.0 = no noise
        - 0.1 = noise std = 10% of series std
        - 1.0 = noise std = 100% of series std
    warp_level : float
        Time warping intensity 0-1 (default: 0.1)
        - 0.0 = no warping
        - 0.5 = moderate warping
        - 1.0 = strong warping
    rgw_level : float
        Random Guided Warping intensity 0-1 (default: 0.0)
        - 0.0 = no RGW (disabled)
        - 0.3 = mild warping toward guide series
        - 1.0 = strong warping toward guide series
    random_state : int
        Random seed for reproducibility (default: 42)
        
    Example
    -------
    >>> augmenter = TimeSeriesAugmenter(jitter_level=0.15, warp_level=0.1, rgw_level=0.2)
    >>> X_aug, y_aug = augmenter.augment(X_train, y_train, min_samples_per_class=20)
    """
    
    def __init__(
        self,
        jitter_level: float = 0.1,
        warp_level: float = 0.1,
        rgw_level: float = 0.0,
        random_state: int = 42
    ):
        self.jitter_level = jitter_level
        self.warp_level = warp_level
        self.rgw_level = rgw_level
        self.random_state = random_state
        
    def augment(
        self,
        X: np.ndarray,
        y: np.ndarray,
        min_samples_per_class: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset to ensure minimum samples per class.
        
        Original samples are kept, and new augmented samples are added
        to reach the minimum sample count per class.
        
        Parameters
        ----------
        X : numpy.ndarray
            Time series data of shape (n_samples, n_timesteps)
        y : numpy.ndarray
            Labels for each time series
        min_samples_per_class : int
            Minimum number of samples per class
            
        Returns
        -------
        X_augmented : numpy.ndarray
            Augmented time series data
        y_augmented : numpy.ndarray
            Labels for augmented data
        """
        np.random.seed(self.random_state)
        
        X = np.array(X)
        y = np.array(y)
        
        unique_classes = np.unique(y)
        
        # Start with original data
        X_augmented = list(X)
        y_augmented = list(y)
        
        logging.info(f"Augmenting dataset to min {min_samples_per_class} samples per class")
        logging.info(f"  - Jitter level: {self.jitter_level}")
        logging.info(f"  - Warp level: {self.warp_level}")
        logging.info(f"  - RGW level: {self.rgw_level}")
        
        total_added = 0
        
        for cls in unique_classes:
            class_indices = np.where(y == cls)[0]
            n_samples = len(class_indices)
            n_to_add = max(0, min_samples_per_class - n_samples)
            
            if n_to_add > 0:
                logging.info(f"  Class '{cls}': {n_samples} samples -> adding {n_to_add} augmented samples")
                
                for i in range(n_to_add):
                    source_idx = np.random.choice(class_indices)
                    source_series = X[source_idx]
                    
                    # Vary augmentation intensity slightly for diversity
                    jitter_var = self.jitter_level * np.random.uniform(0.8, 1.2)
                    warp_var = self.warp_level * np.random.uniform(0.8, 1.2)
                    rgw_var = self.rgw_level * np.random.uniform(0.8, 1.2)
                    
                    # Apply Random Guided Warping if enabled
                    if rgw_var > 0 and len(class_indices) > 1:
                        # Select a different sample from same class as guide
                        guide_indices = class_indices[class_indices != source_idx]
                        if len(guide_indices) > 0:
                            guide_idx = np.random.choice(guide_indices)
                            guide_series = X[guide_idx]
                            augmented_series = self._random_guided_warp(source_series, guide_series, rgw_var)
                        else:
                            augmented_series = source_series.copy()
                    else:
                        augmented_series = source_series.copy()
                    
                    # Apply standard augmentations
                    augmented_series = self._augment_single(augmented_series, jitter_var, warp_var)
                    
                    X_augmented.append(augmented_series)
                    y_augmented.append(cls)
                    total_added += 1
        
        X_augmented = np.array(X_augmented)
        y_augmented = np.array(y_augmented)
        
        logging.info(f"Augmentation complete: {len(X)} -> {len(X_augmented)} samples (+{total_added} new)")
        
        return X_augmented, y_augmented
    
    def augment_single(self, series: np.ndarray) -> np.ndarray:
        """
        Augment a single time series.
        
        Parameters
        ----------
        series : numpy.ndarray
            Original time series
            
        Returns
        -------
        numpy.ndarray
            Augmented time series
        """
        return self._augment_single(series, self.jitter_level, self.warp_level)
    
    def _augment_single(
        self,
        series: np.ndarray,
        jitter_level: float,
        warp_level: float
    ) -> np.ndarray:
        """Apply augmentation to a single time series."""
        augmented = series.copy()
        
        # Apply time warping first (structural change)
        if warp_level > 0:
            augmented = self._time_warp(augmented, warp_level)
        
        # Apply jittering (additive noise)
        if jitter_level > 0:
            augmented = self._jitter(augmented, jitter_level)
        
        return augmented
    
    def _jitter(self, series: np.ndarray, noise_level: float) -> np.ndarray:
        """Add random Gaussian noise to a time series."""
        if noise_level <= 0:
            return series.copy()
        
        sigma = noise_level * np.std(series)
        noise = np.random.normal(0, sigma, len(series))
        return series + noise
    
    def _time_warp(self, series: np.ndarray, warp_level: float) -> np.ndarray:
        """Apply time warping to a time series."""
        if warp_level <= 0:
            return series.copy()
        
        n = len(series)
        n_warp_points = max(2, int(3 + warp_level * 5))
        
        orig_indices = np.linspace(0, n - 1, n_warp_points)
        
        max_offset = warp_level * n * 0.1
        offsets = np.random.uniform(-max_offset, max_offset, n_warp_points)
        offsets[0] = 0
        offsets[-1] = 0
        
        warped_indices = orig_indices + offsets
        warped_indices = np.clip(warped_indices, 0, n - 1)
        warped_indices = np.sort(warped_indices)
        
        full_orig = np.arange(n)
        full_warped = np.interp(
            full_orig,
            np.linspace(0, n - 1, n_warp_points),
            warped_indices
        )
        
        warped_series = np.interp(full_warped, np.arange(n), series)
        
        return warped_series
    
    def _random_guided_warp(
        self,
        source: np.ndarray,
        guide: np.ndarray,
        rgw_level: float
    ) -> np.ndarray:
        """
        Random Guided Warping (RGW) - warp source series toward guide series.
        
        Uses DTW-inspired alignment to create realistic augmentations by
        warping the source time series toward a guide series from the same class.
        
        Parameters
        ----------
        source : numpy.ndarray
            Source time series to augment
        guide : numpy.ndarray
            Guide time series (should be from same class)
        rgw_level : float
            Warping intensity 0-1 (0 = no change, 1 = fully warp toward guide)
            
        Returns
        -------
        numpy.ndarray
            Warped time series
        """
        if rgw_level <= 0:
            return source.copy()
        
        n = len(source)
        m = len(guide)
        
        # Ensure same length (resample guide if needed)
        if m != n:
            guide = np.interp(np.linspace(0, m - 1, n), np.arange(m), guide)
        
        # Compute DTW-like alignment using simplified approach
        # (Full DTW is O(n*m), we use a faster approximation)
        warped = self._dtw_guided_warp(source, guide, rgw_level)
        
        return warped
    
    def _dtw_guided_warp(
        self,
        source: np.ndarray,
        guide: np.ndarray,
        blend_factor: float
    ) -> np.ndarray:
        """
        Simplified DTW-guided warping using local alignment.
        
        Creates a warping path that aligns similar regions between
        source and guide, then applies partial warping.
        """
        n = len(source)
        
        # Compute cumulative distance matrix (simplified DTW)
        # Use a band constraint for efficiency
        band_size = max(1, n // 10)
        
        # Find local alignment using cross-correlation
        # This identifies how to warp source to match guide
        warp_path = self._compute_warp_path(source, guide, band_size)
        
        # Apply warping with blend factor
        # blend_factor=0: keep source, blend_factor=1: fully warp to guide alignment
        warped_indices = np.arange(n) * (1 - blend_factor) + warp_path * blend_factor
        warped_indices = np.clip(warped_indices, 0, n - 1)
        
        # Interpolate source at warped positions
        warped = np.interp(warped_indices, np.arange(n), source)
        
        # Optionally blend values (not just timing)
        # This creates smoother transitions
        value_blend = blend_factor * 0.3  # Subtle value blending
        warped = warped * (1 - value_blend) + guide * value_blend
        
        return warped
    
    def _compute_warp_path(
        self,
        source: np.ndarray,
        guide: np.ndarray,
        band_size: int
    ) -> np.ndarray:
        """
        Compute a warping path that aligns source to guide.
        
        Uses a simplified approach based on local similarity matching.
        """
        n = len(source)
        warp_path = np.zeros(n)
        
        for i in range(n):
            # Search within a band around position i
            start = max(0, i - band_size)
            end = min(n, i + band_size + 1)
            
            # Find the position in guide that best matches source[i]
            window = guide[start:end]
            distances = np.abs(window - source[i])
            
            # Weight by distance from current position (prefer nearby matches)
            position_weights = np.exp(-0.5 * np.abs(np.arange(start, end) - i) / max(1, band_size))
            weighted_distances = distances / (position_weights + 1e-6)
            
            best_offset = np.argmin(weighted_distances)
            warp_path[i] = start + best_offset
        
        # Smooth the warp path to avoid discontinuities
        kernel_size = max(3, n // 20)
        if kernel_size % 2 == 0:
            kernel_size += 1
        warp_path = self._smooth_path(warp_path, kernel_size)
        
        return warp_path
    
    def _smooth_path(self, path: np.ndarray, kernel_size: int) -> np.ndarray:
        """Smooth a warping path using moving average."""
        kernel = np.ones(kernel_size) / kernel_size
        # Pad to handle edges
        padded = np.pad(path, kernel_size // 2, mode='edge')
        smoothed = np.convolve(padded, kernel, mode='valid')
        return smoothed


# ===================== Convenience Functions (backward compatibility) =====================

def load_from_arff_file(filepath: str, normalize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Load from .arff file (convenience function)."""
    loader = TimeSeriesLoader(normalize=normalize)
    return loader._load_arff(filepath)


def load_from_ts_file(filepath: str, normalize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Load from .ts file (convenience function)."""
    loader = TimeSeriesLoader(normalize=normalize)
    return loader._load_ts(filepath)


def load_from_txt_file(filepath: str, normalize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Load from .txt file (convenience function)."""
    loader = TimeSeriesLoader(normalize=normalize)
    return loader._load_txt(filepath)


def augment_time_series(
    X: np.ndarray,
    y: np.ndarray,
    min_samples_amount: int = 20,
    jitter_level: float = 0.1,
    warp_level: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Augment time series (convenience function for backward compatibility)."""
    augmenter = TimeSeriesAugmenter(
        jitter_level=jitter_level,
        warp_level=warp_level,
        random_state=random_state
    )
    return augmenter.augment(X, y, min_samples_per_class=min_samples_amount)


# ===================== Quick Test =====================

if __name__ == "__main__":
    dataset_path = "dataset"
    dataset_name = "Adiac"
    
    print(f"\n{'='*60}")
    print(f"Testing data_loader classes with dataset: {dataset_name}")
    print(f"{'='*60}\n")
    
    try:
        # Test TimeSeriesLoader
        print("Testing TimeSeriesLoader...")
        loader = TimeSeriesLoader(dataset_path=dataset_path, normalize=True)
        
        X_train, y_train = loader.load(dataset_name, 'train')
        print(f"\nTRAIN SET:")
        print(f"  X shape: {X_train.shape}")
        print(f"  y shape: {y_train.shape}")
        print(f"  Classes: {np.unique(y_train)[:10]}{'...' if len(np.unique(y_train)) > 10 else ''}")
        print(f"  Num classes: {len(np.unique(y_train))}")
        
        X_test, y_test = loader.load(dataset_name, 'test')
        print(f"\nTEST SET:")
        print(f"  X shape: {X_test.shape}")
        print(f"  y shape: {y_test.shape}")
        
        # Test TimeSeriesAugmenter
        print("\n" + "-"*40)
        print("Testing TimeSeriesAugmenter...")
        augmenter = TimeSeriesAugmenter(jitter_level=0.1, warp_level=0.1)
        
        X_aug, y_aug = augmenter.augment(X_train, y_train, min_samples_per_class=15)
        print(f"\nAUGMENTED SET:")
        print(f"  X shape: {X_aug.shape}")
        print(f"  y shape: {y_aug.shape}")
        
        print(f"\n{'='*60}")
        print("SUCCESS! Data loader classes working correctly.")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
