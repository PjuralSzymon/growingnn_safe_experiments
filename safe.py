"""
SAFE (Simple and Fast Segmented word Embedding-based) Preprocessing Module

This module implements the SAFE preprocessing pipeline for time series classification.
It converts raw time series data into word embeddings that can be used with any
neural network classifier.

Based on: Tabassum et al. (2022), "Time-series classification with SAFE"

This implementation uses Simple SAX (without PAA) as described in the paper:
- Each time point is directly converted to a symbol using breakpoints
- No dimensionality reduction via PAA
- Words are extracted using a sliding window over the symbol sequence

Usage:
------
    from safe import SAFE
    
    # Initialize and fit (Simple SAX - no PAA)
    safe = SAFE(word_length=6, alphabet_size=4, embedding_dim=50)
    safe.fit(X_train)
    
    # Get embeddings for your neural network
    X_train_emb = safe.transform(X_train)
    X_test_emb = safe.transform(X_test)
    
    # Use with any classifier
    model.fit(X_train_emb, y_train)
    predictions = model.predict(X_test_emb)
"""

import numpy as np
from collections import defaultdict
from typing import List, Tuple, Optional, Union, Literal
import string

# SAXpy imports
from saxpy.alphabet import cuts_for_asize
from saxpy.znorm import znorm


class SAFE:
    """
    SAFE (Simple and Fast Segmented word Embedding-based) Preprocessor.
    
    Transforms time series data into dense vector embeddings using:
    1. Simple SAX discretization (NO PAA - each point becomes a symbol)
    2. Word extraction via sliding window over symbol sequence
    3. Word2Vec word embeddings
    4. Embedding aggregation
    
    This implementation follows the paper's "Simple SAX" approach where:
    - Each time point is directly converted to a symbol using breakpoints
    - No dimensionality reduction via PAA
    - Words are extracted using a sliding window over the symbol sequence
    
    The output embeddings can be used with any machine learning classifier
    or neural network of your choice.
    
    Parameters
    ----------
    word_length : int, default=6
        Length of words extracted from the symbol sequence.
        Determines how many consecutive symbols form a word.
        
    alphabet_size : int, default=4
        Number of symbols in the SAX alphabet (2-26).
        Higher values provide finer granularity.
        e.g., 4 = {a, b, c, d}, 8 = {a, b, c, d, e, f, g, h}
        
    stride : int, default=1
        Step size when extracting words from symbol sequence.
        stride=1 means overlapping words, stride=word_length means non-overlapping.
        
    numerosity_reduction : bool, default=True
        Whether to remove consecutive duplicate words.
        Helps reduce redundancy in the word sequence.
        
    embedding_dim : int, default=50
        Dimensionality of word embeddings.
        
    embedding_window : int, default=5
        Context window size for Word2Vec training.
        
    embedding_epochs : int, default=50
        Number of training epochs for Word2Vec.
        
    embedding_min_count : int, default=1
        Minimum word frequency for Word2Vec.
        Words appearing less often are ignored.
        
    embedding_sg : int, default=1
        Word2Vec training algorithm:
        - 1: Skip-gram (recommended for small datasets)
        - 0: CBOW (faster, better for large datasets)
        
    aggregation : str, default='mean'
        How to aggregate word embeddings into a single vector:
        - 'mean': Average of all word embeddings
        - 'max': Element-wise maximum
        - 'sum': Sum of all embeddings
        - 'concat_stats': Concatenate mean, max, and std
        - 'temporal_pyramid': Multi-scale temporal pooling
        
    random_state : int or None, default=42
        Random seed for reproducibility.
        
    verbose : bool, default=True
        Whether to print progress messages.
    
    Attributes
    ----------
    vocabulary_ : set
        Set of unique SAX words found during fitting.
        
    word2vec_ : Word2Vec
        Trained Word2Vec model.
        
    is_fitted_ : bool
        Whether the model has been fitted.
        
    embedding_matrix_ : numpy.ndarray
        Matrix of word embeddings (vocab_size x embedding_dim).
        
    breakpoints_ : numpy.ndarray
        SAX breakpoints for the chosen alphabet size.
    
    Examples
    --------
    >>> import numpy as np
    >>> from safe import SAFE
    >>> 
    >>> # Generate sample data
    >>> X_train = np.random.randn(100, 150)  # 100 samples, 150 timesteps
    >>> X_test = np.random.randn(20, 150)
    >>> 
    >>> # Create SAFE preprocessor (Simple SAX - no PAA)
    >>> safe = SAFE(word_length=6, alphabet_size=4, embedding_dim=50)
    >>> safe.fit(X_train)
    >>> 
    >>> # Get embeddings
    >>> train_embeddings = safe.transform(X_train)  # Shape: (100, 50)
    >>> test_embeddings = safe.transform(X_test)    # Shape: (20, 50)
    >>> 
    >>> # Use with any classifier
    >>> from sklearn.svm import SVC
    >>> clf = SVC()
    >>> clf.fit(train_embeddings, y_train)
    """
    
    def __init__(
        self,
        # Simple SAX parameters (NO PAA)
        word_length: int = 6,
        alphabet_size: int = 4,
        stride: int = 1,
        numerosity_reduction: bool = True,
        # Embedding parameters
        embedding_dim: int = 50,
        embedding_window: int = 5,
        embedding_epochs: int = 50,
        embedding_min_count: int = 1,
        embedding_sg: int = 1,
        # Aggregation
        aggregation: Literal['mean', 'max', 'sum', 'concat_stats', 'temporal_pyramid'] = 'mean',
        # Other
        random_state: Optional[int] = 42,
        verbose: bool = True
    ):
        # Validate parameters
        if word_length < 1:
            raise ValueError(f"word_length must be >= 1, got {word_length}")
        if alphabet_size < 2 or alphabet_size > 26:
            raise ValueError(f"alphabet_size must be between 2 and 26, got {alphabet_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if aggregation not in ['mean', 'max', 'sum', 'concat_stats', 'temporal_pyramid']:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        
        # Simple SAX parameters (NO PAA)
        self.word_length = word_length
        self.alphabet_size = alphabet_size
        self.stride = stride
        self.numerosity_reduction = numerosity_reduction
        
        # Embedding parameters
        self.embedding_dim = embedding_dim
        self.embedding_window = embedding_window
        self.embedding_epochs = embedding_epochs
        self.embedding_min_count = embedding_min_count
        self.embedding_sg = embedding_sg
        
        # Aggregation
        self.aggregation = aggregation
        
        # Other
        self.random_state = random_state
        self.verbose = verbose
        
        # State
        self.vocabulary_ = set()
        self.word_to_idx_ = {}
        self.idx_to_word_ = {}
        self.word2vec_ = None
        self.is_fitted_ = False
        self.embedding_matrix_ = None
        
        # Precompute breakpoints and alphabet
        self.breakpoints_ = cuts_for_asize(alphabet_size)
        self.alphabet_ = string.ascii_lowercase[:alphabet_size]
        
    def _log(self, message: str):
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)
    
    def _point_to_symbol(self, value: float) -> str:
        """
        Convert a single numeric value to a SAX symbol.
        
        Uses breakpoints to determine which symbol to assign.
        Assumes the input is z-normalized (mean=0, std=1).
        
        Parameters
        ----------
        value : float
            A single z-normalized time point
            
        Returns
        -------
        str
            A single character (a, b, c, ...) representing the symbol
        """
        # Find which breakpoint interval the value falls into
        for i, breakpoint in enumerate(self.breakpoints_):
            if value < breakpoint:
                return self.alphabet_[i]
        return self.alphabet_[-1]
    
    def _series_to_symbols(self, series: np.ndarray) -> str:
        """
        Convert a time series to a symbolic string (Simple SAX - NO PAA).
        
        Each time point is directly converted to a symbol using breakpoints.
        This preserves the full length of the time series.
        
        Parameters
        ----------
        series : numpy.ndarray
            1D z-normalized time series
            
        Returns
        -------
        str
            Symbolic representation of the time series (same length)
        """
        series = np.array(series).flatten()
        symbols = ''.join(self._point_to_symbol(v) for v in series)
        return symbols
    
    def _extract_words(self, symbol_string: str) -> List[str]:
        """
        Extract words from a symbolic string using sliding window.
        
        Parameters
        ----------
        symbol_string : str
            Symbolic representation of a time series
            
        Returns
        -------
        list of str
            Sequence of words extracted from the symbol string
        """
        if len(symbol_string) < self.word_length:
            # If string is shorter than word_length, return it as a single word
            return [symbol_string]
        
        words = []
        for i in range(0, len(symbol_string) - self.word_length + 1, self.stride):
            word = symbol_string[i:i + self.word_length]
            words.append(word)
        
        # Apply numerosity reduction (remove consecutive duplicates)
        if self.numerosity_reduction and len(words) > 1:
            reduced_words = [words[0]]
            for word in words[1:]:
                if word != reduced_words[-1]:
                    reduced_words.append(word)
            words = reduced_words
        
        return words
    
    def _series_to_sax_words(self, series: np.ndarray) -> List[str]:
        """
        Convert a single time series to a sequence of SAX words (Simple SAX - NO PAA).
        
        This method:
        1. Converts each time point directly to a symbol (no PAA reduction)
        2. Extracts words using a sliding window over the symbol sequence
        3. Optionally applies numerosity reduction
        
        Parameters
        ----------
        series : numpy.ndarray
            1D array representing a z-normalized time series
            
        Returns
        -------
        list of str
            Ordered sequence of SAX words
        """
        series = np.array(series).flatten()
        
        # Check if series is long enough
        if len(series) < self.word_length:
            raise ValueError(
                f"Time series length ({len(series)}) is shorter than "
                f"word_length ({self.word_length})"
            )
        
        # Step 1: Convert each point to a symbol (Simple SAX - NO PAA)
        symbol_string = self._series_to_symbols(series)
        
        # Step 2: Extract words using sliding window
        word_sequence = self._extract_words(symbol_string)
        
        return word_sequence
    
    def _preprocess_series(self, series: np.ndarray) -> List[str]:
        """
        Full preprocessing of a single time series (Simple SAX - NO PAA).
        
        Parameters
        ----------
        series : numpy.ndarray
            1D time series array (should be z-normalized)
            
        Returns
        -------
        list of str
            Word sequence extracted from the symbolic representation
        """
        return self._series_to_sax_words(series)
    
    def _preprocess_batch(self, X: np.ndarray) -> List[List[str]]:
        """
        Preprocess multiple time series.
        
        Parameters
        ----------
        X : numpy.ndarray
            2D array of shape (n_samples, n_timesteps)
            
        Returns
        -------
        list of lists
            Word sequences for each time series
        """
        sequences = []
        for i, series in enumerate(X):
            try:
                seq = self._preprocess_series(series)
                sequences.append(seq)
            except Exception as e:
                raise ValueError(f"Error processing series {i}: {e}")
        return sequences
    
    def _aggregate_embeddings(self, word_embeddings: np.ndarray) -> np.ndarray:
        """
        Aggregate word embeddings into a single vector.
        
        Parameters
        ----------
        word_embeddings : numpy.ndarray
            2D array of shape (n_words, embedding_dim)
            
        Returns
        -------
        numpy.ndarray
            1D aggregated embedding vector
        """
        if len(word_embeddings) == 0:
            if self.aggregation == 'concat_stats':
                return np.zeros(self.embedding_dim * 3)
            elif self.aggregation == 'temporal_pyramid':
                # 1 + 2 + 4 = 7 segments
                return np.zeros(self.embedding_dim * 7)
            else:
                return np.zeros(self.embedding_dim)
        
        if self.aggregation == 'mean':
            return np.mean(word_embeddings, axis=0)
        
        elif self.aggregation == 'max':
            return np.max(word_embeddings, axis=0)
        
        elif self.aggregation == 'sum':
            return np.sum(word_embeddings, axis=0)
        
        elif self.aggregation == 'concat_stats':
            mean_emb = np.mean(word_embeddings, axis=0)
            max_emb = np.max(word_embeddings, axis=0)
            std_emb = np.std(word_embeddings, axis=0)
            return np.concatenate([mean_emb, max_emb, std_emb])
        
        elif self.aggregation == 'temporal_pyramid':
            result = []
            levels = 3  # 1 + 2 + 4 = 7 segments total
            
            for level in range(levels):
                n_segments = 2 ** level
                segment_size = max(1, len(word_embeddings) // n_segments)
                
                for i in range(n_segments):
                    start = i * segment_size
                    end = min((i + 1) * segment_size, len(word_embeddings))
                    if start < len(word_embeddings):
                        segment_emb = np.mean(word_embeddings[start:end], axis=0)
                    else:
                        segment_emb = np.zeros(self.embedding_dim)
                    result.append(segment_emb)
            
            return np.concatenate(result)
        
        return np.mean(word_embeddings, axis=0)
    
    def _get_word_embedding(self, word: str) -> np.ndarray:
        """
        Get embedding vector for a single word.
        
        Parameters
        ----------
        word : str
            SAX word
            
        Returns
        -------
        numpy.ndarray
            Embedding vector
        """
        if self.word2vec_ is not None and word in self.word2vec_.wv:
            return self.word2vec_.wv[word]
        else:
            return np.zeros(self.embedding_dim)
    
    def _sequence_to_embedding(self, word_sequence: List[str]) -> np.ndarray:
        """
        Convert a word sequence to an aggregated embedding.
        
        Parameters
        ----------
        word_sequence : list of str
            SAX word sequence
            
        Returns
        -------
        numpy.ndarray
            Aggregated embedding vector
        """
        word_embeddings = np.array([
            self._get_word_embedding(word) for word in word_sequence
        ])
        return self._aggregate_embeddings(word_embeddings)
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'SAFE':
        """
        Fit the SAFE preprocessor on training data.
        
        This method:
        1. Converts all time series to SAX word sequences
        2. Builds a vocabulary of unique words
        3. Trains Word2Vec embeddings on the word sequences
        
        Parameters
        ----------
        X : numpy.ndarray
            Training time series data of shape (n_samples, n_timesteps)
        y : numpy.ndarray, optional
            Labels (not used, for sklearn compatibility)
            
        Returns
        -------
        self
            Fitted SAFE instance
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        self._log(f"Fitting SAFE on {len(X)} time series...")
        self._log(f"  - Using Simple SAX (NO PAA)")
        self._log(f"  - Word length: {self.word_length}")
        self._log(f"  - Alphabet size: {self.alphabet_size} ({self.alphabet_})")
        self._log(f"  - Stride: {self.stride}")
        self._log(f"  - Numerosity reduction: {self.numerosity_reduction}")
        self._log(f"  - Embedding dim: {self.embedding_dim}")
        
        # Dataset summary
        self._log("\n" + "=" * 50)
        self._log("DATASET SUMMARY")
        self._log("=" * 50)
        self._log(f"  X shape: {X.shape}")
        self._log(f"  - Number of samples (examples): {X.shape[0]}")
        self._log(f"  - Number of timesteps (features): {X.shape[1]}")
        if y is not None:
            y_arr = np.array(y)
            self._log(f"  y shape: {y_arr.shape}")
            unique_classes = np.unique(y_arr)
            self._log(f"  - Number of classes: {len(unique_classes)}")
            self._log(f"  - Classes: {unique_classes[:10]}{'...' if len(unique_classes) > 10 else ''}")
        else:
            self._log("  y: Not provided")
        self._log("=" * 50 + "\n")
        
        # Step 1: Convert to SAX sequences
        self._log("\nStep 1: SAX discretization...")
        sequences = self._preprocess_batch(X)
        
        # Build vocabulary
        self.vocabulary_ = set()
        for seq in sequences:
            self.vocabulary_.update(seq)
        
        self.word_to_idx_ = {word: idx for idx, word in enumerate(sorted(self.vocabulary_))}
        self.idx_to_word_ = {idx: word for word, idx in self.word_to_idx_.items()}
        
        avg_seq_len = np.mean([len(seq) for seq in sequences])
        self._log(f"  - Vocabulary size: {len(self.vocabulary_)}")
        self._log(f"  - Avg sequence length: {avg_seq_len:.1f}")
        
        # Step 2: Train Word2Vec
        self._log("\nStep 2: Training word embeddings...")
        
        try:
            from gensim.models import Word2Vec
            
            self.word2vec_ = Word2Vec(
                sentences=sequences,
                vector_size=self.embedding_dim,
                window=self.embedding_window,
                min_count=self.embedding_min_count,
                workers=4,
                epochs=self.embedding_epochs,
                sg=self.embedding_sg,
                seed=self.random_state
            )
            
            self._log(f"  - Embedded {len(self.word2vec_.wv)} words")
            
            # Build embedding matrix
            self.embedding_matrix_ = np.zeros((len(self.vocabulary_), self.embedding_dim))
            for word, idx in self.word_to_idx_.items():
                if word in self.word2vec_.wv:
                    self.embedding_matrix_[idx] = self.word2vec_.wv[word]
                    
        except ImportError:
            raise ImportError(
                "gensim is required for word embeddings. "
                "Install it with: pip install gensim"
            )
        
        self.is_fitted_ = True
        self._log("\nFitting complete!")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform time series to embedding vectors.
        
        Parameters
        ----------
        X : numpy.ndarray
            Time series data of shape (n_samples, n_timesteps)
            
        Returns
        -------
        numpy.ndarray
            Embedding matrix of shape:
            - (n_samples, embedding_dim) for 'mean', 'max', 'sum'
            - (n_samples, embedding_dim * 3) for 'concat_stats'
            - (n_samples, embedding_dim * 7) for 'temporal_pyramid'
        """
        if not self.is_fitted_:
            raise RuntimeError("SAFE must be fitted before transform. Call fit() first.")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Convert to sequences
        sequences = self._preprocess_batch(X)
        
        # Convert to embeddings
        embeddings = []
        for seq in sequences:
            emb = self._sequence_to_embedding(seq)
            embeddings.append(emb)
        
        return np.array(embeddings)
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Parameters
        ----------
        X : numpy.ndarray
            Time series data of shape (n_samples, n_timesteps)
        y : numpy.ndarray, optional
            Labels (not used)
            
        Returns
        -------
        numpy.ndarray
            Embedding matrix
        """
        self.fit(X, y)
        return self.transform(X)
    
    def get_sax_sequences(self, X: np.ndarray) -> List[List[str]]:
        """
        Get raw SAX word sequences without embedding.
        
        Useful for inspection and debugging.
        
        Parameters
        ----------
        X : numpy.ndarray
            Time series data
            
        Returns
        -------
        list of lists
            SAX word sequences
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._preprocess_batch(X)
    
    def get_word_embedding(self, word: str) -> np.ndarray:
        """
        Get embedding for a specific SAX word.
        
        Parameters
        ----------
        word : str
            SAX word
            
        Returns
        -------
        numpy.ndarray
            Embedding vector
        """
        if not self.is_fitted_:
            raise RuntimeError("SAFE must be fitted first.")
        return self._get_word_embedding(word)
    
    def get_similar_words(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        """
        Find most similar SAX words based on embeddings.
        
        Parameters
        ----------
        word : str
            Query word
        topn : int
            Number of similar words to return
            
        Returns
        -------
        list of tuples
            (word, similarity_score) pairs
        """
        if not self.is_fitted_:
            raise RuntimeError("SAFE must be fitted first.")
        
        if self.word2vec_ is not None and word in self.word2vec_.wv:
            return self.word2vec_.wv.most_similar(word, topn=topn)
        return []
    
    def get_output_dim(self) -> int:
        """
        Get the output embedding dimension.
        
        Returns
        -------
        int
            Output dimension based on aggregation method
        """
        if self.aggregation == 'concat_stats':
            return self.embedding_dim * 3
        elif self.aggregation == 'temporal_pyramid':
            return self.embedding_dim * 7
        else:
            return self.embedding_dim
    
    def get_vocabulary_size(self) -> int:
        """
        Get the vocabulary size.
        
        Returns
        -------
        int
            Number of unique SAX words
        """
        return len(self.vocabulary_)
    
    def get_params(self) -> dict:
        """
        Get all parameters.
        
        Returns
        -------
        dict
            Parameter dictionary
        """
        return {
            'window_size': self.window_size,
            'paa_size': self.paa_size,
            'alphabet_size': self.alphabet_size,
            'nr_strategy': self.nr_strategy,
            'z_threshold': self.z_threshold,
            'segmentation': self.segmentation,
            'ngram_n': self.ngram_n,
            'embedding_dim': self.embedding_dim,
            'embedding_window': self.embedding_window,
            'embedding_epochs': self.embedding_epochs,
            'embedding_min_count': self.embedding_min_count,
            'embedding_sg': self.embedding_sg,
            'aggregation': self.aggregation,
            'random_state': self.random_state,
        }
    
    def save(self, filepath: str):
        """
        Save the fitted SAFE model.
        
        Parameters
        ----------
        filepath : str
            Base path for saving (will create .pkl and .w2v files)
        """
        import pickle
        
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted model.")
        
        # Save Word2Vec model separately
        self.word2vec_.save(filepath + '.w2v')
        
        # Save other components
        model_data = {
            'params': self.get_params(),
            'vocabulary': self.vocabulary_,
            'word_to_idx': self.word_to_idx_,
            'idx_to_word': self.idx_to_word_,
            'embedding_matrix': self.embedding_matrix_,
        }
        
        with open(filepath + '.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        self._log(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> 'SAFE':
        """
        Load a saved SAFE model.
        
        Parameters
        ----------
        filepath : str
            Base path for loading
            
        Returns
        -------
        self
            Loaded SAFE instance
        """
        import pickle
        from gensim.models import Word2Vec
        
        # Load Word2Vec
        self.word2vec_ = Word2Vec.load(filepath + '.w2v')
        
        # Load other components
        with open(filepath + '.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        # Restore parameters
        for key, value in model_data['params'].items():
            setattr(self, key, value)
        
        self.vocabulary_ = model_data['vocabulary']
        self.word_to_idx_ = model_data['word_to_idx']
        self.idx_to_word_ = model_data['idx_to_word']
        self.embedding_matrix_ = model_data['embedding_matrix']
        self.is_fitted_ = True
        
        self._log(f"Model loaded from {filepath}")
        return self
    
    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted_ else "not fitted"
        return (
            f"SAFE(window_size={self.window_size}, paa_size={self.paa_size}, "
            f"alphabet_size={self.alphabet_size}, embedding_dim={self.embedding_dim}, "
            f"aggregation='{self.aggregation}') [{status}]"
        )


# =============================================================================
# Convenience Functions
# =============================================================================

def create_safe_embeddings(
    X_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    window_size: int = 30,
    paa_size: int = 6,
    alphabet_size: int = 4,
    embedding_dim: int = 50,
    aggregation: str = 'mean',
    verbose: bool = True
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, 'SAFE']]:
    """
    Convenience function to create SAFE embeddings in one call.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training time series data
    X_test : numpy.ndarray, optional
        Test time series data
    window_size : int
        SAX window size
    paa_size : int
        PAA segments
    alphabet_size : int
        SAX alphabet size
    embedding_dim : int
        Word embedding dimension
    aggregation : str
        Embedding aggregation method
    verbose : bool
        Print progress
        
    Returns
    -------
    If X_test is None:
        train_embeddings : numpy.ndarray
    If X_test is provided:
        tuple of (train_embeddings, test_embeddings, safe_instance)
        
    Examples
    --------
    >>> # Quick one-liner
    >>> train_emb, test_emb, safe = create_safe_embeddings(X_train, X_test)
    >>> 
    >>> # Use with any classifier
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> clf = RandomForestClassifier()
    >>> clf.fit(train_emb, y_train)
    >>> accuracy = clf.score(test_emb, y_test)
    """
    safe = SAFE(
        window_size=window_size,
        paa_size=paa_size,
        alphabet_size=alphabet_size,
        embedding_dim=embedding_dim,
        aggregation=aggregation,
        verbose=verbose
    )
    
    train_embeddings = safe.fit_transform(X_train)
    
    if X_test is not None:
        test_embeddings = safe.transform(X_test)
        return train_embeddings, test_embeddings, safe
    
    return train_embeddings


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SAFE Preprocessing Module - Example Usage")
    print("=" * 60)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    n_timesteps = 150
    
    # Class 0: Sine waves
    X_class0 = np.array([
        np.sin(np.linspace(0, 4*np.pi, n_timesteps) + np.random.randn()*0.1) 
        + np.random.randn(n_timesteps)*0.1
        for _ in range(n_samples // 2)
    ])
    
    # Class 1: Square waves
    X_class1 = np.array([
        np.sign(np.sin(np.linspace(0, 4*np.pi, n_timesteps) + np.random.randn()*0.1))
        + np.random.randn(n_timesteps)*0.1
        for _ in range(n_samples // 2)
    ])
    
    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData shape: {X.shape}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Method 1: Using SAFE class directly
    print("\n" + "=" * 60)
    print("Method 1: Using SAFE class")
    print("=" * 60)
    
    safe = SAFE(
        window_size=25,
        paa_size=5,
        alphabet_size=4,
        embedding_dim=30,
        aggregation='mean',
        verbose=True
    )
    
    # Fit and transform
    X_train_emb = safe.fit_transform(X_train)
    X_test_emb = safe.transform(X_test)
    
    print(f"\nEmbedding shapes:")
    print(f"  Train: {X_train_emb.shape}")
    print(f"  Test: {X_test_emb.shape}")
    print(f"  Output dimension: {safe.get_output_dim()}")
    
    # Use with sklearn classifier
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score
    
    clf = SVC(kernel='rbf')
    clf.fit(X_train_emb, y_train)
    y_pred = clf.predict(X_test_emb)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nSVM Accuracy: {accuracy:.4f}")
    
    # Method 2: Using convenience function
    print("\n" + "=" * 60)
    print("Method 2: Using convenience function")
    print("=" * 60)
    
    train_emb, test_emb, safe2 = create_safe_embeddings(
        X_train, X_test,
        window_size=25,
        paa_size=5,
        alphabet_size=4,
        embedding_dim=30,
        verbose=False
    )
    
    print(f"Train embeddings: {train_emb.shape}")
    print(f"Test embeddings: {test_emb.shape}")
    
    # Try different classifiers
    print("\n" + "=" * 60)
    print("Testing with different classifiers")
    print("=" * 60)
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    
    classifiers = [
        ('SVM', SVC(kernel='rbf')),
        ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('KNN', KNeighborsClassifier(n_neighbors=5)),
        ('Logistic Regression', LogisticRegression(max_iter=1000)),
    ]
    
    for name, clf in classifiers:
        clf.fit(train_emb, y_train)
        acc = clf.score(test_emb, y_test)
        print(f"  {name}: {acc:.4f}")
    
    # Inspect SAX sequences
    print("\n" + "=" * 60)
    print("Inspecting SAX sequences")
    print("=" * 60)
    
    sequences = safe.get_sax_sequences(X_test[:3])
    for i, seq in enumerate(sequences):
        print(f"  Sample {i}: {seq[:10]}... (length: {len(seq)})")
    
    print(f"\nVocabulary size: {safe.get_vocabulary_size()}")
    print(f"Sample words: {list(safe.vocabulary_)[:10]}")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)

