import numpy as np
import string
import logging
from typing import Optional
from saxpy.znorm import znorm
from saxpy.alphabet import cuts_for_asize
from gensim.models import Word2Vec


class SafeTransformer:

    def __init__(self, word_length=6, alphabet_size=4, 
                                        embedding_dim=50, 
                                        embedding_epochs=100, 
                                        force_squeare_dimension=False,
                                        verbose=True):
        self.word_length = word_length
        self.alphabet_size = alphabet_size
        self.embedding_dim = embedding_dim
        self.embedding_epochs = embedding_epochs
        self.force_squeare_dimension = force_squeare_dimension
        self.verbose = verbose
        self.model = None  # Word2Vec model (saved for transform)

    def _log(self, msg):
        if self.verbose:
            print(msg)


    def _znormalize(self, data):
        return znorm(data)

    def _fit_normalize(self, data):
        """Normalize data to 0-1 range."""
        self.normalize_min_val = data.min()
        self.normalize_max_val = data.max()

    def _normalize(self, data):
        if self.normalize_max_val - self.normalize_min_val > 0:
            return (data - self.normalize_min_val) / (self.normalize_max_val - self.normalize_min_val)
        return data

    def fit(self, X: np.ndarray, retrain_embedding=True):
        """Fit the transformer and return embeddings."""
        X = np.array(X)
        
        self._log("\n" + "=" * 50)
        self._log("DATASET SUMMARY")
        self._log("=" * 50)
        self._log(f"  X shape: {X.shape}")
        self._log(f"  - Number of samples: {X.shape[0]}")
        self._log(f"  - Number of timesteps: {X.shape[1]}")
        self._log("=" * 50)

        all_word_sequences = []
        for i, series in enumerate(X):
            # Part 1: normalization
            normalized = self._znormalize(series)

            # Part 2: symbolization
            symbol_string = self._series_to_symbols(normalized)

            # Part 3: word extraction
            words = self._extract_words(symbol_string)
            all_word_sequences.append(words)
        print("all_word_sequences shape: ", np.array(all_word_sequences).shape)
        if self.force_squeare_dimension:
            self.embedding_dim = np.array(all_word_sequences).shape[1]
        # Part 4: word embedding
        embeddings = self._word_embeddings(all_word_sequences, retrain_embedding)

        return embeddings


    def _series_to_symbols(self, series):
        """Convert series to symbol string."""
        alphabet = string.ascii_lowercase[:self.alphabet_size]
        breakpoints = cuts_for_asize(self.alphabet_size)

        symbols = []
        for v in series:
            for i, bp in enumerate(breakpoints):
                if v < bp:
                    symbols.append(alphabet[i-1])
                    break
            else:
                symbols.append(alphabet[-1])
        return ''.join(symbols)

    def _extract_words(self, symbol_string):
        """Extract words from symbol string (non-overlapping windows)."""
        words = []
        for i in range(0, len(symbol_string) - self.word_length + 1, self.word_length):
            word = symbol_string[i:i + self.word_length]
            words.append(word)
        return words

    def _word_embeddings(self, all_word_sequences, retrain_embedding=True):
        """Train Word2Vec and return word-level embeddings."""
        
        vocab_size = len(set(w for seq in all_word_sequences for w in seq))
        self._log(f"\nTraining Word2Vec: {vocab_size} words, {self.embedding_epochs} epochs...")
        
        if not self.verbose:
            logging.getLogger('gensim').setLevel(logging.WARNING)
        if retrain_embedding:
            self.model = Word2Vec(
                sentences=all_word_sequences,
                vector_size=self.embedding_dim,
                window=5,
                min_count=1,
                epochs=self.embedding_epochs,
                sg=1,
                seed=42
            )

        # Build 3D tensor: (sequences, words, embedding_dim)
        embedded_sequences = []

        for words in all_word_sequences:
            seq_embeddings = []
            for w in words:
                if w in self.model.wv:
                    seq_embeddings.append(self.model.wv[w])
                else:
                    seq_embeddings.append(np.zeros(self.embedding_dim))
            embedded_sequences.append(seq_embeddings)
        result = np.array(embedded_sequences)
        if retrain_embedding:
            self._fit_normalize(result)
        return self._normalize(result)

    def fit_on_train_and_test(self, X_train: np.ndarray, X_test: np.ndarray):
        train_test_merged = np.concatenate([X_train, X_test], axis=0)
        self.fit(train_test_merged)

    def transform(self, X: np.ndarray):
        return self.fit(X, retrain_embedding=False)

    def transform_with_word_augmentation(self, X: np.ndarray, Y: np.ndarray):
        """Augment by shifting sequences to balance classes."""
        X, Y = np.array(X), np.array(Y)
        unique, counts = np.unique(Y, return_counts=True)
        max_count = counts.max()
        
        X_aug, Y_aug = list(X), list(Y)
        for cls, count in zip(unique, counts):
            for _ in range(max_count - count):
                seq = X[np.random.choice(np.where(Y == cls)[0])].copy()
                C = np.clip(int(np.random.normal(self.word_length / 2, self.word_length / 4)), 1, self.word_length - 1)
                X_aug.append(np.concatenate([seq[C:], np.full(C, seq[-1])]))
                Y_aug.append(cls)
        
        self._log(f"Augmented: {len(X)} → {len(X_aug)} samples")
        return self.transform(np.array(X_aug)), np.array(Y_aug)