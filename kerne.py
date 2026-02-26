"""
Time Series Classification using SAFE (SAX + Bag-of-Words) and GrowingNN

Pipeline:
1. Load and z-normalize UCR/UEA time series
2. PAA (Piecewise Aggregate Approximation)
3. SAX discretization on PAA segments
4. Sliding-window word extraction
5. Bag-of-words frequency vectors (SAFE representation)
6. GrowingNN training and evaluation

Author: rewritten for SAFE + GrowingNN only
"""

# ===================== Imports =====================

import logging
import os
from typing import List, Dict, Tuple

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sktime.datasets import load_UCR_UEA_dataset

import sys
sys.path.append(r"D:/repos/growingnn")
import growingnn as gnn
# Third-party imports - Deep Learning
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

# ===================== Config =====================

class Config:
    """Configuration class to hold all hyperparameters and settings."""

    class SAX:
        """SAX/SAFE transformation settings."""
        # Number of discrete symbols in SAX alphabet
        ALPHABET_SIZE = 8
        # Length of each "word" over SAX symbols
        WORD_LENGTH = 4
        # Number of PAA segments (None → derived from series length)
        PAA_SEGMENTS = None  # or set e.g. 16

    class GrowingNN:
        """GrowingNN specific settings."""
        EPOCHS = 20
        GENERATIONS = 5
        HIDDEN_UNITS_FACTOR = 1.0  # hidden_size = HIDDEN_UNITS_FACTOR * input_size
        BATCH_SIZE = 12
        SIMULATION_TIME = 60
        SIMULATION_EPOCHS = 20
        SIMULATION_SET_SIZE = 20
        LEARNING_RATE = 0.03
        LR_DECAY = 0.8
        SIMULATION_ALG = "montecarlo"           # 'montecarlo', 'greedy', 'random'
        SIMULATION_SCHEDULER_TYPE = "progress_check"  # 'progress_check', 'constant'
        OPTIMIZER = "adam"                       # 'sgd' or 'adam'
        OPTIMIZATION_FACTOR = 0.5               # weight_countW factor in Simulation_score
        STOPPER_TARGET_ACCURACY = 0.95          # target accuracy for AccuracyStopper

    class Training:
        """General training settings."""
        VALIDATION_SPLIT = 0.2
        RANDOM_SEED = 42


# ===================== Logging helpers =====================

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")


def log_stage(stage_title: str) -> None:
    logging.info("\n" + "=" * 80)
    logging.info("---- %s ----", stage_title)
    logging.info("=" * 80)


# ===================== Step 1: Load & Normalize =====================

def load_and_normalize_time_series(
    dataset_name: str,
    split: str = "train"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load UCR/UEA dataset and perform z-normalization per time series.

    Returns:
        X_norm: (n_samples, n_timepoints)
        y: labels
    """
    log_stage(f"Loading and Normalizing Data (Dataset: {dataset_name}, Split: {split})")
    X, y = load_UCR_UEA_dataset(name=dataset_name, split=split, return_X_y=True)

    # Extract the single column of time series from the DataFrame
    ts = X.iloc[:, 0].tolist()
    X_norm = []
    for series in ts:
        series = np.array(series, dtype=float).ravel()
        mu = np.mean(series)
        sigma = np.std(series)
        if sigma == 0:
            normalized = series - mu
        else:
            normalized = (series - mu) / sigma
        #X_norm.append(normalized)
        X_norm.append(series)

    X_norm = np.array(X_norm)
    logging.info("Normalized %d time series, each of length %d", X_norm.shape[0], X_norm.shape[1])
    return X_norm, np.array(y)


# ===================== SAFE: SAX + PAA + Words =====================

class SAXTransformer:
    """
    SAFE-style SAX transformer:
    - PAA reduction (optional, via paa_segments)
    - SAX discretization using N(0,1) breakpoints
    - Sliding window words over SAX symbol sequences
    """

    def __init__(self, alphabet_size: int = Config.SAX.ALPHABET_SIZE):
        self.alphabet_size = alphabet_size
        self.breakpoints = self._compute_breakpoints()

    def _compute_breakpoints(self) -> np.ndarray:
        """Compute SAX breakpoints using N(0,1)."""
        # alphabet_size symbols → alphabet_size - 1 breakpoints
        return norm.ppf(np.linspace(0, 1, self.alphabet_size + 1)[1:-1])

    def _paa(self, data: np.ndarray, paa_segments: int) -> np.ndarray:
        """
        Piecewise Aggregate Approximation (PAA).

        Args:
            data: (n_samples, n_timepoints)
            paa_segments: number of segments

        Returns:
            (n_samples, paa_segments)
        """
        n_samples, length = data.shape
        paa = np.zeros((n_samples, paa_segments), dtype=float)

        # Use proportional indexing to avoid leftover tail issues
        for seg in range(paa_segments):
            start = int(np.floor(seg * length / paa_segments))
            end = int(np.floor((seg + 1) * length / paa_segments))
            if end <= start:
                end = min(length, start + 1)
            paa[:, seg] = data[:, start:end].mean(axis=1)

        return paa

    def transform(self, data: np.ndarray, paa_segments: int | None = None) -> np.ndarray:
        """
        Transform normalized time series into SAX symbols using PAA.

        Args:
            data: (n_samples, n_timepoints)
            paa_segments: optional number of PAA segments.
                - If None: derived from Config.SAX.PAA_SEGMENTS or word length.

        Returns:
            data_sax: (n_samples, n_segments) integer symbols in [0, alphabet_size)
        """
        log_stage(f"SAX + PAA Discretization (Alphabet Size: {self.alphabet_size})")
        n_samples, length = data.shape

        # Decide PAA segments
        if paa_segments is None:
            if Config.SAX.PAA_SEGMENTS is not None:
                paa_segments = Config.SAX.PAA_SEGMENTS
            else:
                # Heuristic: series_length / word_length
                paa_segments = max(1, length // Config.SAX.WORD_LENGTH)

        logging.info(f"Using {paa_segments} PAA segments for series length {length}")

        # 1) PAA
        paa = self._paa(data, paa_segments)  # (n_samples, paa_segments)

        # 2) SAX discretization on PAA values
        data_sax = np.searchsorted(self.breakpoints, paa).astype(int)
        logging.info("SAX transformation complete. Shape: %s", data_sax.shape)
        return data_sax

    def extract_words(
        self,
        data_sax: np.ndarray,
        word_length: int = Config.SAX.WORD_LENGTH,
        sliding: bool = True
    ) -> List[str]:
        """
        Extract SAFE-style words from SAX symbol sequences.

        Args:
            data_sax: (n_samples, n_segments) integer symbols
            word_length: number of symbols per word
            sliding: if True → sliding window (SAFE style),
                     if False → non-overlapping chunks

        Returns:
            List of documents, each is a space-separated string of words.
        """
        log_stage(f"Extracting Words (Length: {word_length}, sliding={sliding})")
        documents: List[str] = []

        for series in data_sax:
            # Convert symbols to letters (0 -> 'a', 1 -> 'b', etc.)
            symbols = [chr(97 + int(s)) for s in series]
            series_str = ''.join(symbols)

            words: List[str] = []
            if sliding:
                # SAFE-style: sliding window
                for i in range(0, len(series_str) - word_length + 1):
                    words.append(series_str[i:i + word_length])
            else:
                # legacy chunking (not recommended)
                for i in range(0, len(series_str), word_length):
                    w = series_str[i:i + word_length]
                    if len(w) == word_length:
                        words.append(w)

            documents.append(' '.join(words))

        logging.info("Extracted words for %d documents", len(documents))
        return documents


# ===================== SAFE: Bag-of-Words Representation =====================

def documents_to_safe_matrix(
    documents: List[str]
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Convert SAFE documents into bag-of-words frequency vectors.

    Args:
        documents: list of "word1 word2 ..." strings

    Returns:
        X: (n_samples, n_features) float32 SAFE matrix
        vocab_index: dict word -> column index
    """
    log_stage("Building SAFE Bag-of-Words Matrix")

    # Build vocabulary
    vocab_set = set()
    for doc in documents:
        vocab_set.update(doc.split())

    vocab = sorted(vocab_set)
    vocab_index = {w: i for i, w in enumerate(vocab)}
    logging.info("SAFE vocabulary size: %d", len(vocab))

    n_samples = len(documents)
    n_features = len(vocab)
    X = np.zeros((n_samples, n_features), dtype=np.float32)

    for i, doc in enumerate(documents):
        if not doc:
            continue
        for word in doc.split():
            idx = vocab_index[word]
            X[i, idx] += 1.0   # frequency; you could also use binary = 1.0

    logging.info("SAFE feature matrix shape: %s", X.shape)
    return X, vocab_index


# ===================== GrowingNN Wrapper =====================

def train_growingnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    labels: List[int],
    input_size: int,
    hidden_size: int,
    output_size: int,
    input_shape: tuple,
    kernel_size: int,
    epochs: int = Config.GrowingNN.EPOCHS,
    generations: int = Config.GrowingNN.GENERATIONS,
    model_name: str = "growingnn_model",
    batch_size: int = Config.GrowingNN.BATCH_SIZE,
    simulation_set_size: int = Config.GrowingNN.SIMULATION_SET_SIZE,
    simulation_alg: str = Config.GrowingNN.SIMULATION_ALG,
    optimizer: str = Config.GrowingNN.OPTIMIZER,
    simulation_time: int = Config.GrowingNN.SIMULATION_TIME,
    simulation_epochs: int = Config.GrowingNN.SIMULATION_EPOCHS,
    simulation_scheduler_type: str = Config.GrowingNN.SIMULATION_SCHEDULER_TYPE,
    optimization_factor: float = Config.GrowingNN.OPTIMIZATION_FACTOR,
    stopper_factor: float = Config.GrowingNN.STOPPER_TARGET_ACCURACY,
    learning_rate: float = Config.GrowingNN.LEARNING_RATE,
    activation_fun_name = 'Sigmoid'
) -> Dict[str, float]:
    """
    Train a GrowingNN model on SAFE vectors.

    NOTE: GrowingNN expects input shape (features, samples),
    so we transpose the SAFE matrix before passing it.
    """
    logging.info("Training GrowingNN with SAFE representation")
    logging.info(f"Original x_train shape (samples, features): {x_train.shape}")
    logging.info(f"Original x_val shape (samples, features): {x_val.shape}")

    # Ensure proper dtypes
    x_train = x_train.astype(np.float32)
    x_val = x_val.astype(np.float32)
    y_train = y_train.astype(int)
    y_val = y_val.astype(int)

    # GrowingNN expects (features, samples)
    #Possible bug in GrowingNN
    if input_shape is None:
        x_train_gnn = x_train.T   # (features, samples)
        x_val_gnn = x_val.T       # (features, samples)
    else:
        x_train_gnn = x_train   # (features, samples)
        x_val_gnn = x_val       # (features, samples)


    logging.info(f"Transposed x_train for GrowingNN: {x_train_gnn.shape}")
    logging.info(f"Transposed x_val for GrowingNN: {x_val_gnn.shape}")

    # Map simulation algorithm string to growingnn algorithm
    simulation_alg_map = {
        "montecarlo": gnn.montecarlo_alg,
        "greedy": gnn.greedy_alg,
        "random": gnn.random_alg,
    }
    simulation_alg_obj = simulation_alg_map.get(simulation_alg.lower(), gnn.montecarlo_alg)

    # Map simulation scheduler type string to growingnn scheduler type
    scheduler_type_map = {
        "progress_check": gnn.SimulationScheduler.PROGRESS_CHECK,
        "constant": gnn.SimulationScheduler.CONSTANT,
    }
    scheduler_type = scheduler_type_map.get(
        simulation_scheduler_type.lower(),
        gnn.SimulationScheduler.PROGRESS_CHECK,
    )

    # Optimizer
    if optimizer.lower() == "adam":
        optimizer_obj = gnn.AdamOptimizer()
    else:
        optimizer_obj = gnn.SGDOptimizer()

    logging.info(f"Using optimizer: {optimizer}")
    logging.info(f"Using simulation algorithm: {simulation_alg}")
    logging.info(f"Simulation time: {simulation_time}, epochs: {simulation_epochs}")
    logging.info(f"Simulation scheduler type: {simulation_scheduler_type}")
    logging.info(f"Optimization factor (Simulation_score weight_countW): {optimization_factor}")
    logging.info(f"AccuracyStopper target: {stopper_factor}")

    os.makedirs("./model_output/", exist_ok=True)

    try:
        trained_model = gnn.trainer.train(
            path="./model_output/",
            x_train=x_train_gnn,
            y_train=y_train,
            x_test=x_val_gnn,
            y_test=y_val,
            labels=list(range(output_size)),
            input_size=x_train_gnn.shape[0],
            hidden_size=hidden_size,
            output_size=output_size,
            model_name=model_name,
            epochs=epochs,
            generations=generations,
            input_shape=input_shape,
            kernel_size=kernel_size,
            deepth=2,
            batch_size=batch_size,
            simulation_set_size=simulation_set_size,
            simulation_alg=simulation_alg_obj,
            sim_set_generator=gnn.create_simulation_set_SAMLE,
            simulation_scheduler=gnn.SimulationScheduler(
                scheduler_type,
                simulation_time=simulation_time,
                simulation_epochs=simulation_epochs,
            ),
            lr_scheduler=gnn.LearningRateScheduler(
                gnn.LearningRateScheduler.PROGRESIVE,
                Config.GrowingNN.LEARNING_RATE,
                Config.GrowingNN.LR_DECAY,
            ),
            loss_function=gnn.Loss.multiclass_cross_entropy,
            optimizer=optimizer_obj,
            input_paths=1,
            simulation_score=gnn.Simulation_score(
                weight_countW=optimization_factor
            ),
            stopper=gnn.AccuracyStopper(target_accuracy=stopper_factor),
            activation_fun=gnn.Activations.getByName(activation_fun_name)
        )

        logging.info("GrowingNN model training complete")

        # Evaluate the model on validation SAFE vectors
        accuracy_test = trained_model.evaluate(x_val_gnn, y_val)
        accuracy_train = trained_model.evaluate(x_train_gnn, y_train)
        params = trained_model.get_parametr_count()
        logging.info(f"GrowingNN Validation Accuracy: {accuracy_test:.4f} Train Accuracy: {accuracy_train:.4f}")

        return {"accuracy_test": float(accuracy_test), "accuracy_train": float(accuracy_train), "params": float(params)}

    except Exception as e:
        logging.error(f"GrowingNN training failed: {str(e)}")
        raise


# ===================== High-Level API =====================

def train_time_series_classifier(
    dataset_name: str = "ArrowHead",
    word_length: int = Config.SAX.WORD_LENGTH,
    alphabet_size: int = Config.SAX.ALPHABET_SIZE,
    epochs: int = Config.GrowingNN.EPOCHS,
    generations: int = Config.GrowingNN.GENERATIONS,
) -> Dict[str, float]:
    """
    High-level SAFE + GrowingNN training for a single UCR dataset.

    Steps:
        1. Load & normalize train/test
        2. Concatenate into a corpus
        3. SAFE (PAA + SAX + sliding words)
        4. SAFE bag-of-words vectors
        5. Train/val split
        6. GrowingNN training
    """
    log_stage(f"Training SAFE + GrowingNN classifier on {dataset_name}")

    # 1) Load and normalize
    X_train_raw, y_train = load_and_normalize_time_series(dataset_name, split="train")
    X_test_raw, y_test = load_and_normalize_time_series(dataset_name, split="test")

    X_all = np.concatenate([X_train_raw, X_test_raw], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)

    logging.info(f"Combined dataset shape: {X_all.shape}")

    # 2) SAFE: SAX + PAA + words
    paa_segments = max(1, X_train_raw.shape[1] // word_length)
    sax = SAXTransformer(alphabet_size=alphabet_size)
    data_sax = sax.transform(X_all, paa_segments=paa_segments)
    documents = sax.extract_words(data_sax, word_length=word_length, sliding=True)

    # 3) SAFE bag-of-words matrix
    X_safe, vocab_index = documents_to_safe_matrix(documents)

    # 4) Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_all)
    num_classes = len(np.unique(y_encoded))

    # 5) Train/validation split
    x_train, x_val, y_train_enc, y_val_enc = train_test_split(
        X_safe,
        y_encoded,
        test_size=Config.Training.VALIDATION_SPLIT,
        random_state=Config.Training.RANDOM_SEED,
        stratify=y_encoded,
    )

    logging.info(f"Training SAFE matrix shape: {x_train.shape}")
    logging.info(f"Validation SAFE matrix shape: {x_val.shape}")

    # 6) GrowingNN parameters
    input_size = x_train.shape[1]
    hidden_size = max(
        1, int(Config.GrowingNN.HIDDEN_UNITS_FACTOR * input_size)
    )
    output_size = num_classes

    logging.info("GrowingNN dimensions:")
    logging.info(f"- Input size:  {input_size}")
    logging.info(f"- Hidden size: {hidden_size}")
    logging.info(f"- Output size: {output_size}")

    result = train_growingnn(
        x_train=x_train,
        y_train=y_train_enc,
        x_val=x_val,
        y_val=y_val_enc,
        labels=list(range(output_size)),
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        epochs=epochs,
        generations=generations,
        model_name=f"growingnn_SAFE_{dataset_name}",
    )

    return result

def one_hot(Y, Y_max = 0):
    #This is used to og around the bug in growigNN
    Y_max = int(max(Y_max, Y.max() + 1))
    one_hot_Y = np.zeros((Y.size, Y_max))
    one_hot_Y[np.arange(Y.size), Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y
# ===================== Script entrypoint =====================

if __name__ == "__main__":
    try:
        dataset = "ArrowHead"  # change to any UCR dataset name
        metrics = train_time_series_classifier(dataset_name=dataset)
        print(f"\n=== SAFE + GrowingNN results for {dataset} ===")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Params:   {metrics['params']:.0f}")
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
