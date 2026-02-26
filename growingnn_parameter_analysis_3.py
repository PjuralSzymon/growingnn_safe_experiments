import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from datetime import datetime, timedelta
import kerne
from sklearn.model_selection import train_test_split  # kept if needed elsewhere
import traceback
import time
import seaborn as sns
from scipy.stats import norm
from typing import Optional, Dict, Any

from visualization_utils import (
    generate_real_time_visualizations,
    generate_visualizations,
    print_current_best_configs
)

# ===== EXPERIMENT MODE CONTROL =====
# Set to None for new experiment, or provide folder path to continue from previous run
# Example: "growingnn_analysis/exp_20240315_123456"
# CONTINUE_FROM = "growingnn_analysis\\exp_20250525_123658"
CONTINUE_FROM = None

# ===================================

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define datasets for experiments (using a subset for faster analysis)
DATASETS = [
    # 'Coffee',         # 2 classes, 56 samples, shape: (56, 286)
    # 'Beef',           # 5 classes, 60 samples, shape: (60, 470)
    # 'OliveOil',       # 4 classes, 60 samples, shape: (60, 570)
    # 'ECG200',         # 2 classes, 200 samples, shape: (200, 96)
    # 'GunPoint',       # 2 classes, 200 samples, shape: (200, 150)
    # 'Lightning2',     # 2 classes, 121 samples, shape: (121, 637)
    # 'ArrowHead',      # 3 classes, 211 samples, shape: (211, 251)
    # 'SonyAIBORobotSurface1',
    # 'SonyAIBORobotSurface2',
    'Adiac',
    'ECGFiveDays',
    'ItalyPowerDemand',
    'TwoLeadECG',
    'MoteStrain',
    'SwedishLeaf',
    # 'ElectricDevices'
]

ALPHABET_SIZE_PER_DATASET = {
    'Coffee': 4,
    'Beef': 20,
    'OliveOil': 16,
    'ECG200': 20,
    'GunPoint': 4,
    'Lightning2': 12,
    'ArrowHead': 8,
    'SonyAIBORobotSurface1': 16,
    'SonyAIBORobotSurface2': 4,
    'Adiac': 4,
    'ECGFiveDays': 20,
    'ItalyPowerDemand': 4,
    'TwoLeadECG': 4,
    'MoteStrain': 20,
    'SwedishLeaf': 4,
}

WORD_LENGTH_PER_DATASET = {
    'Coffee': 2,
    'Beef': 12,
    'OliveOil': 2,
    'ECG200': 6,
    'GunPoint': 2,
    'Lightning2': 2,
    'ArrowHead': 8,
    'SonyAIBORobotSurface1': 4,
    'SonyAIBORobotSurface2': 2,
    'Adiac': 4,
    'ECGFiveDays': 2,
    'ItalyPowerDemand': 4,
    'TwoLeadECG': 2,
    'MoteStrain': 2,
    'SwedishLeaf': 2,
}

BATCH_SIZE_PER_DATASET = {
    'Coffee': 4,
    'Beef': 8,
    'OliveOil': 4,
    'ECG200': 32,
    'GunPoint': 8,
    'Lightning2': 32,
    'ArrowHead': 4,
    'SonyAIBORobotSurface1': 16,
    'SonyAIBORobotSurface2': 4,
    'Adiac': 16,
    'ECGFiveDays': 4,
    'ItalyPowerDemand': 16,
    'TwoLeadECG': 4,
    'MoteStrain': 32,
    'SwedishLeaf': 16,
}

# Define parameter ranges to explore
PARAMETER_GRID = {
    'epochs': [100],
    'generations': [5, 10, 15],
    'hidden_size': [64],
    'batch_size': ['X'],  # 'X' => use BATCH_SIZE_PER_DATASET[dataset]
    'simulation_set_size': [100],
    'simulation_time': [60],
    'simulation_epochs': [10],
    'simulation_scheduler_type': ['progress_check'],
    'SAFE_word_length': ['X'],       # 'X' => WORD_LENGTH_PER_DATASET[dataset]
    'SAFE_ALPHABET_SIZE': ['X'],     # 'X' => ALPHABET_SIZE_PER_DATASET[dataset]
    'optimization_factor': [0.0, 0.5, 1.0, 2.0],
}

PARAMETER_GRID_TEST = {
    'epochs': [1, 2],
    'generations': [1],
    'hidden_size': [3],
    'batch_size': [64],
    'simulation_set_size': [10],
    'simulation_time': [5],
    'simulation_epochs': [1],
    'simulation_scheduler_type': ['constant']
}
PARAMETER_GRID = PARAMETER_GRID


def format_time_remaining(seconds: float) -> str:
    """Format time remaining in a human-readable format."""
    days = seconds // (24 * 3600)
    seconds = seconds % (24 * 3600)
    hours = seconds // 3600
    seconds %= 3600
    minutes = seconds // 60
    seconds %= 60

    parts = []
    if days > 0:
        parts.append(f"{int(days)} day{'s' if days != 1 else ''}")
    if hours > 0:
        parts.append(f"{int(hours)} hour{'s' if hours != 1 else ''}")
    if minutes > 0:
        parts.append(f"{int(minutes)} minute{'s' if minutes != 1 else ''}")
    if seconds > 0 or not parts:
        parts.append(f"{int(seconds)} second{'s' if seconds != 1 else ''}")

    return " ".join(parts)


def load_previous_results(experiment_folder: str) -> Optional[pd.DataFrame]:
    """Load results from a previous experiment."""
    csv_path = os.path.join(experiment_folder, "parameter_analysis_results.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


def is_experiment_completed(previous_results: Optional[pd.DataFrame],
                            dataset: str,
                            params: Dict[str, Any]) -> bool:
    """Check if a specific experiment has already been completed."""
    if previous_results is None or previous_results.empty:
        return False

    dataset_mask = previous_results['dataset'] == dataset
    for param_name, param_value in params.items():
        if param_name in previous_results.columns:
            dataset_mask &= (previous_results[param_name] == param_value)
        else:
            # If the column didn't exist, this exact combination was not run
            return False

    return dataset_mask.any()


# ============== SAFE HELPERS ==============

def paa_transform(data: np.ndarray, paa_segments: int) -> np.ndarray:
    """
    Piecewise Aggregate Approximation (PAA).
    data: (n_samples, length)
    returns: (n_samples, paa_segments)
    """
    n_samples, length = data.shape
    paa = np.zeros((n_samples, paa_segments), dtype=float)
    for seg in range(paa_segments):
        start = int(seg * length / paa_segments)
        end = int((seg + 1) * length / paa_segments)
        if end <= start:
            end = min(length, start + 1)
        paa[:, seg] = data[:, start:end].mean(axis=1)
    return paa


def sax_transform_from_paa(paa_data: np.ndarray, alphabet_size: int) -> np.ndarray:
    """
    SAX discretization applied on PAA output.
    paa_data: (n_samples, paa_segments)
    returns: integer SAX symbols (n_samples, paa_segments)
    """
    breakpoints = norm.ppf(np.linspace(0, 1, alphabet_size + 1)[1:-1])
    sax = np.searchsorted(breakpoints, paa_data).astype(int)
    return sax


def sax_to_sliding_word_docs(sax_data: np.ndarray, word_length: int) -> list[str]:
    """
    Converts SAX sequences to sliding-window word documents.
    sax_data: (n_samples, n_segments)
    returns: list of "word1 word2 ..." per sample.
    """
    documents: list[str] = []
    for seq in sax_data:
        letters = ''.join(chr(97 + int(s)) for s in seq)
        words = [
            letters[i:i + word_length]
            for i in range(len(letters) - word_length + 1)
        ]
        documents.append(' '.join(words))
    return documents


def bow_matrix_from_tokenizer_sequences(seqs: list[list[int]], vocab_size: int) -> np.ndarray:
    """
    Convert sequences of token ids (1..vocab_size) into bag-of-words frequency matrix.
    Returns X: (n_samples, vocab_size)
    """
    X = np.zeros((len(seqs), vocab_size), dtype=np.float32)
    for i, seq in enumerate(seqs):
        for idx in seq:
            if 1 <= idx <= vocab_size:
                X[i, idx - 1] += 1.0
    return X


def run_parameter_analysis():
    """Run parameter analysis for GrowingNN algorithm using SAFE + separate train/test."""
    # Create or use experiment folder based on CONTINUE_FROM
    if CONTINUE_FROM:
        experiment_folder = CONTINUE_FROM
        logging.info(f"Continuing from previous experiment: {experiment_folder}")
        previous_results = load_previous_results(experiment_folder)
        if previous_results is None:
            logging.warning(f"No previous results found in {experiment_folder}, starting new experiment")
            previous_results = pd.DataFrame()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_folder = f"growingnn_analysis/exp_{timestamp}"
        os.makedirs(experiment_folder, exist_ok=True)
        previous_results = pd.DataFrame()
        logging.info(f"Starting new experiment: {experiment_folder}")

    # Create a folder for real-time graphs
    graphs_folder = os.path.join(experiment_folder, "real_time_graphs")
    os.makedirs(graphs_folder, exist_ok=True)

    # Create a common folder for aggregated visualizations
    common_graphs_folder = os.path.join(graphs_folder, "common")
    os.makedirs(common_graphs_folder, exist_ok=True)

    # Store results
    results = previous_results.to_dict('records') if not previous_results.empty else []

    # Generate all parameter combinations
    param_names = list(PARAMETER_GRID.keys())
    param_values = list(PARAMETER_GRID.values())
    param_combinations = list(product(*param_values))

    # Calculate total number of experiments
    total_experiments = len(DATASETS) * len(param_combinations)
    completed_experiments = len(results)
    start_time = time.time()

    # Log experiment setup
    logging.info(f"Starting parameter analysis with {len(DATASETS)} datasets and {len(param_combinations)} parameter combinations")
    logging.info(f"Total experiments to run: {total_experiments}")
    logging.info(f"Already completed: {completed_experiments}")
    logging.info(f"Remaining experiments: {total_experiments - completed_experiments}")
    logging.info(f"Parameter grid: {PARAMETER_GRID}")

    # Create a CSV file to save results incrementally
    csv_path = os.path.join(experiment_folder, "parameter_analysis_results.csv")
    if not os.path.exists(csv_path):
        pd.DataFrame().to_csv(csv_path, index=False)

    # Track best configurations for each dataset
    best_configs = {dataset: {'accuracy': 0.0, 'params': None} for dataset in DATASETS}

    # Update best configs from previous results
    if not previous_results.empty:
        for dataset in DATASETS:
            dataset_results = previous_results[previous_results['dataset'] == dataset]
            if not dataset_results.empty:
                best_idx = dataset_results['accuracy'].idxmax()
                best_configs[dataset]['accuracy'] = dataset_results.loc[best_idx, 'accuracy']
                best_configs[dataset]['params'] = {
                    param: dataset_results.loc[best_idx, param]
                    for param in PARAMETER_GRID.keys()
                    if param in dataset_results.columns
                }

    # Run experiments for each dataset and parameter combination
    for dataset_idx, dataset in enumerate(DATASETS):
        logging.info(f"Analyzing parameters for dataset: {dataset} ({dataset_idx + 1}/{len(DATASETS)})")

        for i, param_values in enumerate(param_combinations):
            params = dict(zip(param_names, param_values))

            # Skip if this experiment was already completed
            if CONTINUE_FROM is not None and not previous_results.empty:
                if is_experiment_completed(previous_results, dataset, params):
                    logging.info(f"Skipping already completed experiment for {dataset} with params {params}")
                    continue

            # Resolve SAFE params for this dataset
            if params['SAFE_ALPHABET_SIZE'] == 'X':
                alphabet_size = ALPHABET_SIZE_PER_DATASET[dataset]
            else:
                alphabet_size = int(params['SAFE_ALPHABET_SIZE'])

            if params['SAFE_word_length'] == 'X':
                word_length = WORD_LENGTH_PER_DATASET[dataset]
            else:
                word_length = int(params['SAFE_word_length'])

            # Resolve batch size
            if params['batch_size'] == 'X':
                batch_size = BATCH_SIZE_PER_DATASET[dataset]
            else:
                batch_size = int(params['batch_size'])

            # Create a folder for this dataset's graphs
            dataset_graphs_folder = os.path.join(graphs_folder, dataset)
            os.makedirs(dataset_graphs_folder, exist_ok=True)

            # Update progress
            completed_experiments += 1
            elapsed_time = time.time() - start_time
            avg_time_per_exp = elapsed_time / max(completed_experiments, 1)
            estimated_remaining = avg_time_per_exp * (total_experiments - completed_experiments)

            progress_percent = (completed_experiments / total_experiments) * 100.0
            dataset_progress_percent = ((i + 1) / len(param_combinations)) * 100.0
            completion_time = datetime.now() + timedelta(seconds=estimated_remaining)

            logging.info(f"Progress: {progress_percent:.2f}% ({completed_experiments}/{total_experiments})")
            logging.info(f"Dataset progress: {dataset_progress_percent:.2f}% ({i + 1}/{len(param_combinations)}) for {dataset}")
            logging.info(f"Elapsed time: {format_time_remaining(elapsed_time)}")
            logging.info(f"Average time per experiment: {format_time_remaining(avg_time_per_exp)}")
            logging.info(f"Estimated time remaining: {format_time_remaining(estimated_remaining)}")
            logging.info(f"Estimated completion time: {completion_time.strftime('%d.%m.%Y %H:%M:%S')}")
            logging.info(f"Testing parameter combination {i + 1}/{len(param_combinations)} for dataset {dataset}")

            # Create save path
            save_path = os.path.join(os.getcwd(), "growingnn_models")
            os.makedirs(save_path, exist_ok=True)

            # Log training configuration
            logging.info("GrowingNN training configuration:")
            for param_name, param_value in params.items():
                logging.info(f"- {param_name}: {param_value}")
            logging.info(f"- resolved SAFE_ALPHABET_SIZE: {alphabet_size}")
            logging.info(f"- resolved SAFE_word_length: {word_length}")
            logging.info(f"- resolved batch_size: {batch_size}")

            result = kerne.train_time_series_classifier(
                dataset,
                word_length,
                alphabet_size,
                params['epochs'],
                params['generations'],
            )

            # Store results
            result_dict = {
                'dataset': dataset,
                'accuracy': result.get('accuracy', 0.0),
                'params': result.get('params', 0.0),
                'error': None
            }

            # Add all parameters to the result
            for param_name, param_value in params.items():
                result_dict[param_name] = param_value

            results.append(result_dict)

            # Update best configuration for this dataset
            if result.get('accuracy', 0.0) > best_configs[dataset]['accuracy']:
                best_configs[dataset]['accuracy'] = result.get('accuracy', 0.0)
                best_configs[dataset]['params'] = params.copy()
                best_configs[dataset]['params']['accuracy'] = result.get('accuracy', 0.0)
                logging.info(f"New best accuracy for {dataset}: {best_configs[dataset]['accuracy']:.4f}")

            # Save results incrementally after each experiment
            results_df = pd.DataFrame(results)
            results_df.to_csv(csv_path, index=False)

            # Optional: real-time visualizations
            # generate_real_time_visualizations(results_df, dataset_graphs_folder, dataset, PARAMETER_GRID)
            # generate_real_time_visualizations(results_df, common_graphs_folder, "all_datasets", PARAMETER_GRID)

            # Print current best configurations
            print_current_best_configs(best_configs)

        # Log completion of dataset
        logging.info(f"Completed all experiments for dataset {dataset}")

    # Log completion of all experiments
    total_time = time.time() - start_time
    logging.info(f"Completed all {total_experiments} experiments in {format_time_remaining(total_time)}")

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Generate final visualizations
    generate_visualizations(results_df, experiment_folder, PARAMETER_GRID)

    # Print summary
    print_summary(results_df)

    return results_df


def print_summary(results_df: pd.DataFrame):
    """Print a summary of the parameter analysis results."""
    print("\n=== GrowingNN Parameter Analysis Summary ===")

    if results_df.empty:
        print("No results to summarize.")
        return

    for dataset in results_df['dataset'].unique():
        print(f"\nDataset: {dataset}")

        dataset_results = results_df[results_df['dataset'] == dataset]

        successful = dataset_results[dataset_results['error'].isna()]
        failed = dataset_results[dataset_results['error'].notna()]

        print(f"Total experiments: {len(dataset_results)}")
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(failed)}")

        if len(successful) > 0:
            best_result = successful.loc[successful['accuracy'].idxmax()]
            print(f"\nBest accuracy: {best_result['accuracy']:.4f}")
            print("Best parameters:")
            for param in PARAMETER_GRID.keys():
                if param in successful.columns:
                    print(f"  {param}: {best_result[param]}")


if __name__ == '__main__':
    try:
        results_df = run_parameter_analysis()
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Full stack trace:")
        traceback.print_exc()
