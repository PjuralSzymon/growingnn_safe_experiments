import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from datetime import datetime, timedelta
import kerne
from sklearn.model_selection import train_test_split
import traceback
import time
import seaborn as sns
from concurrent.futures import ProcessPoolExecutor, as_completed

from visualization_utils import (
    generate_real_time_visualizations,
    generate_visualizations,
    print_current_best_configs
)

# ===== EXPERIMENT MODE CONTROL =====
# Set to None for new experiment, or provide folder path to continue from previous run
# Example: "growingnn_analysis/exp_20240315_123456"
# CONTINUE_FROM = None
CONTINUE_FROM = "growingnn_analysis\\exp_20251125_011225"

# ===================================

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define datasets for experiments (using a subset for faster analysis)
DATASETS = [
    'Coffee',
    'Beef',
    'OliveOil',
    'ECG200',
    'GunPoint',
    'Lightning2',
    'ArrowHead',
    'SonyAIBORobotSurface1',
    'SonyAIBORobotSurface2',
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
    'batch_size': ['X'],  # controlled per dataset from BATCH_SIZE_PER_DATASET
    'simulation_set_size': [100],
    'simulation_time': [60],
    'simulation_epochs': [10],
    'simulation_scheduler_type': ['progress_check'],
    'SAFE_word_length': ['X'],
    'SAFE_ALPHABET_SIZE': ['X'],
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
PARAMETER_GRID = PARAMETER_GRID  # switch here if you want to test


def format_time_remaining(seconds):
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


def load_previous_results(experiment_folder):
    """Load results from a previous experiment."""
    csv_path = os.path.join(experiment_folder, "parameter_analysis_results.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


def is_experiment_completed(previous_results, dataset, params):
    """Check if a specific experiment has already been completed."""
    if previous_results is None or previous_results.empty:
        return False

    dataset_mask = previous_results['dataset'] == dataset
    for param_name, param_value in params.items():
        if param_name in previous_results.columns:
            dataset_mask &= (previous_results[param_name] == param_value)
        else:
            # If the column didn't exist previously, this exact experiment wasn't run
            return False

    return dataset_mask.any()


def run_single_experiment(job):
    """
    Worker function executed in a separate process.
    Does the full pipeline for (dataset, params).
    """
    dataset, params, param_index, graphs_folder = job
    try:
        logging.info(f"[Worker] Starting experiment for dataset={dataset}, params_index={param_index}")

        # Per-dataset settings
        alphabet_size = ALPHABET_SIZE_PER_DATASET[dataset]
        word_length = WORD_LENGTH_PER_DATASET[dataset]
        batch_size = BATCH_SIZE_PER_DATASET[dataset]

        # Create folder for this dataset's graphs
        dataset_graphs_folder = os.path.join(graphs_folder, dataset)
        os.makedirs(dataset_graphs_folder, exist_ok=True)

        # Load and preprocess data
        X_train_raw, y_train = kerne.load_and_normalize_time_series(dataset, split='train')
        X_test_raw, y_test = kerne.load_and_normalize_time_series(dataset, split='test')

        X_all = np.concatenate((X_train_raw, X_test_raw), axis=0)
        y_all = np.concatenate((y_train, y_test), axis=0)

        # SAX transformation
        sax = kerne.SAXTransformer(alphabet_size)
        data_sax = sax.transform(X_all)
        documents = sax.extract_words(data_sax, word_length=word_length)

        # Vectorize documents
        tokenizer = kerne.Tokenizer(lower=True, split=' ')
        tokenizer.fit_on_texts(documents)
        sequences = tokenizer.texts_to_sequences(documents)

        max_seq_length = max(len(seq) for seq in sequences)
        x_data = kerne.pad_sequences(sequences, maxlen=max_seq_length, padding='post', truncating='post')

        # Encode labels
        label_encoder = kerne.LabelEncoder()
        y_data = label_encoder.fit_transform(y_all)

        unique_labels = np.unique(y_data)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        y_data = np.array([label_map[label] for label in y_data])

        # Train/val split
        x_train, x_val, y_train, y_val = train_test_split(
            x_data, y_data,
            test_size=kerne.Config.Training.VALIDATION_SPLIT,
            random_state=kerne.Config.Training.RANDOM_SEED
        )

        input_size = x_train.shape[1]
        output_size = len(np.unique(y_data))

        # Save path for models
        save_path = os.path.join(os.getcwd(), "growingnn_models")
        os.makedirs(save_path, exist_ok=True)

        # Log config (worker-side)
        logging.info(f"[Worker] GrowingNN config for {dataset}, params_index={param_index}:")
        for pname, pval in params.items():
            logging.info(f"[Worker] - {pname}: {pval}")

        # Train model
        result = kerne.train_growingnn(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            labels=list(range(output_size)),
            input_size=input_size,
            hidden_size=params['hidden_size'],
            output_size=output_size,
            epochs=params['epochs'],
            generations=params['generations'],
            batch_size=batch_size,
            simulation_set_size=params['simulation_set_size'],
            simulation_time=params['simulation_time'],
            simulation_epochs=params['simulation_epochs'],
            simulation_scheduler_type=params['simulation_scheduler_type'],
            model_name=f"growingnn_{dataset}_{param_index}",
            is_cnn=False,
            optimization_factor=params['optimization_factor']
        )

        accuracy = result.get('accuracy', 0.0)
        model_params = result.get('params', None)
        error = None

    except Exception as e:
        # Capture error and stack trace but still return a result row
        accuracy = 0.0
        model_params = None
        error = f"{str(e)}\n{traceback.format_exc()}"
        logging.error(f"[Worker] Experiment failed for dataset={dataset}, params_index={param_index}: {e}")

    # Build result dict
    result_dict = {
        'dataset': dataset,
        'accuracy': accuracy,
        'params': model_params,
        'error': error
    }
    for pname, pval in params.items():
        result_dict[pname] = pval

    return result_dict


def run_parameter_analysis():
    """Run parameter analysis for GrowingNN algorithm with parallel experiments."""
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

    # Create folders for graphs
    graphs_folder = os.path.join(experiment_folder, "real_time_graphs")
    os.makedirs(graphs_folder, exist_ok=True)

    common_graphs_folder = os.path.join(graphs_folder, "common")
    os.makedirs(common_graphs_folder, exist_ok=True)

    # Initial results list (including previous if any)
    results = previous_results.to_dict('records') if not previous_results.empty else []

    # Parameter combinations
    param_names = list(PARAMETER_GRID.keys())
    param_values = list(PARAMETER_GRID.values())
    param_combinations = list(product(*param_values))

    total_experiments = len(DATASETS) * len(param_combinations)
    completed_experiments = len(results)
    start_time = time.time()

    logging.info(f"Starting parameter analysis with {len(DATASETS)} datasets and {len(param_combinations)} parameter combinations")
    logging.info(f"Total experiments (datasets x params): {total_experiments}")
    logging.info(f"Already completed (from CSV): {completed_experiments}")
    logging.info(f"Remaining experiments (logical): {total_experiments - completed_experiments}")
    logging.info(f"Parameter grid: {PARAMETER_GRID}")

    # CSV path
    csv_path = os.path.join(experiment_folder, "parameter_analysis_results.csv")
    if not os.path.exists(csv_path):
        pd.DataFrame().to_csv(csv_path, index=False)

    # Track best configurations for each dataset
    best_configs = {dataset: {'accuracy': 0.0, 'params': None} for dataset in DATASETS}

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
                best_configs[dataset]['params']['accuracy'] = best_configs[dataset]['accuracy']

    # Build job list (skip experiments already completed)
    jobs = []
    param_index_counter = 0
    for dataset_idx, dataset in enumerate(DATASETS):
        logging.info(f"Preparing jobs for dataset: {dataset} ({dataset_idx + 1}/{len(DATASETS)})")
        for param_values in param_combinations:
            params = dict(zip(param_names, param_values))

            if CONTINUE_FROM is not None and is_experiment_completed(previous_results, dataset, params):
                logging.info(f"Skipping already completed experiment for {dataset} with params {params}")
                continue

            jobs.append((dataset, params, param_index_counter, graphs_folder))
            param_index_counter += 1

    if not jobs:
        logging.info("No new experiments to run. All combinations are already completed.")
        results_df = previous_results if not previous_results.empty else pd.DataFrame(results)
        generate_visualizations(results_df, experiment_folder, PARAMETER_GRID)
        print_summary(results_df)
        return results_df

    logging.info(f"Total new experiments to run in this session: {len(jobs)}")

    # Parallel execution (up to 90% of cores)
    cpu_count = os.cpu_count() or 1
    max_workers = max(1, int(cpu_count * 0.9))
    logging.info(f"Using up to {max_workers} parallel workers (90% of {cpu_count} cores)")

    new_experiments_started = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {executor.submit(run_single_experiment, job): job for job in jobs}

        for future in as_completed(future_to_job):
            job = future_to_job[future]
            dataset, params, param_index, _ = job

            try:
                result_dict = future.result()
            except Exception as e:
                logging.error(f"Future failed for dataset={dataset}, params_index={param_index}: {e}")
                result_dict = {
                    'dataset': dataset,
                    'accuracy': 0.0,
                    'params': None,
                    'error': f"{str(e)}\n{traceback.format_exc()}"
                }
                for pname, pval in params.items():
                    result_dict[pname] = pval

            # Append result
            results.append(result_dict)
            new_experiments_started += 1
            completed_experiments += 1  # logical completed count (includes previous + new)

            # Update best configs
            if result_dict.get('error') is None and result_dict.get('accuracy', 0.0) > best_configs[dataset]['accuracy']:
                best_configs[dataset]['accuracy'] = result_dict['accuracy']
                best_configs[dataset]['params'] = {k: result_dict[k] for k in PARAMETER_GRID.keys() if k in result_dict}
                best_configs[dataset]['params']['accuracy'] = result_dict['accuracy']
                logging.info(f"New best accuracy for {dataset}: {best_configs[dataset]['accuracy']:.4f}")

            # Save incrementally after each completed experiment
            results_df = pd.DataFrame(results)
            results_df.to_csv(csv_path, index=False)

            # Progress / time estimates
            elapsed_time = time.time() - start_time
            # Avoid division by zero if no new experiments yet (shouldn't happen)
            avg_time_per_new = elapsed_time / max(new_experiments_started, 1)
            remaining_new_experiments = len(jobs) - new_experiments_started
            estimated_remaining = avg_time_per_new * remaining_new_experiments

            progress_percent = (completed_experiments / total_experiments) * 100
            logging.info(
                f"Progress: {progress_percent:.2f}% "
                f"({completed_experiments}/{total_experiments} total logical experiments, "
                f"{new_experiments_started}/{len(jobs)} new this session)"
            )
            logging.info(f"Elapsed time (this session): {format_time_remaining(elapsed_time)}")
            logging.info(f"Avg time per new experiment: {format_time_remaining(avg_time_per_new)}")
            logging.info(f"Estimated remaining (this session): {format_time_remaining(estimated_remaining)}")
            logging.info(
                f"Estimated completion time (this session): "
                f"{(datetime.now() + timedelta(seconds=estimated_remaining)).strftime('%d.%m.%Y %H:%M:%S')}"
            )

            # Optional: real-time visualizations (keep commented if too heavy)
            # generate_real_time_visualizations(results_df, os.path.join(graphs_folder, dataset), dataset, PARAMETER_GRID)
            # generate_real_time_visualizations(results_df, common_graphs_folder, "all_datasets", PARAMETER_GRID)

            print_current_best_configs(best_configs)

    # All experiments done (new ones at least)
    total_time = time.time() - start_time
    logging.info(f"Completed all experiments scheduled for this session in {format_time_remaining(total_time)}")

    results_df = pd.DataFrame(results)

    # Final visualizations
    generate_visualizations(results_df, experiment_folder, PARAMETER_GRID)

    # Summary
    print_summary(results_df)

    return results_df


def print_summary(results_df):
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

        # Optionally compute parameter-accuracy correlations here


if __name__ == '__main__':
    try:
        results_df = run_parameter_analysis()
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Full stack trace:")
        traceback.print_exc()
