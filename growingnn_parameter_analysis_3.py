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
from visualization_utils import (
    generate_real_time_visualizations,
    generate_visualizations,
    print_current_best_configs
)

# ===== EXPERIMENT MODE CONTROL =====
# Set to None for new experiment, or provide folder path to continue from previous run
# Example: "growingnn_analysis/exp_20240315_123456"
CONTINUE_FROM = None  # Starting a new experiment for SAFE parameter analysis

# ===================================

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define datasets for experiments (using a subset for faster analysis)
DATASETS = [
    'Coffee', 'Beef', 'OliveOil', 'ECG200', 'GunPoint',
    'Lightning2', 'ArrowHead', 'SonyAIBORobotSurface1',
    'SonyAIBORobotSurface2', 'Adiac', 'ECGFiveDays',
    'ItalyPowerDemand', 'TwoLeadECG', 'MoteStrain',
    'SwedishLeaf', 'ElectricDevices'
]

# Define parameter ranges to explore
PARAMETER_GRID = {
    # GrowingNN parameters (fixed to single values as their analysis is complete)
    'epochs': [100],
    'generations': [10],         # fixed to a single value (e.g., 10) after prior analysis
    'hidden_size': [64],
    'batch_size': [64],
    'simulation_set_size': [100],
    'simulation_time': [60],
    'simulation_epochs': [10],
    'simulation_scheduler_type': ['progress_check'],
    # SAFE (SAX) method parameters to analyze
    'sax_word_length': [4, 8],        # e.g., try word lengths of 4 and 8
    'sax_alphabet_size': [5, 8],      # e.g., alphabet sizes of 5 and 8
    'sax_window_size': [0, 20],       # window size in points (0 means use full series length)
    'sax_overlap': [0.0, 0.5]         # fraction of window overlap (0 = no overlap, 0.5 = 50% overlap)
}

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
    if previous_results is None:
        return False
    # Create a mask for the current dataset
    dataset_mask = previous_results['dataset'] == dataset
    # For each parameter, check if it matches
    for param_name, param_value in params.items():
        dataset_mask &= (previous_results[param_name] == param_value)
    # Check if we have any matching results
    return dataset_mask.any()

def run_parameter_analysis():
    """Run parameter analysis for GrowingNN + SAFE (SAX) parameters."""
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
    
    # Create directories for real-time graphs
    graphs_folder = os.path.join(experiment_folder, "real_time_graphs")
    os.makedirs(graphs_folder, exist_ok=True)
    common_graphs_folder = os.path.join(graphs_folder, "common")
    os.makedirs(common_graphs_folder, exist_ok=True)
    
    # Initialize results list and best_configs tracker
    results = previous_results.to_dict('records') if not previous_results.empty else []
    best_configs = {dataset: {'accuracy': 0.0, 'params': None} for dataset in DATASETS}
    if not previous_results.empty:
        for dataset in DATASETS:
            dataset_results = previous_results[previous_results['dataset'] == dataset]
            if not dataset_results.empty:
                best_idx = dataset_results['accuracy'].idxmax()
                best_configs[dataset]['accuracy'] = dataset_results.loc[best_idx, 'accuracy']
                # Store best params (including all param keys)
                best_configs[dataset]['params'] = {param: dataset_results.loc[best_idx, param] 
                                                   for param in PARAMETER_GRID.keys()}
    
    # Generate all parameter combinations
    param_names = list(PARAMETER_GRID.keys())
    param_values = list(PARAMETER_GRID.values())
    param_combinations = list(product(*param_values))
    
    # Log experiment setup
    total_experiments = len(DATASETS) * len(param_combinations)
    completed_experiments = len(results)
    start_time = time.time()
    logging.info(f"Starting parameter analysis with {len(DATASETS)} datasets and {len(param_combinations)} parameter combinations")
    logging.info(f"Total experiments to run: {total_experiments}")
    logging.info(f"Already completed: {completed_experiments}")
    logging.info(f"Remaining experiments: {total_experiments - completed_experiments}")
    logging.info(f"Parameter grid: {PARAMETER_GRID}")
    
    # Prepare a CSV file for incremental results saving
    csv_path = os.path.join(experiment_folder, "parameter_analysis_results.csv")
    if not os.path.exists(csv_path):
        pd.DataFrame().to_csv(csv_path, index=False)
    
    # Loop over each dataset
    for dataset_idx, dataset in enumerate(DATASETS):
        logging.info(f"Analyzing parameters for dataset: {dataset} ({dataset_idx+1}/{len(DATASETS)})")
        # Create folder for this dataset's graphs
        dataset_graphs_folder = os.path.join(graphs_folder, dataset)
        os.makedirs(dataset_graphs_folder, exist_ok=True)
        
        # Stage 1: Load and normalize data
        X_train_raw, y_train_raw = kerne.load_and_normalize_time_series(dataset, split='train')
        X_test_raw, y_test_raw = kerne.load_and_normalize_time_series(dataset, split='test')
        # Combine train and test data for processing
        X_all = np.concatenate((X_train_raw, X_test_raw), axis=0)
        y_all = np.concatenate((y_train_raw, y_test_raw), axis=0)
        
        # Stage 2: Encode labels (once per dataset)
        label_encoder = kerne.LabelEncoder()
        y_data = label_encoder.fit_transform(y_all)
        # Ensure labels are 0-indexed integers
        unique_labels = np.unique(y_data)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        y_data = np.array([label_map[label] for label in y_data])
        output_size = len(unique_labels)
        
        # Prepare a fixed train/validation split (indices) for consistent evaluation across parameters
        indices = np.arange(len(y_data))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=kerne.Config.Training.VALIDATION_SPLIT,
            random_state=kerne.Config.Training.RANDOM_SEED
        )
        
        # Stage 3: Iterate over each parameter combination
        for i, param_values in enumerate(param_combinations):
            params = dict(zip(param_names, param_values))
            # Skip if this experiment was already completed
            if CONTINUE_FROM is not None and is_experiment_completed(previous_results, dataset, params):
                logging.info(f"Skipping already completed experiment for {dataset} with params {params}")
                continue
            
            # Skip invalid window size (if specified window is larger than series length)
            series_length = X_all.shape[1]  # number of time points in each series
            if params['sax_window_size'] != 0 and params['sax_window_size'] > series_length:
                logging.info(f"Skipping {dataset}: window_size {params['sax_window_size']} is greater than series length {series_length}")
                continue
            
            # Update progress counters and timing
            completed_experiments += 1
            elapsed_time = time.time() - start_time
            avg_time_per_exp = elapsed_time / completed_experiments if completed_experiments > 0 else 0
            estimated_remaining = avg_time_per_exp * (total_experiments - completed_experiments)
            progress_percent = (completed_experiments / total_experiments) * 100
            dataset_progress_percent = ((i + 1) / len(param_combinations)) * 100
            completion_time = datetime.now() + timedelta(seconds=estimated_remaining)
            # Log progress info
            logging.info(f"Progress: {progress_percent:.2f}% ({completed_experiments}/{total_experiments})")
            logging.info(f"Dataset progress: {dataset_progress_percent:.2f}% ({i+1}/{len(param_combinations)}) for {dataset}")
            logging.info(f"Elapsed time: {format_time_remaining(elapsed_time)}")
            logging.info(f"Average time per experiment: {format_time_remaining(avg_time_per_exp)}")
            logging.info(f"Estimated time remaining: {format_time_remaining(estimated_remaining)}")
            logging.info(f"Estimated completion time: {completion_time.strftime('%d.%m.%Y %H:%M:%S')}")
            logging.info(f"Testing parameter combination {i+1}/{len(param_combinations)} for dataset {dataset}")
            
            # Stage 4: SAX transformation with current parameters
            sax = kerne.SAXTransformer(alphabet_size=params['sax_alphabet_size'])
            data_sax = sax.transform(X_all)  # discretize time series data
            documents = []  # will hold the SAX word documents for each series
            # Determine windowing parameters
            window_size = params['sax_window_size'] if params['sax_window_size'] != 0 else series_length
            overlap_fraction = params['sax_overlap']
            # Compute step size for sliding windows based on overlap
            if overlap_fraction > 0:
                # If overlap is given as a fraction, use it; if it's an integer > 0 (unlikely here), treat as number of overlapping points
                if overlap_fraction <= 1:
                    step = int(window_size * (1 - overlap_fraction))
                else:
                    step = window_size - int(overlap_fraction)
                if step < 1:
                    step = 1  # at least move by 1 point to avoid infinite loop
            else:
                step = window_size
            
            # Extract words for each time series
            for series in data_sax:
                # Convert numeric symbols to letters (0 -> 'a', 1 -> 'b', etc.)
                symbols = [chr(97 + s) for s in series]
                series_str = ''.join(symbols)
                words = []
                if window_size >= series_length:
                    # No sliding window needed (or window covers entire series)
                    # Split the full series string into words of length sax_word_length
                    wlen = params['sax_word_length']
                    words = [series_str[j:j+wlen] 
                             for j in range(0, len(series_str), wlen) 
                             if len(series_str[j:j+wlen]) == wlen]
                else:
                    # Apply sliding windows across the series_str
                    for start in range(0, len(series_str) - window_size + 1, step):
                        window_str = series_str[start : start + window_size]
                        # Within this window, split into words of length sax_word_length
                        wlen = params['sax_word_length']
                        window_words = [window_str[k:k+wlen] 
                                        for k in range(0, len(window_str), wlen) 
                                        if len(window_str[k:k+wlen]) == wlen]
                        words.extend(window_words)
                # Join all words for this series into a single document string
                documents.append(' '.join(words))
            
            # Stage 5: Vectorize documents (text to sequences)
            tokenizer = kerne.Tokenizer(lower=True, split=' ')
            tokenizer.fit_on_texts(documents)
            sequences = tokenizer.texts_to_sequences(documents)
            max_seq_length = max(len(seq) for seq in sequences) if sequences else 0
            x_data = kerne.pad_sequences(sequences, maxlen=max_seq_length, padding='post', truncating='post')
            
            # Stage 6: Create train/validation splits for this parameter setting
            x_train = x_data[train_idx]
            y_train = y_data[train_idx]
            x_val = x_data[val_idx]
            y_val = y_data[val_idx]
            # Update input dimension for the model (may change with different sax_word_length or window settings)
            input_size = x_train.shape[1]
            
            # Create directory for models (if not exists)
            save_path = os.path.join(os.getcwd(), "growingnn_models")
            os.makedirs(save_path, exist_ok=True)
            # Log the configuration being tested
            logging.info("GrowingNN training configuration:")
            for pname, pvalue in params.items():
                logging.info(f"- {pname}: {pvalue}")
            
            # Stage 7: Train the GrowingNN model with current parameters
            try:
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
                    batch_size=params['batch_size'],
                    simulation_set_size=params['simulation_set_size'],
                    simulation_time=params['simulation_time'],
                    simulation_epochs=params['simulation_epochs'],
                    simulation_scheduler_type=params['simulation_scheduler_type'],
                    model_name=f"growingnn_{dataset}_{i}",
                    is_cnn=False
                )
                accuracy = result.get('accuracy', 0.0)
            except Exception as e:
                logging.error(f"Error in training for {dataset} with params {params}: {e}")
                accuracy = 0.0
                # (We could also store the error message if needed)
            
            # Stage 8: Record results for this experiment
            result_dict = {
                'dataset': dataset,
                'accuracy': accuracy,
                'error': None  # can be extended to capture exception details if needed
            }
            for pname, pvalue in params.items():
                result_dict[pname] = pvalue
            results.append(result_dict)
            # Update best configuration if applicable
            if accuracy > best_configs[dataset]['accuracy']:
                best_configs[dataset]['accuracy'] = accuracy
                best_configs[dataset]['params'] = params.copy()
                best_configs[dataset]['params']['accuracy'] = accuracy
                logging.info(f"New best accuracy for {dataset}: {accuracy:.4f}")
            
            # Save results to CSV incrementally
            pd.DataFrame(results).to_csv(csv_path, index=False)
            # Update visualizations
            generate_real_time_visualizations(pd.DataFrame(results), dataset_graphs_folder, dataset, PARAMETER_GRID)
            generate_real_time_visualizations(pd.DataFrame(results), common_graphs_folder, "all_datasets", PARAMETER_GRID)
            # Print current best configurations to console
            print_current_best_configs(best_configs)
        
        logging.info(f"Completed all experiments for dataset {dataset}")
    
    # All experiments done, log total time
    total_time = time.time() - start_time
    logging.info(f"Completed all {total_experiments} experiments in {format_time_remaining(total_time)}")
    # Final results DataFrame and visualizations
    results_df = pd.DataFrame(results)
    generate_visualizations(results_df, experiment_folder, PARAMETER_GRID)
    print_summary(results_df)
    return results_df

def print_summary(results_df):
    """Print a summary of the parameter analysis results."""
    print("\n=== GrowingNN + SAFE Parameter Analysis Summary ===")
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
                print(f"  {param}: {best_result[param]}")
        # (Optional: parameter importance analysis could be added here)

if __name__ == '__main__':
    try:
        results_df = run_parameter_analysis()
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Full stack trace:")
        traceback.print_exc()
