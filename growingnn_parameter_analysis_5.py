import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from datetime import datetime, timedelta
import kerne
from data_loader import TimeSeriesLoader, TimeSeriesAugmenter
from safe import SAFE
import traceback
import time
import filelock
import hashlib

# ===== PARALLEL EXECUTION SUPPORT =====
# When running multiple instances, each instance will coordinate via these files

def get_experiment_id(dataset: str, params: dict) -> str:
    """Generate a unique ID for an experiment based on dataset and parameters."""
    param_str = f"{dataset}_{str(sorted(params.items()))}"
    return hashlib.md5(param_str.encode()).hexdigest()[:16]


def get_running_experiments_path(experiment_folder: str) -> str:
    """Get path to the running experiments tracking file."""
    return os.path.join(experiment_folder, "running_experiments.csv")


def get_lock_path(experiment_folder: str) -> str:
    """Get path to the lock file for coordinating access."""
    return os.path.join(experiment_folder, ".experiment_lock")


def claim_experiment(experiment_folder: str, dataset: str, params: dict, worker_id: str) -> bool:
    """
    Try to claim an experiment for this worker.
    Returns True if successfully claimed, False if already claimed by another worker.
    """
    exp_id = get_experiment_id(dataset, params)
    running_path = get_running_experiments_path(experiment_folder)
    lock_path = get_lock_path(experiment_folder)
    
    # Create experiment folder if it doesn't exist
    os.makedirs(experiment_folder, exist_ok=True)
    
    # Use file lock to prevent race conditions
    lock = filelock.FileLock(lock_path, timeout=30)
    
    try:
        with lock:
            # Load or create running experiments file
            if os.path.exists(running_path) and os.path.getsize(running_path) > 5:
                running_df = pd.read_csv(running_path)
            else:
                running_df = pd.DataFrame()
            
            # Check if experiment is already running or claimed
            if not running_df.empty and 'experiment_id' in running_df.columns:
                existing = running_df[running_df['experiment_id'] == exp_id]
                if not existing.empty:
                    status = existing.iloc[0]['status']
                    if status in ['running', 'claimed']:
                        logging.info(f"Experiment {exp_id} already claimed by worker {existing.iloc[0]['worker_id']}")
                        return False
            
            # Claim the experiment with all parameters
            row_data = {
                'experiment_id': exp_id,
                'dataset': dataset,
                'worker_id': worker_id,
                'started_at': datetime.now().isoformat(),
                'status': 'running'
            }
            # Add all parameters to the row
            for param_name, param_value in params.items():
                row_data[param_name] = param_value
            
            new_row = pd.DataFrame([row_data])
            
            # Remove any old entry for this experiment and add new one
            if not running_df.empty and 'experiment_id' in running_df.columns:
                running_df = running_df[running_df['experiment_id'] != exp_id]
            running_df = pd.concat([running_df, new_row], ignore_index=True)
            running_df.to_csv(running_path, index=False)
            
            logging.info(f"Worker {worker_id} claimed experiment {exp_id} for dataset {dataset}")
            return True
            
    except filelock.Timeout:
        logging.warning(f"Could not acquire lock to claim experiment {exp_id}")
        return False


def release_experiment(experiment_folder: str, dataset: str, params: dict, status: str = 'completed'):
    """Mark an experiment as completed or failed."""
    exp_id = get_experiment_id(dataset, params)
    running_path = get_running_experiments_path(experiment_folder)
    lock_path = get_lock_path(experiment_folder)
    
    lock = filelock.FileLock(lock_path, timeout=30)
    
    try:
        with lock:
            if os.path.exists(running_path):
                running_df = pd.read_csv(running_path)
                # Update status
                running_df.loc[running_df['experiment_id'] == exp_id, 'status'] = status
                running_df.to_csv(running_path, index=False)
                logging.info(f"Released experiment {exp_id} with status: {status}")
    except filelock.Timeout:
        logging.warning(f"Could not acquire lock to release experiment {exp_id}")


def is_experiment_running(experiment_folder: str, dataset: str, params: dict) -> bool:
    """Check if an experiment is currently being run by another worker."""
    exp_id = get_experiment_id(dataset, params)
    running_path = get_running_experiments_path(experiment_folder)
    
    if not os.path.exists(running_path):
        return False
    
    try:
        running_df = pd.read_csv(running_path)
        existing = running_df[running_df['experiment_id'] == exp_id]
        if not existing.empty:
            return existing.iloc[0]['status'] in ['running', 'claimed']
    except Exception as e:
        logging.warning(f"Error checking running experiments: {e}")
    
    return False


def is_experiment_done_in_tracking(experiment_folder: str, dataset: str, params: dict) -> bool:
    """
    Check if an experiment is marked as 'completed' or 'failed' in the running_experiments.csv.
    This helps coordinate between multiple workers even before results are written to main CSV.
    """
    exp_id = get_experiment_id(dataset, params)
    running_path = get_running_experiments_path(experiment_folder)
    
    if not os.path.exists(running_path):
        return False
    
    try:
        running_df = pd.read_csv(running_path)
        existing = running_df[running_df['experiment_id'] == exp_id]
        if not existing.empty:
            status = existing.iloc[0]['status']
            return status in ['completed', 'done']
    except Exception as e:
        logging.warning(f"Error checking experiment tracking status: {e}")
    
    return False


def generate_worker_id() -> str:
    """Generate a unique worker ID for this instance."""
    import socket
    import uuid
    hostname = socket.gethostname()
    pid = os.getpid()
    unique = uuid.uuid4().hex[:8]
    return f"{hostname}_{pid}_{unique}"


# ===== EXPERIMENT MODE CONTROL =====
# Set to None for new experiment, or provide folder path to continue from previous run
# Example: "growingnn_analysis/exp_20240315_123456"
#CONTINUE_FROM = "growingnn_analysis\exp_20250525_123658"  
#CONTINUE_FROM = None
CONTINUE_FROM = None

# Generate unique worker ID for this instance
WORKER_ID = generate_worker_id()


# ===================================

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define datasets for experiments (using a subset for faster analysis)
DATASETS = [
    'Coffee',         # 2 classes, 56 samples, shape: (56, 286) - 16,016 total points
    'Beef',           # 5 classes, 60 samples, shape: (60, 470) - 28,200 total points
    'OliveOil',       # 4 classes, 60 samples, shape: (60, 570) - 34,200 total points
    'ECG200',         # 2 classes, 200 samples, shape: (200, 96) - 19,200 total points
    'GunPoint',       # 2 classes, 200 samples, shape: (200, 150) - 30,000 total points
    'Lightning2',     # 2 classes, 121 samples, shape: (121, 637) - 77,077 total points
    'ArrowHead',      # 3 classes, 211 samples, shape: (211, 251) - 52,961 total points
    'SonyAIBORobotSurface1', # 2 classes, 621 samples, shape: (621, 70) - 43,470 total points
    'SonyAIBORobotSurface2', # 2 classes, 980 samples, shape: (980, 65) - 63,700 total points
    'Adiac',          # 37 classes, 781 samples, shape: (781, 176) - 137,456 total points
    'ECGFiveDays',    # 2 classes, 884 samples, shape: (884, 136) - 120,224 total points
    'ItalyPowerDemand', # 2 classes, 1096 samples, shape: (1096, 24) - 26,304 total points
    'TwoLeadECG',     # 2 classes, 1162 samples, shape: (1162, 82) - 95,284 total points
    'MoteStrain',     # 2 classes, 1272 samples, shape: (1272, 84) - 106,848 total points
    'SwedishLeaf',    # 15 classes, 1125 samples, shape: (1125, 128) - 144,000 total points
    'ElectricDevices' # 7 classes, 16637 samples, shape: (16637, 96) - 1,597,152 total points
]



ALPHABET_SIZE_PER_DATASET = {
    'Coffee': 4,
    'Beef': 20,
    'OliveOil': 16,      
    'ECG200':20,         
    'GunPoint':4,      
    'Lightning2':12,    
    'ArrowHead':8,      
    'SonyAIBORobotSurface1':16, 
    'SonyAIBORobotSurface2':4,
    'Adiac':4,         
    'ECGFiveDays':20,    
    'ItalyPowerDemand':4, 
    'TwoLeadECG': 4,     
    'MoteStrain':20,     
    'SwedishLeaf':4,    
}

WORD_LENGTH_PER_DATASET = {
    'Coffee': 6,
    'Beef': 12,
    'OliveOil': 6,       
    'ECG200':6,         
    'GunPoint':6,       
    'Lightning2':6,     
    'ArrowHead':8,     
    'SonyAIBORobotSurface1':6, 
    'SonyAIBORobotSurface2':6, 
    'Adiac':6,          
    'ECGFiveDays':6,   
    'ItalyPowerDemand':6, 
    'TwoLeadECG': 6,     
    'MoteStrain':6,     
    'SwedishLeaf':6, 
}


BATCH_SIZE_PER_DATASET = {
    'Coffee': 4,
    'Beef': 8,
    'OliveOil': 4,       
    'ECG200':32,         
    'GunPoint':8,       
    'Lightning2':32,     
    'ArrowHead':4,     
    'SonyAIBORobotSurface1':16, 
    'SonyAIBORobotSurface2':4, 
    'Adiac':16,          
    'ECGFiveDays':4,   
    'ItalyPowerDemand':16, 
    'TwoLeadECG': 4,     
    'MoteStrain':32,     
    'SwedishLeaf':16, 
}


# Define parameter ranges to explore
PARAMETER_GRID = {
    'epochs': [200],
    'generations': [8],
    'hidden_size': [256],
    'batch_size': ['X'],
    'simulation_set_size': [100],
    'simulation_time': [60],
    'simulation_epochs': [10],
    'simulation_scheduler_type': ['progress_check'],
    'ACTIVATION_FUN': ['Tanh'],


    'learning_rate': [0.01],
    'optimization_factor': [1.0],


    'SAFE_word_length': ['X'],
    'SAFE_ALPHABET_SIZE': ['X'],
    'SAFE_paa_size': [5],
    'SAFE_embedding_dim': [200],

    'DATA_augmentation_factor_jitter': [0.001],
    'DATA_augmentation_factor_warp': [0.001],
    'DATA_augmentation_factor_rgw': [1.0],
    'DATA_MIN_SAMPLES_PER_CLASS': [20]

    
}


def encode_labels(y_train, y_test):
    """Encode labels to integers using LabelEncoder and ensure consistent integer mapping."""
    label_encoder = kerne.LabelEncoder()
    y_train = label_encoder.fit_transform(y_train)
    y_test = label_encoder.fit_transform(y_test)
    
    # Ensure labels are integers
    unique_labels = np.unique(y_train)
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y_train = np.array([label_map[label] for label in y_train])
    y_test = np.array([label_map[label] for label in y_test])
    
    return y_train, y_test


def visualize_dataset_samples(X, y, dataset_name, save_path=None, n_classes=5, n_samples=3, random_state=42):
    """
    Visualize random time series samples per class.
    
    Parameters
    ----------
    X : numpy.ndarray
        Time series data of shape (n_samples, n_timesteps)
    y : numpy.ndarray
        Labels for each time series
    dataset_name : str
        Name of the dataset (for title)
    save_path : str, optional
        Path to save the figure. If None, displays the plot.
    n_classes : int
        Number of classes to show (default: 5)
    n_samples : int
        Number of random samples per class (default: 3)
    random_state : int
        Random seed for reproducibility
    """
    np.random.seed(random_state)
    
    unique_classes = np.unique(y)[:n_classes]
    n_actual_classes = len(unique_classes)
    
    fig, axes = plt.subplots(n_actual_classes, n_samples, figsize=(4 * n_samples, 3 * n_actual_classes))
    fig.suptitle(f'{dataset_name} - Sample Time Series\n({len(np.unique(y))} classes, {len(X)} samples, {X.shape[1]} timesteps)', 
                 fontsize=14, fontweight='bold')
    
    # Handle single row/column cases
    if n_actual_classes == 1:
        axes = axes.reshape(1, -1)
    if n_samples == 1:
        axes = axes.reshape(-1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_actual_classes))
    
    for i, cls in enumerate(unique_classes):
        # Get indices for this class
        class_indices = np.where(y == cls)[0]
        
        # Randomly select samples (or all if fewer than n_samples)
        n_available = min(n_samples, len(class_indices))
        selected_indices = np.random.choice(class_indices, size=n_available, replace=False)
        
        for j in range(n_samples):
            ax = axes[i, j]
            
            if j < n_available:
                idx = selected_indices[j]
                ax.plot(X[idx], color=colors[i], linewidth=1.5)
                ax.set_title(f'Class "{cls}" - Sample {j+1}', fontsize=10)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=12)
                ax.set_title(f'Class "{cls}" - No more samples', fontsize=10)
            
            ax.set_xlabel('Timestep', fontsize=8)
            if j == 0:
                ax.set_ylabel('Value', fontsize=8)
            ax.tick_params(axis='both', labelsize=7)
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logging.info(f"Dataset visualization saved to: {save_path}")
        plt.close()
    else:
        plt.show()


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
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 5:
        df = pd.read_csv(csv_path)
        return df if not df.empty else None
    return None

def is_experiment_completed(previous_results, dataset, params):
    """Check if a specific experiment has already been completed."""
    if previous_results is None:
        return False

    if previous_results.empty:
        return False
    
    # Create a mask for the current dataset
    dataset_mask = previous_results['dataset'] == dataset
    
    # For each parameter, check if it matches
    for param_name, param_value in params.items():
        # If parameter doesn't exist in previous results, it's a different experiment
        if param_name not in previous_results.columns:
            return False
        dataset_mask &= (previous_results[param_name] == param_value)
    
    # Check if we have any matching results
    return dataset_mask.any()

def run_parameter_analysis():
    """Run parameter analysis for GrowingNN algorithm."""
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
    
    # Generate all parameter combinations
    param_names = list(PARAMETER_GRID.keys())
    param_values = list(PARAMETER_GRID.values())
    param_combinations = list(product(*param_values))
    
    # Calculate total number of experiments
    total_experiments = len(DATASETS) * len(param_combinations)
    completed_experiments = len(previous_results) if previous_results is not None and not previous_results.empty else 0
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
    
    # Run experiments for each dataset and parameter combination
    for dataset_idx, dataset in enumerate(DATASETS):
        logging.info(f"Analyzing parameters for dataset: {dataset} ({dataset_idx+1}/{len(DATASETS)})")
        logging.info(f"Worker ID: {WORKER_ID}")
        
        # Run experiments for each parameter combination
        for i, param_values in enumerate(param_combinations):
            params = dict(zip(param_names, param_values))
            # Check if already completed in main results CSV
            if is_experiment_completed(previous_results, dataset, params):
                logging.info(f"Skipping already completed experiment for {dataset} (in results CSV)")
                continue
            
            # Check if marked as done in running_experiments.csv tracking file
            if is_experiment_done_in_tracking(experiment_folder, dataset, params):
                logging.info(f"Skipping already completed experiment for {dataset} (in tracking file)")
                continue
            
            # Check if another worker is currently running this experiment
            if is_experiment_running(experiment_folder, dataset, params):
                logging.info(f"Skipping experiment being run by another worker for {dataset}")
                continue
            
            # Try to claim this experiment
            if not claim_experiment(experiment_folder, dataset, params, WORKER_ID):
                logging.info(f"Could not claim experiment for {dataset}, skipping")
                continue
            
            try:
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
                
                # Load data using TimeSeriesLoader with z-score normalization (standard for SAX/SAFE)
                # Options: 'zscore', 'minmax', 'minmax_symmetric', 'robust', or False
                loader = TimeSeriesLoader(dataset_path='dataset', normalize='zscore')
                x_train_raw, y_train = loader.load(dataset, split='train')
                x_test_raw, y_test = loader.load(dataset, split='test')
                
                # Augment training data using TimeSeriesAugmenter
                # Includes jittering, time warping, and Random Guided Warping (RGW)
                augmenter = TimeSeriesAugmenter(
                    jitter_level=params['DATA_augmentation_factor_jitter'],
                    warp_level=params['DATA_augmentation_factor_warp'],
                    rgw_level=params['DATA_augmentation_factor_rgw']  # Random Guided Warping
                )
                x_train_raw, y_train = augmenter.augment(x_train_raw, y_train, min_samples_per_class=params['DATA_MIN_SAMPLES_PER_CLASS'])

                # Visualize dataset samples (only once per dataset, on first param combination)
                if i == 0:
                    viz_path = os.path.join(dataset_graphs_folder, f"{dataset}_samples.png")
                    visualize_dataset_samples(
                        X=x_train_raw, 
                        y=y_train, 
                        dataset_name=dataset,
                        save_path=viz_path,
                        n_classes=30,
                        n_samples=20
                    )

                safe = SAFE(
                    window_size=word_length,
                    paa_size=params['SAFE_paa_size'],
                    alphabet_size=alphabet_size,
                    embedding_dim=params['SAFE_embedding_dim'],
                    aggregation='mean',
                    verbose=True
                )
                
                # Fit and transform
                x_train = safe.fit_transform(x_train_raw, y_train)
                x_test = safe.transform(x_test_raw)
                
                # Encode labels - ensure they are integers
                y_train, y_test = encode_labels(y_train, y_test)
                
                # Prepare GrowingNN parameters
                input_size = x_train.shape[1]
                output_size = len(np.unique(y_train))
                
                # Update progress
                completed_experiments += 1
                elapsed_time = time.time() - start_time
                avg_time_per_exp = elapsed_time / completed_experiments
                estimated_remaining = avg_time_per_exp * (total_experiments - completed_experiments)
                
                # Calculate progress percentages
                progress_percent = (completed_experiments / total_experiments) * 100
                dataset_progress_percent = ((i + 1) / len(param_combinations)) * 100
                
                # Calculate completion time
                completion_time = datetime.now() + timedelta(seconds=estimated_remaining)
                
                # Log detailed progress information
                logging.info(f"Progress: {progress_percent:.2f}% ({completed_experiments}/{total_experiments})")
                logging.info(f"Dataset progress: {dataset_progress_percent:.2f}% ({i+1}/{len(param_combinations)}) for {dataset}")
                logging.info(f"Elapsed time: {format_time_remaining(elapsed_time)}")
                logging.info(f"Average time per experiment: {format_time_remaining(avg_time_per_exp)}")
                logging.info(f"Estimated time remaining: {format_time_remaining(estimated_remaining)}")
                logging.info(f"Estimated completion time: {completion_time.strftime('%d.%m.%Y %H:%M:%S')}")
                logging.info(f"Testing parameter combination {i+1}/{len(param_combinations)} for dataset {dataset}")
                
                # Create save path
                save_path = os.path.join(os.getcwd(), "growingnn_models")
                os.makedirs(save_path, exist_ok=True)
                
                # Set model parameters
                input_shape = (input_size,)
                kernel_size = None
                depth = 2
                
                # Log training configuration
                logging.info(f"GrowingNN training configuration:")
                for param_name, param_value in params.items():
                    logging.info(f"- {param_name}: {param_value}")
                
                # Train the model using kerne's train_growingnn function with all parameters
                result = kerne.train_growingnn(
                    x_train=x_train,
                    y_train=y_train,
                    x_val=x_test,
                    y_val=y_test,
                    labels=list(range(output_size)),
                    input_size=input_size,
                    hidden_size=params['hidden_size'],
                    output_size=output_size,
                    epochs=params['epochs'],
                    generations=params['generations'],
                    batch_size=BATCH_SIZE_PER_DATASET[dataset],
                    simulation_set_size=params['simulation_set_size'],
                    simulation_time=params['simulation_time'],
                    simulation_epochs=params['simulation_epochs'],
                    simulation_scheduler_type=params['simulation_scheduler_type'],
                    model_name=f"growingnn_{dataset}_{i}",
                    optimization_factor=params['optimization_factor'],
                    learning_rate=params['learning_rate'],
                    activation_fun_name=params['ACTIVATION_FUN']
                )
                
                # Store results
                result_dict = {
                    'dataset': dataset,
                    'accuracy_train': result.get('accuracy_train', 0.0),
                    'accuracy_test': result.get('accuracy_test', 0.0),
                    'params' : result.get('params', 0.0),
                    'error': None
                }
                
                # Add all parameters to the result
                for param_name, param_value in params.items():
                    result_dict[param_name] = param_value
                
                # Save results with file locking to prevent race conditions
                results_lock_path = os.path.join(experiment_folder, ".results_lock")
                results_lock = filelock.FileLock(results_lock_path, timeout=30)
                
                with results_lock:
                    # Read existing results from file
                    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 5:
                        existing_df = pd.read_csv(csv_path)
                    else:
                        existing_df = pd.DataFrame()
                    
                    # Append new result
                    new_row_df = pd.DataFrame([result_dict])
                    combined_df = pd.concat([existing_df, new_row_df], ignore_index=True)
                    combined_df.to_csv(csv_path, index=False)
                
                logging.info(f"Saved result to {csv_path}")
                
                # Release the experiment claim with success status
                release_experiment(experiment_folder, dataset, params, status='completed')
                
            except Exception as e:
                # Release the experiment claim with failed status
                release_experiment(experiment_folder, dataset, params, status='failed')
                logging.error(f"Experiment failed for {dataset}: {str(e)}")
                logging.error(traceback.format_exc())
                # Continue with next experiment instead of crashing
                continue
            
        # Log completion of dataset
        logging.info(f"Completed all experiments for dataset {dataset}")
    
    # Log completion of all experiments
    total_time = time.time() - start_time
    logging.info(f"Completed all {total_experiments} experiments in {format_time_remaining(total_time)}")
    
    # Load final results from file
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 5:
        results_df = pd.read_csv(csv_path)
    else:
        results_df = pd.DataFrame()
    
    return results_df


if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"GrowingNN Parameter Analysis - Parallel Execution")
    print(f"{'='*60}")
    print(f"Worker ID: {WORKER_ID}")
    print(f"Experiment folder: {CONTINUE_FROM if CONTINUE_FROM else 'New experiment'}")
    print(f"{'='*60}\n")
    
    try:
        results_df = run_parameter_analysis()
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Full stack trace:")
        traceback.print_exc() 