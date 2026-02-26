"""
Test script to visualize each step of the SafeTransformer (safe2.py) pipeline.

Uses ONLY safe2.py methods:
  - _series_to_symbols
  - _extract_words  
  - _word_embeddings
"""

import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.decomposition import PCA

from data_loader import TimeSeriesLoader
from safe2 import SafeTransformer

# ============== Configuration ==============
DATASET = 'Coffee'
N_SAMPLES = 2
# Colors for symbols (just for visualization)
SYMBOL_COLORS = {
    'a': '#1f77b4', 'b': '#2ca02c', 'c': '#ff7f0e', 'd': '#d62728',
    'e': '#9467bd', 'f': '#8c564b', 'g': '#e377c2', 'h': '#7f7f7f',
    'i': '#bcbd22', 'j': '#17becf', 'k': '#aec7e8', 'l': '#ffbb78',
    'm': '#98df8a', 'n': '#ff9896', 'o': '#c5b0d5', 'p': '#c49c94',
    'q': '#f7b6d2', 'r': '#c7c7c7', 's': '#dbdb8d', 't': '#9edae5',
    'u': '#393b79', 'v': '#5254a3', 'w': '#6b6ecf', 'x': '#9c9ede',
    'y': '#637939', 'z': '#8ca252',
}



def analyse_sample(X_selected, y_selected):
  print(f"\nSelected {len(selected_indices)} samples (one per class)")

  # Create transformer
  transformer = SafeTransformer(
      word_length=10,
      alphabet_size=10,
      embedding_dim=4,
      force_squeare_dimension=True,
      verbose=False
  )

  new_x = transformer.fit(X_selected)

  x_test = transformer.transform(X_selected)

  if np.array_equal(new_x, x_test):
    print("new_x and x_test are the same")
  else:
    print("new_x and x_test are not the same")

  print(f"\nDataset: {DATASET}")
  print(f"Total samples: {len(X_train)}")
  print(f"Series length: {X_train.shape[1]}")
  print(f"Classes: {np.unique(y_train)}")

  print(f"\nnew_x shape: {new_x.shape}")

  # Show first example
  print(f"\n{'='*50}")
  print(f"FIRST SAMPLE")
  print(f"{'='*50}")
  print(f"new_x[0] shape: {new_x[0].shape}")
  print(f"new_x[0] (words × embedding_dim):")
  print(new_x[0])



print("=" * 70)
print("SAFE2 TRANSFORMER PIPELINE TRAIN")
print("=" * 70)

loader = TimeSeriesLoader(dataset_path='../dataset', normalize=False)
X_train, y_train = loader.load(DATASET, split='train')

# Select samples (one per class)
unique_classes = np.unique(y_train)
selected_indices = [np.where(y_train == cls)[0][0] for cls in unique_classes[:N_SAMPLES]]
X_selected = X_train[selected_indices]
y_selected = y_train[selected_indices]
analyse_sample(X_selected, y_selected)


print("=" * 70)
print("SAFE2 TRANSFORMER PIPELINE TEST")
print("=" * 70)

X_test, y_test = loader.load(DATASET, split='test')

# Select samples (one per class)
unique_classes = np.unique(y_test)
selected_indices = [np.where(y_test == cls)[0][0] for cls in unique_classes[:N_SAMPLES]]
X_selected = X_test[selected_indices]
y_selected = y_test[selected_indices]
analyse_sample(X_selected, y_selected)

