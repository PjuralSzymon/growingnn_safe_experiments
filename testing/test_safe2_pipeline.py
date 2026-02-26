"""
Test script to visualize each step of the SafeTransformer (safe2.py) pipeline.
"""

import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.decomposition import PCA
import scipy.stats as stats

from data_loader import TimeSeriesLoader
from safe2 import SafeTransformer

# ============== Configuration ==============
DATASET = 'Coffee'
N_SAMPLES = 3
WORD_LENGTH = 6
ALPHABET_SIZE = 15
EMBEDDING_DIM = 4

SYMBOL_COLORS = {
    'a': '#1f77b4', 'b': '#2ca02c', 'c': '#ff7f0e', 'd': '#d62728',
    'e': '#9467bd', 'f': '#8c564b', 'g': '#e377c2', 'h': '#7f7f7f',
    'i': '#bcbd22', 'j': '#17becf', 'k': '#aec7e8', 'l': '#ffbb78',
    'm': '#98df8a', 'n': '#ff9896', 'o': '#c5b0d5', 'p': '#c49c94',
    'q': '#f7b6d2', 'r': '#c7c7c7', 's': '#dbdb8d', 't': '#9edae5',
    'u': '#393b79', 'v': '#5254a3', 'w': '#6b6ecf', 'x': '#9c9ede',
    'y': '#637939', 'z': '#8ca252',
}


# ============== Visualization Functions ==============

def visualize_step0_original(X, y):
    """Visualize original time series."""
    fig, axes = plt.subplots(len(X), 1, figsize=(14, 3 * len(X)))
    if len(X) == 1:
        axes = [axes]

    for i, (series, label) in enumerate(zip(X, y)):
        axes[i].plot(series, 'b-', linewidth=1.5)
        axes[i].fill_between(range(len(series)), series, alpha=0.3)
        axes[i].set_title(f'Original Series - Class "{label}"', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Time Step')
        axes[i].set_ylabel('Value')
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('safe2_step0_original.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved: safe2_step0_original.png]")


def visualize_step1_normalized(X_normalized, y):
    """Visualize normalized time series."""
    fig, axes = plt.subplots(len(X_normalized), 1, figsize=(14, 3 * len(X_normalized)))
    if len(X_normalized) == 1:
        axes = [axes]

    for i, (series, label) in enumerate(zip(X_normalized, y)):
        axes[i].plot(series, 'k-', linewidth=1.5)
        axes[i].axhline(y=0, color='red', linestyle='--', alpha=0.5, label='mean=0')
        axes[i].fill_between(range(len(series)), series, alpha=0.3)
        axes[i].set_title(f'Normalized Series - Class "{label}"', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Time Step')
        axes[i].set_ylabel('Z-Score')
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('safe2_step1_normalized.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved: safe2_step1_normalized.png]")


def visualize_step2_symbols(X_normalized, all_symbols, y, alphabet_size):
    """Visualize symbol conversion."""
    breakpoints = stats.norm.ppf(np.linspace(0, 1, alphabet_size + 1)[1:-1])
    alphabet = 'abcdefghijklmnopqrstuvwxyz'[:alphabet_size]
    
    fig, axes = plt.subplots(len(X_normalized), 2, figsize=(18, 4 * len(X_normalized)))
    if len(X_normalized) == 1:
        axes = axes.reshape(1, -1)

    for i, (series, symbols, label) in enumerate(zip(X_normalized, all_symbols, y)):
        # LEFT: Time series with breakpoints
        ax = axes[i, 0]
        for j, (val, sym) in enumerate(zip(series, symbols)):
            ax.scatter(j, val, c=SYMBOL_COLORS.get(sym, '#333'), s=10, zorder=5)
        ax.plot(series, 'k-', linewidth=0.3, alpha=0.3, zorder=1)
        
        y_min, y_max = series.min() - 0.3, series.max() + 0.3
        for bp in breakpoints:
            ax.axhline(y=bp, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
        
        all_bounds = [y_min] + list(breakpoints) + [y_max]
        for k in range(len(alphabet)):
            color = SYMBOL_COLORS.get(alphabet[k], '#333')
            ax.axhspan(all_bounds[k], all_bounds[k+1], alpha=0.15, color=color)
            mid_y = (all_bounds[k] + all_bounds[k+1]) / 2
            ax.text(len(series) + 2, mid_y, f"'{alphabet[k]}'", fontsize=11, fontweight='bold', color=color, va='center')
        
        ax.set_title(f'Time Series with SAX Breakpoints - Class "{label}"', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Z-Score')
        ax.set_xlim(-2, len(series) + 8)
        ax.grid(True, alpha=0.3)
        
        # RIGHT: Symbol sequence
        ax = axes[i, 1]
        show_n = min(150, len(symbols))
        for j, sym in enumerate(symbols[:show_n]):
            ax.barh(0, 1, left=j, color=SYMBOL_COLORS.get(sym, '#333'), edgecolor='none', height=0.8)
        ax.set_title(f'Symbol Sequence (first {show_n} of {len(symbols)})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Position')
        ax.set_yticks([])
        ax.set_xlim(0, show_n)

    plt.tight_layout()
    plt.savefig('safe2_step2_symbols.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved: safe2_step2_symbols.png]")


def visualize_step3_words(all_symbols, all_words, word_length):
    """Visualize word extraction."""
    symbols = all_symbols[0]
    words = all_words[0]
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 8))

    # Top: Sliding window
    ax = axes[0]
    show_n = 40
    for j, sym in enumerate(symbols[:show_n]):
        ax.barh(0, 1, left=j, color=SYMBOL_COLORS.get(sym, '#333'), edgecolor='white', linewidth=0.3, height=0.6)
        ax.text(j + 0.5, 0, sym, ha='center', va='center', fontsize=8, fontweight='bold', color='white')

    for w in range(min(5, len(words))):
        ax.add_patch(plt.Rectangle((w, -0.5), word_length, 1.2, fill=False, edgecolor=plt.cm.tab10(w), linewidth=2.5))
        ax.text(w + word_length/2, -0.75, f'"{words[w]}"', ha='center', fontsize=8, color=plt.cm.tab10(w), fontweight='bold')

    ax.set_title(f'Word Extraction: sliding window (length={word_length})', fontsize=12, fontweight='bold')
    ax.set_xlabel('Position')
    ax.set_yticks([])
    ax.set_xlim(-1, show_n)
    ax.set_ylim(-1.1, 0.7)

    # Bottom: Word frequency
    ax = axes[1]
    word_counts = Counter(words)
    top_words = word_counts.most_common(20)
    words_labels = [w for w, _ in top_words]
    counts = [c for _, c in top_words]
    colors = [SYMBOL_COLORS.get(w[0], '#333') for w in words_labels]

    ax.barh(range(len(top_words)), counts, color=colors, edgecolor='white')
    ax.set_yticks(range(len(top_words)))
    ax.set_yticklabels(words_labels, fontfamily='monospace', fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Frequency')
    ax.set_title('Top 20 Most Frequent Words', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('safe2_step3_words.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved: safe2_step3_words.png]")


def visualize_step4_embeddings(embeddings, y, model):
    """Visualize embeddings."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Aggregate embeddings: mean over words → (samples, embedding_dim)
    emb_mean = np.mean(embeddings, axis=1)

    # Left: Embedding vectors (mean across words)
    ax = axes[0]
    for i, (emb, label) in enumerate(zip(emb_mean, y)):
        ax.plot(emb, label=f'Class {label}', linewidth=2, alpha=0.8)
    ax.set_title('Mean Embedding Vectors', fontsize=12, fontweight='bold')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Value')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Middle: Difference
    ax = axes[1]
    if len(emb_mean) >= 2:
        diff = emb_mean[0] - emb_mean[1]
        colors = ['green' if d > 0 else 'red' for d in diff]
        ax.bar(range(len(diff)), diff, color=colors, alpha=0.7, width=0.8)
        ax.axhline(y=0, color='black', linewidth=1)
        ax.set_title(f'Difference: Class {y[0]} - Class {y[1]}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Dimension')
        ax.set_ylabel('Difference')
        ax.grid(True, alpha=0.3)

    # Right: PCA
    ax = axes[2]
    if model is not None:
        words_list = list(model.wv.key_to_index.keys())
        word_vectors = np.array([model.wv[w] for w in words_list])
        
        if len(word_vectors) > 2:
            pca = PCA(n_components=2)
            word_vectors_2d = pca.fit_transform(word_vectors)
            colors = [SYMBOL_COLORS.get(w[0], '#333') for w in words_list]
            ax.scatter(word_vectors_2d[:, 0], word_vectors_2d[:, 1], c=colors, s=60, alpha=0.7, edgecolor='white')
            
            for idx, word in enumerate(words_list[:15]):
                ax.annotate(word, (word_vectors_2d[idx, 0], word_vectors_2d[idx, 1]), fontsize=7, fontfamily='monospace')
            
            ax.set_title('Word2Vec Embeddings (PCA)', fontsize=12, fontweight='bold')
            ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
            ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('safe2_step4_embeddings.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved: safe2_step4_embeddings.png]")


def print_summary(X, X_normalized, all_symbols, all_words, embeddings):
    """Print pipeline summary."""
    print("\n" + "=" * 70)
    print("SAFE2 PIPELINE SUMMARY")
    print("=" * 70)
    print(f"""
  Step 0: Original series         → Shape: {X.shape}
  Step 1: Normalization           → mean=0, std=1
  Step 2: _series_to_symbols()    → {len(all_symbols[0])} symbols
  Step 3: _extract_words()        → {len(all_words[0])} words
  Step 4: _word_embeddings()      → Shape: {embeddings.shape}

Generated: safe2_step0-4_*.png
""")


# ============== Main ==============

def main():
    print("=" * 70)
    print("SAFE2 TRANSFORMER PIPELINE TEST")
    print("=" * 70)

    # Load data
    loader = TimeSeriesLoader(dataset_path='../dataset', normalize=False)
    X_train, y_train = loader.load(DATASET, split='train')
    
    # Select samples
    unique_classes = np.unique(y_train)
    selected_indices = [np.where(y_train == cls)[0][0] for cls in unique_classes[:N_SAMPLES]]
    X = X_train[selected_indices]
    y = y_train[selected_indices]
    
    print(f"\nDataset: {DATASET}, Samples: {len(X)}, Length: {X.shape[1]}")

    # Create transformer
    transformer = SafeTransformer(
        word_length=WORD_LENGTH,
        alphabet_size=ALPHABET_SIZE,
        embedding_dim=EMBEDDING_DIM,
        verbose=False
    )

    # Step 0: Original
    print("\n[Step 0] Original series")
    visualize_step0_original(X, y)

    # Step 1: Normalize (using transformer._znormalize)
    print("[Step 1] _znormalize()")
    X_normalized = np.array([transformer._znormalize(s) for s in X])
    visualize_step1_normalized(X_normalized, y)

    # Step 2: Series to symbols (using transformer._series_to_symbols)
    print("[Step 2] _series_to_symbols()")
    all_symbols = [transformer._series_to_symbols(s) for s in X_normalized]
    visualize_step2_symbols(X_normalized, all_symbols, y, ALPHABET_SIZE)

    # Step 3: Extract words (using transformer._extract_words)
    print("[Step 3] _extract_words()")
    all_words = [transformer._extract_words(s) for s in all_symbols]
    visualize_step3_words(all_symbols, all_words, WORD_LENGTH)

    # Step 4: Word embeddings (using transformer._word_embeddings)
    print("[Step 4] _word_embeddings()")
    embeddings = transformer._word_embeddings(all_words)
    visualize_step4_embeddings(embeddings, y, transformer.model)

    # Summary
    print_summary(X, X_normalized, all_symbols, all_words, embeddings)


if __name__ == '__main__':
    main()
