"""
Test script to visualize each step of the SAFE preprocessing pipeline.

Shows how time series are processed using Simple SAX (NO PAA):
1. Original series
2. After normalization (z-score)
3. Direct symbol conversion (each point → symbol)
4. Word extraction from symbol sequence
5. Word embeddings (Word2Vec)
6. Final aggregated embedding
"""

import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from data_loader import TimeSeriesLoader
from safe import SAFE
from saxpy.znorm import znorm
from saxpy.alphabet import cuts_for_asize
import string

# ============== Configuration ==============
DATASET = 'Coffee'
N_SAMPLES = 3  # One per class (Coffee has 2 classes, so we'll get 2)
WORD_LENGTH = 6  # Length of words extracted from symbol sequence
ALPHABET_SIZE = 4  # {a, b, c, d}
STRIDE = 1  # Overlapping words
EMBEDDING_DIM = 50

# Get breakpoints and alphabet
BREAKPOINTS = cuts_for_asize(ALPHABET_SIZE)
ALPHABET = string.ascii_lowercase[:ALPHABET_SIZE]

# Color scheme for symbols
SYMBOL_COLORS = {
    'a': '#1f77b4',  # Blue (lowest values)
    'b': '#2ca02c',  # Green
    'c': '#ff7f0e',  # Orange
    'd': '#d62728',  # Red (highest values)
    'e': '#9467bd',
    'f': '#8c564b',
    'g': '#e377c2',
    'h': '#7f7f7f',
}

def point_to_symbol(value, breakpoints, alphabet):
    """Convert a single value to a symbol."""
    for i, bp in enumerate(breakpoints):
        if value < bp:
            return alphabet[i]
    return alphabet[-1]

def series_to_symbols(series, breakpoints, alphabet):
    """Convert entire series to symbol string."""
    return ''.join(point_to_symbol(v, breakpoints, alphabet) for v in series)

# ============== Load Data ==============
print("=" * 70)
print("SAFE PREPROCESSING PIPELINE - SIMPLE SAX (NO PAA)")
print("=" * 70)

loader = TimeSeriesLoader(dataset_path='../dataset', normalize=False)
X_train, y_train = loader.load(DATASET, split='train')

print(f"\nDataset: {DATASET}")
print(f"Total samples: {len(X_train)}")
print(f"Series length: {X_train.shape[1]}")
print(f"Classes: {np.unique(y_train)}")

# Select one sample per class
unique_classes = np.unique(y_train)
selected_indices = []
selected_labels = []

for cls in unique_classes[:N_SAMPLES]:
    idx = np.where(y_train == cls)[0][0]
    selected_indices.append(idx)
    selected_labels.append(cls)

X_selected = X_train[selected_indices]
y_selected = np.array(selected_labels)

print(f"\nSelected {len(selected_indices)} samples (one per class)")

# ============== STEP 1: Original Series ==============
print("\n" + "=" * 70)
print("STEP 1: ORIGINAL TIME SERIES")
print("=" * 70)

fig, axes = plt.subplots(len(X_selected), 1, figsize=(14, 3 * len(X_selected)))
if len(X_selected) == 1:
    axes = [axes]

for i, (series, label) in enumerate(zip(X_selected, y_selected)):
    print(f"\nSeries {i+1} (Class '{label}'):")
    print(f"  Length: {len(series)}")
    print(f"  Min: {series.min():.4f}, Max: {series.max():.4f}")
    print(f"  Mean: {series.mean():.4f}, Std: {series.std():.4f}")
    
    axes[i].plot(series, 'b-', linewidth=1.5)
    axes[i].fill_between(range(len(series)), series, alpha=0.3)
    axes[i].set_title(f'Original Series - Class "{label}"', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Time Step')
    axes[i].set_ylabel('Value')
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step1_original_series.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step1_original_series.png]")

# ============== STEP 2: Z-Normalized Series ==============
print("\n" + "=" * 70)
print("STEP 2: Z-NORMALIZED TIME SERIES")
print("=" * 70)

X_normalized = []
for i, series in enumerate(X_selected):
    normalized = znorm(series)
    X_normalized.append(normalized)
    
    print(f"\nSeries {i+1} (Class '{y_selected[i]}') after z-normalization:")
    print(f"  Mean: {normalized.mean():.6f} (should be ~0)")
    print(f"  Std: {normalized.std():.6f} (should be ~1)")

X_normalized = np.array(X_normalized)

# Show breakpoints on z-normalized data
fig, axes = plt.subplots(len(X_normalized), 1, figsize=(14, 4 * len(X_normalized)))
if len(X_normalized) == 1:
    axes = [axes]

for i, (series, label) in enumerate(zip(X_normalized, y_selected)):
    ax = axes[i]
    
    # Plot series
    ax.plot(series, 'k-', linewidth=1.5, zorder=5)
    
    # Fill regions for each symbol
    y_min, y_max = series.min() - 0.5, series.max() + 0.5
    prev_bp = y_min
    for j, bp in enumerate(list(BREAKPOINTS) + [y_max]):
        color = SYMBOL_COLORS[ALPHABET[min(j, len(ALPHABET)-1)]]
        ax.axhspan(prev_bp, bp, alpha=0.2, color=color, zorder=1)
        # Label the region
        mid_y = (prev_bp + bp) / 2
        ax.text(len(series) + 2, mid_y, f"'{ALPHABET[min(j, len(ALPHABET)-1)]}'", 
                fontsize=12, fontweight='bold', color=color, va='center')
        prev_bp = bp
    
    # Draw breakpoint lines
    for bp in BREAKPOINTS:
        ax.axhline(y=bp, color='gray', linestyle='--', linewidth=1, alpha=0.7, zorder=3)
    
    ax.axhline(y=0, color='red', linestyle='-', linewidth=2, alpha=0.5, label='Mean=0', zorder=4)
    ax.set_title(f'Z-Normalized Series with SAX Breakpoints - Class "{label}"', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Z-Score')
    ax.set_xlim(-2, len(series) + 10)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig('step2_normalized_with_breakpoints.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step2_normalized_with_breakpoints.png]")

# ============== STEP 3: Direct Symbol Conversion (Simple SAX - NO PAA) ==============
print("\n" + "=" * 70)
print("STEP 3: SIMPLE SAX - DIRECT SYMBOL CONVERSION (NO PAA)")
print("=" * 70)
print(f"\nSimple SAX Parameters:")
print(f"  Alphabet size: {ALPHABET_SIZE} → symbols: {ALPHABET}")
print(f"  Breakpoints: {[f'{bp:.2f}' for bp in BREAKPOINTS]}")
print(f"\n  ⚠️  NO PAA dimensionality reduction!")
print(f"  Each of the {X_normalized.shape[1]} time points → 1 symbol")

all_symbol_strings = []
for i, series in enumerate(X_normalized):
    symbol_string = series_to_symbols(series, BREAKPOINTS, ALPHABET)
    all_symbol_strings.append(symbol_string)
    
    print(f"\nSeries {i+1} (Class '{y_selected[i]}'):")
    print(f"  Original length: {len(series)} points")
    print(f"  Symbol string length: {len(symbol_string)} symbols (same!)")
    print(f"  First 50 symbols: {symbol_string[:50]}...")
    print(f"  Symbol distribution:")
    for sym in ALPHABET:
        count = symbol_string.count(sym)
        pct = 100 * count / len(symbol_string)
        print(f"    '{sym}': {count} ({pct:.1f}%)")

# Visualize the conversion process
fig, axes = plt.subplots(3, 1, figsize=(16, 10))

series = X_normalized[0]
symbols = all_symbol_strings[0]

# Top: Normalized series with color-coded points
ax = axes[0]
for j, (val, sym) in enumerate(zip(series, symbols)):
    ax.scatter(j, val, c=SYMBOL_COLORS[sym], s=15, zorder=5)
ax.plot(series, 'k-', linewidth=0.5, alpha=0.3, zorder=1)

# Add breakpoint lines
for bp in BREAKPOINTS:
    ax.axhline(y=bp, color='gray', linestyle='--', linewidth=1, alpha=0.5)

# Legend
patches = [mpatches.Patch(color=SYMBOL_COLORS[s], label=f"'{s}'") for s in ALPHABET]
ax.legend(handles=patches, loc='upper right', ncol=len(ALPHABET), fontsize=10)
ax.set_title('Z-Normalized Series with Color-Coded Symbols (each point → symbol)', fontsize=12, fontweight='bold')
ax.set_xlabel('Time Step')
ax.set_ylabel('Z-Score')
ax.grid(True, alpha=0.3)

# Middle: Symbol sequence as colored blocks (first 100)
ax = axes[1]
show_n = min(100, len(symbols))
for j, sym in enumerate(symbols[:show_n]):
    ax.barh(0, 1, left=j, color=SYMBOL_COLORS[sym], edgecolor='white', linewidth=0.3, height=0.8)

ax.set_title(f'Symbol Sequence (first {show_n} of {len(symbols)} symbols)', fontsize=12, fontweight='bold')
ax.set_xlabel('Position')
ax.set_yticks([])
ax.set_xlim(0, show_n)

# Bottom: Zoomed view with labels
ax = axes[2]
zoom_n = 30
for j, sym in enumerate(symbols[:zoom_n]):
    ax.barh(0, 1, left=j, color=SYMBOL_COLORS[sym], edgecolor='white', linewidth=0.5, height=0.8)
    ax.text(j + 0.5, 0, sym, ha='center', va='center', fontsize=10, fontweight='bold', color='white')

ax.set_title(f'Symbol Sequence (zoomed: first {zoom_n} symbols)', fontsize=12, fontweight='bold')
ax.set_xlabel('Position')
ax.set_yticks([])
ax.set_xlim(0, zoom_n)

plt.tight_layout()
plt.savefig('step3_symbol_conversion.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step3_symbol_conversion.png]")

# ============== STEP 4: Word Extraction ==============
print("\n" + "=" * 70)
print("STEP 4: WORD EXTRACTION FROM SYMBOL SEQUENCE")
print("=" * 70)
print(f"\nWord Extraction Parameters:")
print(f"  Word length: {WORD_LENGTH}")
print(f"  Stride: {STRIDE} (overlapping)")

def extract_words(symbol_string, word_length, stride, numerosity_reduction=True):
    """Extract words from symbol string."""
    words = []
    for i in range(0, len(symbol_string) - word_length + 1, stride):
        word = symbol_string[i:i + word_length]
        words.append(word)
    
    if numerosity_reduction:
        reduced = [words[0]]
        for w in words[1:]:
            if w != reduced[-1]:
                reduced.append(w)
        return reduced, words
    return words, words

all_words = []
all_words_full = []
for i, sym_str in enumerate(all_symbol_strings):
    words_reduced, words_full = extract_words(sym_str, WORD_LENGTH, STRIDE)
    all_words.append(words_reduced)
    all_words_full.append(words_full)
    
    print(f"\nSeries {i+1} (Class '{y_selected[i]}'):")
    print(f"  Symbol string length: {len(sym_str)}")
    print(f"  Words before numerosity reduction: {len(words_full)}")
    print(f"  Words after numerosity reduction: {len(words_reduced)}")
    print(f"  Unique words: {len(set(words_reduced))}")
    print(f"  First 15 words: {words_reduced[:15]}")

# Visualize word extraction
fig, axes = plt.subplots(3, 1, figsize=(16, 10))

symbols = all_symbol_strings[0]
words = all_words[0]

# Top: Show sliding window extraction
ax = axes[0]
show_pos = 10
for j, sym in enumerate(symbols[:50]):
    ax.barh(0, 1, left=j, color=SYMBOL_COLORS[sym], edgecolor='white', linewidth=0.3, height=0.6)
    if j < 30:
        ax.text(j + 0.5, 0, sym, ha='center', va='center', fontsize=9, fontweight='bold', color='white')

# Highlight word windows
colors_window = plt.cm.Set2(np.linspace(0, 1, 5))
for w in range(5):
    start = w * STRIDE
    ax.add_patch(plt.Rectangle((start, -0.5), WORD_LENGTH, 1.2, 
                                fill=False, edgecolor=colors_window[w], linewidth=3))
    word = symbols[start:start+WORD_LENGTH]
    ax.text(start + WORD_LENGTH/2, -0.8, f'"{word}"', ha='center', fontsize=10, 
            color=colors_window[w], fontweight='bold')

ax.set_title(f'Word Extraction: Sliding Window (length={WORD_LENGTH}, stride={STRIDE})', fontsize=12, fontweight='bold')
ax.set_xlabel('Position in Symbol Sequence')
ax.set_yticks([])
ax.set_xlim(-1, 35)
ax.set_ylim(-1.2, 0.8)

# Middle: Word sequence (colored by first letter)
ax = axes[1]
for j, word in enumerate(words[:50]):
    color = SYMBOL_COLORS[word[0]]
    ax.barh(0, 1, left=j, color=color, edgecolor='white', linewidth=0.5, height=0.8, alpha=0.7)

ax.set_title(f'Word Sequence After Numerosity Reduction (first 50 of {len(words)} words)', fontsize=12, fontweight='bold')
ax.set_xlabel('Word Position')
ax.set_yticks([])
ax.set_xlim(0, 50)

# Bottom: Word frequency
ax = axes[2]
from collections import Counter
word_counts = Counter(words)
top_words = word_counts.most_common(20)

words_labels = [w for w, _ in top_words]
counts = [c for _, c in top_words]
colors = [SYMBOL_COLORS[w[0]] for w in words_labels]

bars = ax.barh(range(len(top_words)), counts, color=colors, edgecolor='white')
ax.set_yticks(range(len(top_words)))
ax.set_yticklabels(words_labels, fontfamily='monospace', fontsize=10)
ax.invert_yaxis()
ax.set_xlabel('Frequency')
ax.set_title('Top 20 Most Frequent Words', fontsize=12, fontweight='bold')

for i, (bar, count) in enumerate(zip(bars, counts)):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
            str(count), va='center', fontsize=9)

plt.tight_layout()
plt.savefig('step4_word_extraction.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step4_word_extraction.png]")

# ============== STEP 5: Word Embeddings ==============
print("\n" + "=" * 70)
print("STEP 5: WORD EMBEDDINGS (Word2Vec)")
print("=" * 70)

# Create and fit SAFE with new API
safe = SAFE(
    word_length=WORD_LENGTH,
    alphabet_size=ALPHABET_SIZE,
    stride=STRIDE,
    embedding_dim=EMBEDDING_DIM,
    aggregation='mean',
    verbose=False
)

safe.fit(X_normalized)

print(f"\nVocabulary size: {len(safe.vocabulary_)}")
print(f"Embedded words: {len(safe.word2vec_.wv)}")
print(f"Embedding dimension: {EMBEDDING_DIM}")

# Show some word embeddings
print(f"\nSample word embeddings (showing 5 dimensions):")
sample_words = list(safe.vocabulary_)[:8]
for word in sample_words:
    if word in safe.word2vec_.wv:
        emb = safe.word2vec_.wv[word]
        print(f"  '{word}' → [{emb[0]:+.3f}, {emb[1]:+.3f}, {emb[2]:+.3f}, {emb[3]:+.3f}, {emb[4]:+.3f}, ...]")

# Visualize embeddings
from sklearn.decomposition import PCA

words_list = list(safe.word2vec_.wv.key_to_index.keys())
word_vectors = np.array([safe.word2vec_.wv[w] for w in words_list])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: PCA visualization
if len(word_vectors) > 2:
    pca = PCA(n_components=2)
    word_vectors_2d = pca.fit_transform(word_vectors)
    
    ax = axes[0]
    colors = [SYMBOL_COLORS.get(w[0], '#333333') for w in words_list]
    ax.scatter(word_vectors_2d[:, 0], word_vectors_2d[:, 1], c=colors, s=100, alpha=0.7, edgecolor='white')
    
    # Label words
    for i, word in enumerate(words_list[:25]):
        ax.annotate(word, (word_vectors_2d[i, 0], word_vectors_2d[i, 1]), 
                   fontsize=8, alpha=0.9, fontfamily='monospace',
                   xytext=(5, 5), textcoords='offset points')
    
    ax.set_title('Word Embeddings (PCA → 2D)\nColored by first symbol', fontsize=12, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax.grid(True, alpha=0.3)

# Right: Embedding heatmap for sample words
ax = axes[1]
sample_words = list(safe.vocabulary_)[:15]
sample_vectors = np.array([safe.word2vec_.wv[w] for w in sample_words if w in safe.word2vec_.wv])
sample_words = [w for w in sample_words if w in safe.word2vec_.wv]

im = ax.imshow(sample_vectors[:, :20], aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_yticks(range(len(sample_words)))
ax.set_yticklabels(sample_words, fontfamily='monospace', fontsize=10)
ax.set_xlabel('Embedding Dimension (first 20)')
ax.set_title('Word Embedding Vectors (Heatmap)', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=ax, label='Value')

plt.tight_layout()
plt.savefig('step5_word_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step5_word_embeddings.png]")

# ============== STEP 6: Final Aggregated Embeddings ==============
print("\n" + "=" * 70)
print("STEP 6: FINAL AGGREGATED EMBEDDINGS")
print("=" * 70)

final_embeddings = safe.transform(X_normalized)

print(f"\nFinal embedding shape: {final_embeddings.shape}")
print(f"  {final_embeddings.shape[0]} samples × {final_embeddings.shape[1]} dimensions")

for i, (emb, label) in enumerate(zip(final_embeddings, y_selected)):
    print(f"\nSeries {i+1} (Class '{label}'):")
    print(f"  Embedding: [{emb[0]:+.3f}, {emb[1]:+.3f}, ..., {emb[-1]:+.3f}]")
    print(f"  Norm: {np.linalg.norm(emb):.3f}")

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Left: Embedding vectors as lines
ax = axes[0]
for i, (emb, label) in enumerate(zip(final_embeddings, y_selected)):
    ax.plot(emb, label=f'Class {label}', linewidth=2, alpha=0.8)
ax.set_title('Final Embedding Vectors', fontsize=12, fontweight='bold')
ax.set_xlabel('Dimension')
ax.set_ylabel('Value')
ax.legend()
ax.grid(True, alpha=0.3)

# Middle: Embedding difference
ax = axes[1]
if len(final_embeddings) >= 2:
    diff = final_embeddings[0] - final_embeddings[1]
    colors = ['green' if d > 0 else 'red' for d in diff]
    ax.bar(range(len(diff)), diff, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_title(f'Embedding Difference\n(Class {y_selected[0]} - Class {y_selected[1]})', 
                fontsize=12, fontweight='bold')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Difference')
    ax.grid(True, alpha=0.3)

# Right: Similarity matrix
ax = axes[2]
from scipy.spatial.distance import cosine
n = len(final_embeddings)
similarity_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        similarity_matrix[i, j] = 1 - cosine(final_embeddings[i], final_embeddings[j])

im = ax.imshow(similarity_matrix, cmap='RdYlGn', vmin=0, vmax=1)
ax.set_title('Cosine Similarity Matrix', fontsize=12, fontweight='bold')
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels([f'Class {l}' for l in y_selected], fontsize=10)
ax.set_yticklabels([f'Class {l}' for l in y_selected], fontsize=10)
plt.colorbar(im, ax=ax, label='Cosine Similarity')

for i in range(n):
    for j in range(n):
        ax.text(j, i, f'{similarity_matrix[i, j]:.2f}', 
                ha='center', va='center', fontsize=12, fontweight='bold',
                color='white' if similarity_matrix[i, j] > 0.5 else 'black')

plt.tight_layout()
plt.savefig('step6_final_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved: step6_final_embeddings.png]")

# ============== SUMMARY ==============
print("\n" + "=" * 70)
print("SIMPLE SAX PIPELINE SUMMARY")
print("=" * 70)
print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│  SIMPLE SAX PREPROCESSING (NO PAA)                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. ORIGINAL SERIES                                                 │
│     └─ Shape: ({len(X_selected)}, {X_selected.shape[1]})                                           │
│     └─ Raw numeric time series values                               │
│                                                                     │
│                         ↓ z-normalization                           │
│                                                                     │
│  2. NORMALIZED SERIES                                               │
│     └─ Shape: ({len(X_normalized)}, {X_normalized.shape[1]})                                           │
│     └─ Mean = 0, Std = 1 (required for SAX breakpoints)             │
│                                                                     │
│                    ↓ SIMPLE SAX (NO PAA!)                           │
│                    ↓ Each point → symbol                            │
│                                                                     │
│  3. SYMBOL SEQUENCE                                                 │
│     └─ Length: {len(all_symbol_strings[0])} symbols (SAME as original!)                 │
│     └─ Alphabet: {ALPHABET} (size={ALPHABET_SIZE})                              │
│     └─ Example: "{all_symbol_strings[0][:20]}..."                │
│                                                                     │
│                    ↓ Sliding window extraction                      │
│                                                                     │
│  4. WORD SEQUENCE                                                   │
│     └─ Word length: {WORD_LENGTH}                                              │
│     └─ Words: {len(all_words[0])} (after numerosity reduction)                  │
│     └─ Vocabulary: {len(safe.vocabulary_)} unique words                              │
│                                                                     │
│                    ↓ Word2Vec embedding                             │
│                                                                     │
│  5. WORD EMBEDDINGS                                                 │
│     └─ Each word → {EMBEDDING_DIM}-dimensional vector                         │
│     └─ Similar patterns → similar vectors                           │
│                                                                     │
│                    ↓ Mean aggregation                               │
│                                                                     │
│  6. FINAL EMBEDDING                                                 │
│     └─ Shape: {final_embeddings.shape}                                          │
│     └─ One {EMBEDDING_DIM}-dim vector per time series                         │
│     └─ Ready for classification!                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

Generated visualizations:
  • step1_original_series.png
  • step2_normalized_with_breakpoints.png
  • step3_symbol_conversion.png
  • step4_word_extraction.png
  • step5_word_embeddings.png
  • step6_final_embeddings.png
""")
