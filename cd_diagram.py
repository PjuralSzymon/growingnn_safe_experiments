import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

import scikit_posthocs as sp
from scipy.stats import friedmanchisquare

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
df = pd.read_csv("results.csv").set_index("Dataset")

# Rank per dataset (higher = better)
ranks_per_dataset = df.rank(axis=1, ascending=False)

# Average ranks
avg_ranks = ranks_per_dataset.mean()

# ------------------------------------------------------------------
# Friedman test
# ------------------------------------------------------------------
stat, p = friedmanchisquare(*[df[c] for c in df.columns])
print(f"Friedman p-value: {p:.4g}")

# ------------------------------------------------------------------
# Nemenyi post-hoc test (on ranks)
# ------------------------------------------------------------------
nemenyi = sp.posthoc_nemenyi_friedman(ranks_per_dataset)

# ------------------------------------------------------------------
# Critical Difference diagram
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 3))

sp.critical_difference_diagram(
    ranks=avg_ranks,
    sig_matrix=nemenyi,
    ax=ax,
    label_fmt_left="{label} ({rank:.2f})",
    label_fmt_right="({rank:.2f}) {label}",
)

ax.set_title("Critical Difference Diagram (Friedman–Nemenyi)")
plt.tight_layout()
plt.show()
