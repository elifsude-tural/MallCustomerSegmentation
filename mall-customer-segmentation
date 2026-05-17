import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples

from scipy.cluster.hierarchy import dendrogram, linkage

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 100


try:
    df = pd.read_csv(r'C:\Users\ASUS\Desktop\AI201\Mall_Customers.csv')
    df.rename(columns={
        'Annual Income (k$)' : 'Income',
        'Spending Score (1-100)' : 'SpendingScore'
    }, inplace=True)
    df.drop(columns=['CustomerID'], inplace=True)
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
    print('Loaded from CSV.')
except FileNotFoundError:
    # Synthetic version with the same statistical fingerprint as the real dataset.
    rng = np.random.default_rng(42)
    n = 200
    age        = rng.integers(18, 70, n)
    income     = rng.integers(15, 140, n)
    # Spending score has a weak negative correlation with income to mimic real data.
    spend_base = 100 - 0.4 * income + rng.normal(0, 18, n)
    spend      = np.clip(spend_base, 1, 100).astype(int)
    gender     = rng.integers(0, 2, n)
    df = pd.DataFrame({'Gender': gender, 'Age': age, 'Income': income, 'SpendingScore': spend})
    print("CSV not found — using synthetic data with identical structure.")

print(f"\nDataset shape: {df.shape}")
print(df.describe())

print("Missing values per column:")
print(df.isnull().sum())


# to spot natural groupings before any modelling.
sns.pairplot(df, hue='Gender', palette={0: 'steelblue', 1: 'salmon'},
             plot_kws={'alpha': 0.6}, diag_kind='kde')
plt.suptitle('Pairwise Feature Relationships', y=1.02, fontsize=14)
plt.show()


features = ['Age', 'Income', 'SpendingScore']
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)   # fit: learn mean/std; transform: apply it
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

print("After scaling — mean and std per feature:")
print(X_scaled_df.describe().loc[['mean', 'std']].round(4))

# ── 4. CHOOSING THE OPTIMAL K ─────────────────────────────────────────────────
# Run KMeans for K = 2 … 10, recording inertia and silhouette score at each step.
#   • Inertia (WCSS): total squared distance of each point to its centroid.
#     Lower is better, but always decreases with K — use the "elbow" to choose.
#   • Silhouette score: measures how well each point sits in its own cluster
#     vs the nearest neighbouring cluster. Range: [-1, 1], higher is better.

inertia_values = []
silhouette_values = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k,
                n_init=10,        # run 10 random initialisations, keep the best
                random_state=42)  # fixed seed for reproducibility
    labels = km.fit_predict(X_scaled)
    inertia_values.append(km.inertia_)
    silhouette_values.append(silhouette_score(X_scaled, labels))

# Plot the Elbow curve and Silhouette scores side by side.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(k_range, inertia_values, marker='o', color='steelblue',
             linestyle='--', markerfacecolor='crimson', markersize=8)
axes[0].set_title('Elbow Method — Inertia vs K', fontsize=13)
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia (WCSS)')
axes[0].set_xticks(list(k_range))
axes[0].grid(True, alpha=0.3)

axes[1].plot(k_range, silhouette_values, marker='s', color='darkorange',
             linestyle='--', markerfacecolor='purple', markersize=8)
axes[1].set_title('Silhouette Score vs K', fontsize=13)
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_xticks(list(k_range))
axes[1].grid(True, alpha=0.3)

plt.suptitle('Choosing the Optimal K', fontsize=15, y=1.02)
plt.tight_layout()
plt.show()

# Select the K with the highest silhouette score.
# np.argmax returns the index of the maximum value;
# adding k_range.start converts the index back to a K value.
best_k = k_range.start + np.argmax(silhouette_values)
print(f"Best K by silhouette score: {best_k}  (score = {max(silhouette_values):.4f})")

# ── 5. K-MEANS CLUSTERING ─────────────────────────────────────────────────────
OPTIMAL_K = best_k   # change this if the elbow/silhouette plots suggest otherwise

kmeans = KMeans(n_clusters=OPTIMAL_K, n_init=10, random_state=42)
df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

print(f"K-Means fitted with K={OPTIMAL_K}")
print(f"Final inertia : {kmeans.inertia_:.2f}")
print(f"Silhouette    : {silhouette_score(X_scaled, df['KMeans_Cluster']):.4f}\n")
print("Cluster sizes:")
print(df['KMeans_Cluster'].value_counts().sort_index())

palette = sns.color_palette('Set2', OPTIMAL_K)

# Refit on the 2-feature subset (Income + SpendingScore) for a clean 2D scatter.
# The main model uses 3 features and lives in 3D space; projecting it directly
# onto 2 axes distorts the cluster boundaries.
# A separate 2D model + inverse_transform gives us centroid positions in the
# original (unscaled) coordinate system for accurate plot placement.
X2 = df[['Income', 'SpendingScore']].copy()
scaler2 = StandardScaler()
X2_scaled = scaler2.fit_transform(X2)
km2 = KMeans(n_clusters=OPTIMAL_K, n_init=10, random_state=42)
labels_2d = km2.fit_predict(X2_scaled)
centroids_orig = scaler2.inverse_transform(km2.cluster_centers_)

plt.figure(figsize=(9, 6))
for i in range(OPTIMAL_K):
    # Boolean mask: select only the points belonging to cluster i.
    mask = labels_2d == i
    plt.scatter(df['Income'][mask], df['SpendingScore'][mask],
                color=palette[i], label=f'Cluster {i}', s=70, alpha=0.75, edgecolors='white')

plt.scatter(centroids_orig[:, 0], centroids_orig[:, 1],
            s=280, c='black', marker='X', zorder=5, label='Centroids')

plt.title(f'K-Means Clusters (K={OPTIMAL_K}) — Income vs Spending Score', fontsize=13)
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1–100)')
plt.legend()
plt.tight_layout()
plt.show()

# ── 6. CLUSTER PROFILES ───────────────────────────────────────────────────────
# Compute the mean of each feature per cluster to give each cluster a
# human-readable identity (e.g. "young, low-income, high-spender").
profile = df.groupby('KMeans_Cluster')[features].mean().round(1)
profile['Count'] = df['KMeans_Cluster'].value_counts().sort_index()
print("Cluster Profiles (mean feature values):")
print(profile)

# Bar chart using z-scored means so all three features are on the same scale.
# Values above 0 = above average; below 0 = below average.
profile_scaled = X_scaled_df.copy()
profile_scaled['KMeans_Cluster'] = df['KMeans_Cluster'].values
means = profile_scaled.groupby('KMeans_Cluster')[features].mean()

means.T.plot(kind='bar', figsize=(10, 5), colormap='Set2', edgecolor='black', linewidth=0.6)
plt.title('Cluster Profiles — Standardised Feature Means', fontsize=13)
plt.xlabel('Feature')
plt.ylabel('Mean (z-score)')
plt.xticks(rotation=0)
plt.legend(title='Cluster', bbox_to_anchor=(1.01, 1), loc='upper left')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')  # reference line at 0 (= global mean)
plt.tight_layout()
plt.show()

# ── 7. SILHOUETTE PLOT ────────────────────────────────────────────────────────
# Shows the silhouette coefficient of every individual point.
#   • Wide blade  → point sits firmly inside its cluster (good).
#   • Narrow blade → point is near a cluster boundary (uncertain).
#   • Negative     → point may be assigned to the wrong cluster.
# The red dashed line marks the overall average silhouette score.
sample_silhouette_values = silhouette_samples(X_scaled, df['KMeans_Cluster'])
avg_silhouette = silhouette_score(X_scaled, df['KMeans_Cluster'])

fig, ax = plt.subplots(figsize=(9, 5))
y_lower = 10

for i in range(OPTIMAL_K):
    ith_silhouette_values = sample_silhouette_values[df['KMeans_Cluster'] == i]
    ith_silhouette_values.sort()
    size = ith_silhouette_values.shape[0]
    y_upper = y_lower + size
    color = palette[i]
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_silhouette_values,
                     facecolor=color, edgecolor=color, alpha=0.75)
    ax.text(-0.05, y_lower + 0.5 * size, f'Cluster {i}')
    y_lower = y_upper + 10  # leave a gap between cluster blocks

ax.axvline(x=avg_silhouette, color='red', linestyle='--', label=f'Avg = {avg_silhouette:.3f}')
ax.set_title(f'Silhouette Plot — K-Means (K={OPTIMAL_K})', fontsize=13)
ax.set_xlabel('Silhouette Coefficient')
ax.set_ylabel('Cluster')
ax.set_yticks([])
ax.legend()
plt.tight_layout()
plt.show()

# ── 8. HIERARCHICAL (AGGLOMERATIVE) CLUSTERING ────────────────────────────────
# Build the full linkage matrix using Ward's method, which minimises the
# increase in within-cluster variance at each merge step.
Z = linkage(X_scaled, method='ward')

plt.figure(figsize=(14, 6))
dendrogram(
    Z,
    truncate_mode='lastp',   # show only the last p merged clusters
    p=30,
    leaf_rotation=90,
    leaf_font_size=10,
    show_contracted=True,    # show cluster sizes in parentheses for hidden nodes
    color_threshold=0.7 * max(Z[:, 2])
)
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage, truncated)', fontsize=13)
plt.xlabel('Sample index (or cluster size in brackets)')
plt.ylabel('Distance')
plt.tight_layout()
plt.show()

# Compare the effect of different linkage methods on dendrogram structure.
linkage_methods = ['ward', 'complete', 'average', 'single']
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
axes = axes.flatten()   # convert 2-D axes array to 1-D for easy iteration

for ax, method in zip(axes, linkage_methods):
    Z_m = linkage(X_scaled, method=method)
    dendrogram(
        Z_m,
        truncate_mode='lastp',
        p=20,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        ax=ax,
        color_threshold=0.6 * max(Z_m[:, 2])
    )
    ax.set_title(f'Linkage: {method.capitalize()}', fontsize=12)
    ax.set_xlabel('')
    ax.set_ylabel('Distance')

plt.suptitle('Effect of Linkage Method on Dendrogram Structure', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# Fit Agglomerative Clustering with the same K as KMeans for a fair comparison.
# No random_state needed — agglomerative clustering is deterministic.
agg = AgglomerativeClustering(n_clusters=OPTIMAL_K, linkage='ward')
df['Hierarchical_Cluster'] = agg.fit_predict(X_scaled)

print(f"Hierarchical Clustering — {OPTIMAL_K} clusters (Ward linkage)")
print(f"Silhouette score: {silhouette_score(X_scaled, df['Hierarchical_Cluster']):.4f}\n")
print("Cluster sizes:")
print(df['Hierarchical_Cluster'].value_counts().sort_index())

# ── 9. K-MEANS vs HIERARCHICAL — SIDE-BY-SIDE ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, col, title in zip(axes,
                           ['KMeans_Cluster', 'Hierarchical_Cluster'],
                           ['K-Means', 'Hierarchical (Ward)']):
    for i in range(OPTIMAL_K):
        mask = df[col] == i
        ax.scatter(df['Income'][mask], df['SpendingScore'][mask],
                   color=palette[i], label=f'Cluster {i}',
                   s=70, alpha=0.75, edgecolors='white')
    ax.set_title(f'{title} (K={OPTIMAL_K})', fontsize=12)
    ax.set_xlabel('Annual Income (k$)')
    ax.set_ylabel('Spending Score')
    ax.legend()

plt.suptitle('K-Means vs Hierarchical Clustering', fontsize=14)
plt.tight_layout()
plt.show()

# ── 10. AGREEMENT BETWEEN THE TWO ALGORITHMS ──────────────────────────────────
# Cluster label numbers are assigned independently by each algorithm,
# so "Cluster 0" in KMeans may correspond to "Cluster 3" in Hierarchical.
# The contingency table makes these correspondences visible.
contingency = pd.crosstab(
    df['KMeans_Cluster'],
    df['Hierarchical_Cluster'],
    rownames=['K-Means'],
    colnames=['Hierarchical']
)
print("Contingency table of cluster assignments:")
print(contingency)

# Adjusted Rand Index (ARI): measures agreement between two clustering solutions.
#   1.0 = perfect agreement, 0.0 = random, negative = worse than random.
# "Adjusted" corrects for agreement that would occur by chance alone.
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(df['KMeans_Cluster'], df['Hierarchical_Cluster'])
print(f"\nAdjusted Rand Index: {ari:.4f}  (1.0 = perfect agreement)")

plt.figure(figsize=(6, 4))
sns.heatmap(contingency, annot=True, fmt='d', cmap='YlOrRd', linewidths=0.5)
plt.title('Agreement Between K-Means and Hierarchical Clusters', fontsize=12)
plt.tight_layout()
plt.show()

# ── 11. CHOOSING K FROM THE DENDROGRAM (NO PRE-SPECIFIED K) ───────────────────
# One key advantage of hierarchical clustering: K can be decided after fitting.
# Strategy: find the largest gap between consecutive merge distances at the top
# of the tree — a big jump means those two clusters were very different, so we
# cut just before that merge.
last_merges = Z[-10:, 2]          # merge distances for the last 10 merges
gaps = np.diff(last_merges)       # differences between successive merge distances
best_cut_idx = np.argmax(gaps)    # index of the largest gap
suggested_k = len(last_merges) - best_cut_idx

print(f"Last 10 merge distances: {last_merges.round(3)}")
print(f"Gaps between consecutive merges: {gaps.round(3)}")
print(f"\nLargest gap detected at position {best_cut_idx}")
print(f"Suggested K from dendrogram analysis: {suggested_k}")

# Visualise merge distances to confirm the chosen cut point.
# The vertical green line is placed at best_cut_idx + 0.5 (between two steps)
# to clearly show which merges are kept and which are cut.
fig, ax = plt.subplots(figsize=(8, 4))
x_ticks = range(len(last_merges))
ax.plot(x_ticks, last_merges, marker='o', color='steelblue', linestyle='--',
        markerfacecolor='crimson', markersize=8, label='Merge distance')
ax.axvline(x=best_cut_idx + 0.5, color='green', linestyle=':', linewidth=2,
           label=f'Suggested cut → K={suggested_k}')
ax.set_title('Last 10 Merge Distances — Choosing Cut Height', fontsize=12)
ax.set_xlabel('Merge step (from bottom of tree)')
ax.set_ylabel('Distance')
ax.legend()
plt.tight_layout()
plt.show()
