# MallCustomerSegmentation
# Mall Customer Segmentation

Unsupervised machine learning project that segments mall customers into meaningful groups using **K-Means** and **Hierarchical (Agglomerative) Clustering**.

---

## Overview

Given a dataset of mall customers (age, annual income, spending score, gender), the goal is to discover natural groupings without any pre-existing labels. These segments can then be used to tailor marketing strategies, product recommendations, or service offerings to each customer type.

---

## Dataset

- **Source:** [Mall Customers Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) (Kaggle)
- **Features used:** Age, Annual Income (k$), Spending Score (1–100)
- **Size:** 200 customers

> If the CSV is not found, the script automatically generates a reproducible synthetic dataset with the same statistical structure.

---

## Methods

### 1. Exploratory Data Analysis
- Pairplot coloured by gender to spot natural groupings before modelling

### 2. Feature Scaling
- `StandardScaler` applied to bring all features to mean = 0, std = 1
- Required because distance-based algorithms are sensitive to feature scale

### 3. Choosing the Optimal K
Two diagnostic tools used together:

| Method | What it measures |
|---|---|
| **Elbow Method** | Inertia (WCSS) vs K — look for the "elbow" |
| **Silhouette Score** | How well each point fits its cluster — higher is better |

### 4. K-Means Clustering
- Fitted on all three features (Age, Income, SpendingScore)
- Cluster profiles interpreted via mean feature values per cluster
- Silhouette plot generated to assess individual point quality

### 5. Hierarchical (Agglomerative) Clustering
- Ward linkage used for compact, equally-sized clusters
- Dendrogram visualised and compared across four linkage methods (Ward, Complete, Average, Single)
- Fitted with the same K as KMeans for a fair comparison

### 6. Model Comparison
- Side-by-side scatter plots (Income vs Spending Score)
- Contingency table to map cluster correspondences between models
- **Adjusted Rand Index (ARI)** to quantify agreement between the two algorithms

### 7. Automatic K Selection from Dendrogram
- Largest gap between consecutive merge distances used to suggest K without pre-specifying it

---

## Results

The two algorithms largely agreed on the cluster structure (high ARI), identifying segments such as:

- **High income, low spending** — wealthy but conservative shoppers
- **High income, high spending** — the most valuable customer group
- **Low income, high spending** — enthusiastic shoppers with budget constraints
- **Low income, low spending** — price-sensitive, minimal engagement
- **Middle income, average spending** — the broad middle segment

---

## Project Structure

```
mall_customer_segmentation.py   ← main script
README.md
data/
  Mall_Customers.csv            ← place dataset here
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

---

## Usage

```bash
python mall_customer_segmentation.py
```

Place `Mall_Customers.csv` inside a `data/` folder, or the script will run on synthetic data automatically.

---

## Key Concepts Covered

- Unsupervised learning / clustering
- Feature scaling (StandardScaler)
- Elbow method & silhouette analysis
- K-Means algorithm
- Agglomerative hierarchical clustering & dendrograms
- Linkage methods (Ward, Complete, Average, Single)
- Adjusted Rand Index (ARI)
