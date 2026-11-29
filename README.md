<div align="center">

# 💳 Credit Card Anomaly Detection & Customer Clustering

**Unsupervised Machine Learning • Fraud Anomaly Exploration • DBSCAN • PCA**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange?logo=jupyter)](https://jupyter.org/)
[![Unsupervised Learning](https://img.shields.io/badge/ML-Unsupervised-purple)](https://scikit-learn.org/stable/)

</div>

---

## 📖 Overview

This repository explores unsupervised machine-learning methods for **anomaly detection in credit-card transactions** and **density-based customer segmentation**.

The notebook contains two analytical tracks:

1. **Credit-card transaction anomaly exploration** — exploratory data analysis, Isolation Forest, Local Outlier Factor (LOF), and cosine-similarity-based transaction search using a highly imbalanced transaction dataset.
2. **Customer segmentation with DBSCAN** — preprocessing the CC GENERAL customer dataset, standardizing features, reducing dimensionality with PCA, clustering customers using DBSCAN, and studying how `eps` affects clusters and noise.

The project is educational and exploratory. An algorithmically identified anomaly is **not automatically fraudulent** and should be treated as a candidate for further investigation.

---

## ✨ Project Highlights

- Exploratory analysis of **284,807 credit-card transactions**
- Fraud class imbalance analysis
- Transaction amount distribution and log transformation
- Correlation and fraud-feature visualizations
- Isolation Forest anomaly detection
- Local Outlier Factor (LOF)
- Cosine similarity search for similar transactions
- PCA-based dimensionality reduction
- DBSCAN customer clustering
- DBSCAN parameter sensitivity analysis
- Visualization of clusters and noise points

---

## 🧭 Workflow

```mermaid
flowchart TD
    A[Load Datasets] --> B[Exploratory Data Analysis]
    B --> C[Transaction Dataset]
    B --> D[CC GENERAL Customer Dataset]

    C --> E[Fraud Imbalance & Feature Analysis]
    E --> F[Feature Scaling]
    F --> G[Isolation Forest]
    F --> H[Local Outlier Factor]
    F --> I[Cosine Similarity Search]

    D --> J[Missing Value Handling]
    J --> K[Standardization]
    K --> L[PCA: 2 Components]
    L --> M[DBSCAN Clustering]
    M --> N[Cluster and Noise Visualization]
    N --> O[eps Sensitivity Analysis]
```

---

## 🗂️ Datasets

### 1. Credit Card Fraud Detection

The transaction dataset contains anonymized transaction features, transaction time, transaction amount, and a binary class label.

| Attribute | Value |
|---|---:|
| Transactions | 284,807 |
| Features | 31 |
| Non-fraud transactions | 284,315 |
| Fraud transactions | 492 |
| Fraud prevalence | 0.1727% |

The dataset is severely imbalanced, which makes accuracy alone an inadequate measure of fraud-detection performance.

#### Class distribution

![Fraud class imbalance](assets/fraud_imbalance_chart.png)

### 2. CC GENERAL Customer Dataset

Used for the DBSCAN customer-clustering experiment.

| Attribute | Value |
|---|---:|
| Customer records | 8,950 |
| Features used after removing customer ID | 17 |
| Missing values | Imputed using column means |
| Scaling | StandardScaler |
| PCA components | 2 |

The customer data contains behavioural variables related to balances, purchases, cash advances, purchase frequency, payments, credit limits, and tenure.

> **Data note:** The datasets are not included in this repository. Obtain them from their original source and place them in the notebook's expected location, or update the file paths in the notebook.

---

## 🔍 Exploratory Data Analysis

The notebook examines:

- Dataset shape and data types
- Descriptive statistics
- Duplicate records
- Missing values
- Fraud versus non-fraud distribution
- Transaction amount distribution
- Log-transformed transaction amount
- Transaction time distribution
- Correlation matrix
- Fraud-related feature distributions

### Transaction amount distribution

![Transaction amount distribution](assets/transaction_amount_distribution.png)

### Log-transformed transaction amount

![Log transformed transaction amount](assets/log_transaction_amount_distribution.png)

### Fraud versus transaction amount

![Fraud versus transaction amount](assets/fraud_vs_transaction_amount.png)

### Correlation analysis

![Correlation heatmap](assets/correlation_heatmap.png)

### Selected fraud-related feature distributions

![Fraud feature boxplots](assets/fraud_feature_boxplots.png)

---

## 🚨 Transaction Anomaly Detection

### Isolation Forest

Isolation Forest is applied to scaled transaction features with a contamination setting of `0.00172`.

The notebook's classification report shows the following fraud-class results:

| Metric | Fraud class |
|---|---:|
| Precision | 0.26 |
| Recall | 0.26 |
| F1-score | 0.26 |
| Support | 492 |

Based on the reported recall, the model detected approximately **128 of the 492 fraud transactions**, while approximately **364 fraud cases were missed**.

Because the dataset is highly imbalanced, the overall accuracy rounds to 1.00 while fraud-class performance remains limited. This illustrates why precision, recall, and F1-score should be examined instead of relying on accuracy.

### Local Outlier Factor (LOF)

The notebook applies LOF with:

```python
LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.00172
)
```

The reported classification results for the fraud class were:

| Metric | Fraud class |
|---|---:|
| Precision | 0.00 |
| Recall | 0.00 |
| F1-score | 0.00 |
| Support | 492 |

In this experiment, LOF did not successfully identify fraud cases under the selected configuration. This is a useful result for understanding the limitations of unsupervised anomaly detection on highly imbalanced financial datasets.

---

## 🔗 Similarity-Based Transaction Search

The notebook also demonstrates transaction similarity analysis using **cosine similarity**.

The workflow:

1. Standardize transaction features.
2. Randomly select 100 transactions.
3. Calculate cosine similarity between the selected sample and the full dataset.
4. Identify the top 10 most similar transactions for each sample.
5. Visualize similarity among the 100 sampled transactions.

The computed similarity matrix has shape:

```text
(100, 284807)
```

### Similarity heatmap

![Cosine similarity heatmap](assets/cosine_similarity_heatmap.png)

Bright regions indicate higher similarity. Dense blocks may suggest groups of similar transactions, while unusual similarity patterns may support further investigation.

---

## 🧩 DBSCAN Customer Clustering

### Preprocessing

The DBSCAN analysis uses the CC GENERAL dataset.

The notebook performs:

1. Removal of `CUST_ID`
2. Mean imputation for missing numeric values
3. Standardization with `StandardScaler`
4. PCA dimensionality reduction to two components
5. DBSCAN clustering

### PCA

The two principal components explain the following variance:

| Principal Component | Explained Variance |
|---|---:|
| PC1 | 27.29% |
| PC2 | 20.30% |
| **Combined** | **47.59%** |

![PCA projection](assets/pca_projection.png)

### DBSCAN Configuration

The main clustering configuration is:

```python
DBSCAN(
    eps=0.8,
    min_samples=10
)
```

### Main DBSCAN Results

| Result | Value |
|---|---:|
| Customer records | 8,950 |
| `eps` | 0.8 |
| `min_samples` | 10 |
| Clusters identified | 2 |
| Noise points | 106 |
| Noise proportion | 1.18% |

![DBSCAN clustering results](assets/dbscan_clusters_eps_0_8.png)

DBSCAN labels noise observations as `-1`. These points do not meet the density criteria required to belong to an identified cluster.

---

## ⚙️ DBSCAN Parameter Sensitivity

The notebook investigates four `eps` values while keeping `min_samples=10`.

| `eps` | Clusters | Noise points |
|---:|---:|---:|
| 0.3 | 5 | 485 |
| 0.5 | 4 | 239 |
| 0.8 | 2 | 106 |
| 1.0 | 1 | 81 |

![DBSCAN parameter comparison](assets/dbscan_parameter_comparison.png)

### Results chart

![DBSCAN parameter sensitivity chart](assets/dbscan_parameter_results.png)

### Interpretation

- At smaller `eps`, the model identifies more clusters and labels more observations as noise.
- Increasing `eps` connects more points to dense regions and reduces noise.
- At `eps=1.0`, the experiment produces one cluster and 81 noise points.
- The choice of `eps` changes the clustering structure substantially.

The `eps=0.8` configuration was selected for the notebook's main visualization, producing two clusters and 106 noise points.

---

## 🛠️ Technology Stack

| Tool / Library | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Interactive experimentation |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine-learning algorithms |
| `StandardScaler` | Feature scaling |
| `PCA` | Dimensionality reduction |
| `DBSCAN` | Density-based clustering |
| `IsolationForest` | Anomaly detection |
| `LocalOutlierFactor` | Local-density anomaly detection |
| `cosine_similarity` | Similarity-based analysis |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/tiwausman/DBSAN.git
cd DBSAN
```

> If you rename the repository, replace `DBSAN` in the commands above with the new repository name.

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter
```

### 3. Download the datasets

Download the datasets from their original sources and configure the paths used in the notebook.

The original notebook currently includes Google Drive-based data loading. If running locally, replace those paths with local dataset paths.

### 4. Launch Jupyter

```bash
jupyter notebook
```

### 5. Open the notebook

`Credit_Card_Anomaly_Detection_DBSCAN.ipynb`

Run the cells sequentially.

---

## 📁 Repository Structure

```text
credit-card-anomaly-detection-dbscan/
│
├── README.md
├── Credit_Card_Anomaly_Detection_DBSCAN.ipynb
│
└── assets/
    ├── fraud_imbalance_chart.png
    ├── transaction_amount_distribution.png
    ├── log_transaction_amount_distribution.png
    ├── fraud_vs_transaction_amount.png
    ├── correlation_heatmap.png
    ├── fraud_feature_boxplots.png
    ├── cosine_similarity_heatmap.png
    ├── pca_projection.png
    ├── dbscan_clusters_eps_0_8.png
    ├── dbscan_parameter_comparison.png
    └── dbscan_parameter_results.png
```

---

## ⚠️ Limitations

- The fraud dataset is extremely imbalanced.
- The reported Isolation Forest recall is limited.
- LOF did not detect fraud cases in the reported experiment.
- Anomaly detection results depend on feature scaling, algorithm configuration, and contamination assumptions.
- DBSCAN is sensitive to `eps` and `min_samples`.
- PCA retains only part of the original feature variance.
- Noise points are not necessarily fraudulent customers.
- The DBSCAN customer clustering and transaction-fraud analysis use different datasets and should not be interpreted as one unified prediction model.

---

## 🔭 Future Improvements

- Tune Isolation Forest and LOF hyperparameters systematically.
- Evaluate anomaly detection using precision-recall curves and PR-AUC.
- Compare DBSCAN with HDBSCAN, K-Means, and hierarchical clustering.
- Explore alternative dimensionality reduction techniques.
- Evaluate clusters in the original feature space.
- Investigate detected noise points using customer profiles.
- Develop an interactive anomaly-detection dashboard.
- Explore ensemble anomaly detection.

---

## 👩‍💻 Author

**Tiwalade Modupe Usman, PhD**

Areas of interest:

- Artificial Intelligence
- Machine Learning
- Data Science
- Unsupervised Learning
- Anomaly Detection
- Financial Analytics
- Deep Learning

GitHub: [@tiwausman](https://github.com/tiwausman)

---

## 📌 Disclaimer

This repository is an educational and exploratory machine-learning project. The models identify statistical anomalies or clustering patterns; they do not establish that a transaction or customer is fraudulent. Any real-world fraud detection system would require additional validation, monitoring, domain review, and appropriate operational safeguards.
