# Customer Segmentation with K-Means Clustering

**Codveda Technologies Machine Learning Internship — Level 2, Task 3**

## Overview

This project applies **K-Means clustering** to a telecom customer churn dataset to uncover natural customer segments based on usage behavior and plan subscriptions — without using the churn label during training. Churn is brought back in only afterward, as a way to check whether the discovered segments carry any real business meaning.

## Dataset

- **Source:** Telecom customer churn dataset (`churn-bigml-80.csv`)
- **Size:** 2,666 customers, 20 columns
- **Features:** account length, area code, state, international/voicemail plan status, call minutes/charges across day/evening/night/international usage, customer service calls, and churn status

## Approach

1. **Preprocessing** — Dropped non-behavioral identifiers (`State`, `Area code`), encoded categorical plan columns, and scaled all numerical features with `StandardScaler` (required for K-Means since it relies on distance calculations).
2. **Exploratory Data Analysis** — Checked for missing values/duplicates, reviewed descriptive statistics, and visualized key feature distributions and correlations.
3. **Choosing K** — Used the **Elbow Method** to test cluster counts from 1–10 and selected **K = 4** based on where inertia stopped improving meaningfully.
4. **Model Training** — Trained a `KMeans` model (`random_state=42`, `n_init=10`) on the scaled features.
5. **Visualization** — Reduced the scaled features to 2 dimensions with **PCA** to visualize how well-separated the clusters are.
6. **Cluster Analysis** — Compared average feature values per cluster to interpret what each group represents, then checked churn rate per cluster for business relevance.

## Key Finding

The clusters did **not** separate customers by usage intensity — day/evening/night minutes were similar across all four groups. Instead, K-Means split customers primarily by **plan subscription**:

| Cluster | Segment | Churn Rate |
|---|---|---|
| 0 | Plain plan (no international/voicemail) | 15% |
| 1 | **International plan subscribers** | **44%** |
| 2 | Plain plan, longest tenure, most service calls | 12% |
| 3 | Voicemail plan subscribers | 5% |

The international plan cluster churns at roughly **3–9x the rate** of every other segment — a strong, actionable signal that emerged naturally from unsupervised clustering, without ever showing the model who churned.

## Project Structure

```
├── Level2_Task3_KMeans_Churn.ipynb   # Main notebook
├── churn-bigml-80.csv                 # Dataset
└── outputs/
    ├── charts/
    │   ├── feature_distributions.png
    │   ├── correlation_heatmap.png
    │   ├── elbow_method.png
    │   └── pca_cluster_plot.png
    └── tables/
        └── cluster_summary.csv
```

## Tools & Libraries

- Python, pandas, numpy
- scikit-learn (`KMeans`, `PCA`, `StandardScaler`, `LabelEncoder`)
- matplotlib, seaborn

## How to Run

1. Open the notebook in Google Colab.
2. Update the `project_path` variable in Cell 1 to match your Google Drive folder.
3. Make sure `churn-bigml-80.csv` is placed in that same folder.
4. Run all cells top to bottom — output charts and tables are saved automatically.

## Business Applications

- Review the international plan (pricing, call quality, terms) given its outsized churn rate
- Prioritize retention outreach toward international plan customers
- Investigate what makes voicemail plan customers the most loyal segment
- Monitor customers with frequent service calls as an early dissatisfaction signal

---

## Author

**Lady Jean Y. Geverola**

BS Data Science

University of the Philippines Mindanao
