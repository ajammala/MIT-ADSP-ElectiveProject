# Amazon Product Recommendation System

This repository contains my elective project for the MIT Applied AI & Data Science Program: an end‑to‑end **product recommendation system** built on an Amazon product ratings dataset.

The core work is implemented in a Jupyter notebook that has been exported as HTML:

- `Recommendation_Systems_Learner_Notebook_Full_Code_GuruSaranaAdityaJ.html`

> The project focuses on recommending electronic products to Amazon users based solely on their historical ratings, without using review text or product metadata to avoid bias in the models.

---

## Project Overview

As a Data Science Manager at Amazon (project scenario), the task is to:

> Build a recommendation system that suggests products to customers based on their previous ratings, using a historical dataset of Amazon product ratings.

Key goals:

- Explore and understand user–item rating behavior.
- Build multiple recommendation models:
  - Popularity-based (non-personalized) recommender.
  - Similarity-based collaborative filtering (user–user and item–item).
  - Model-based collaborative filtering using **matrix factorization (SVD)**.
  - (Optionally) clustering-based collaborative filtering using **CoClustering**.
- Evaluate and compare models using both **rating prediction** and **top‑N recommendation** metrics.
- Recommend a final model and discuss trade‑offs and business considerations.

---

## Dataset

The project uses an Amazon electronic products ratings dataset with the following columns:

- `userId` – unique identifier for each user  
- `productId` – unique identifier for each product  
- `Rating` – explicit rating (e.g., 1–5 stars) given by a user to a product  
- `timestamp` – time of rating (not used in the current modeling task)

Only the **user–item–rating** triplets are used for training and evaluating the recommendation models.

---

## Methods and Models

The notebook walks through the typical recommendation system pipeline:

### 1. Exploratory Data Analysis

- Basic exploration of:
  - Number of users, items, and ratings.
  - Sparsity of the user–item interaction matrix.
  - Distribution of ratings.
- Identification of popular products and active users.

### 2. Baseline: Popularity-Based Recommender

- Recommends the **globally most popular products** (highest average rating with sufficient number of ratings) to every user.
- Serves as a **non-personalized baseline** to compare against collaborative filtering models.

### 3. Collaborative Filtering (Similarity-Based)

Using the `surprise` library, the project builds similarity-based models with **KNNBasic**:

- **User–User Collaborative Filtering**
  - Finds users similar to the target user using **cosine similarity** on their rating vectors.
  - Aggregates neighbor ratings to predict the rating for a given product.
  - Evaluated on:
    - **RMSE** for rating prediction.
    - **Precision@k**, **Recall@k**, and **F1-score@k** for top‑N recommendations (e.g., k = 10, threshold = 3.5).

- **Item–Item Collaborative Filtering**
  - Finds items similar to the target item based on user co‑ratings.
  - Uses similar KNN-based approach, with tuned similarity (e.g., MSD or cosine) and neighborhood size `k`.

#### Hyperparameter Tuning

For similarity-based models, hyperparameters are tuned using `GridSearchCV` and `KFold` cross-validation over:

- `k` – number of neighbors
- `min_k` – minimum neighbors required to make a prediction
- `sim_options` – similarity choices (`'msd'`, `'cosine'`, `'pearson'`, `'pearson_baseline'`)
- `user_based` – whether similarity is between users or items

### 4. Model-Based Collaborative Filtering (Matrix Factorization)

The project then builds a **matrix factorization** model using **SVD** from `surprise`:

- Learns latent user and item factors to predict ratings.
- Tuned over parameters such as:
  - `n_factors`
  - `n_epochs`
  - `lr_all`
  - `reg_all`
- Evaluated using **RMSE** and top‑N metrics (Precision@k, Recall@k, F1-score@k).

### 5. Evaluation Metrics

The following metrics are implemented and discussed:

- **RMSE** – Root Mean Squared Error for rating predictions.
- **Precision@k** – Among top *k* recommended items, what fraction are actually relevant.
- **Recall@k** – Out of all relevant items, what fraction appear in the top *k* recommendations.
- **F1-score@k** – Harmonic mean of Precision@k and Recall@k.

---

## Key Results (Summary)

From the final comparison section:

- **User–User Collaborative Filtering (KNN)**
  - Baseline and optimized models show strong **top‑N performance**.
  - Example optimized model performance (k = 10, threshold = 3.5):
    - RMSE ≈ 1.04
    - Precision ≈ 0.854
    - Recall ≈ 0.887
    - F1-score ≈ 0.87

- **Item–Item Collaborative Filtering (KNN)**
  - Optimized model (e.g., MSD similarity, k = 30, min_k = 6) improves over baseline:
    - Lower RMSE (~0.96),
    - Higher precision (~0.845),
    - Higher recall (~0.89),
    - Higher F1-score (~0.867).

- **Matrix Factorization (SVD)**
  - Baseline SVD already outperforms baseline KNN models in RMSE (~0.8912).
  - Optimized SVD (n_epochs = 30, lr_all = 0.005, reg_all = 0.08) achieves:
    - **Lowest RMSE (~0.8866)** among all models,
    - High precision and recall for top‑N recommendations.

**Conclusion:**  

- The **optimized SVD model** is recommended as the primary model for personalized recommendations, due to its superior rating prediction accuracy and strong top‑N performance.
- A **popularity-based model** can serve as a fallback for cold‑start cases (new users/items).
- Business metrics such as CTR, conversion rate, and user engagement should complement offline metrics when deploying this system in production.

---

## Repository Contents

Depending on how you organize the repo, it may contain:

- `Recommendation_Systems_Learner_Notebook_Full_Code_GuruSaranaAdityaJ.html`  
  Exported HTML version of the full Jupyter notebook used for the project.
- `data/` (optional)  
  Folder for the Amazon ratings dataset (not included here if restricted by license or course policy).
- `notebooks/` (optional)  
  Original `.ipynb` notebook(s) for interactive exploration and experimentation.
- `figures/` (optional)  
  Plots or diagrams exported from the notebook.

Feel free to adjust this section to match the actual repository layout.

---

## Future Improvements

Potential next steps to extend this project:

- Incorporate **content-based features** (product descriptions, categories, etc.) for hybrid recommendation.
- Explore **deep learning–based recommenders** (e.g., Neural Collaborative Filtering, autoencoders).
- Implement **A/B testing framework** to evaluate recommender performance online.
- Add **explainability** (e.g., “people similar to you liked…” explanations).
- Improve handling of **cold‑start** users and items with metadata or onboarding questionnaires.

---

## Acknowledgements

This project was completed as part of the **MIT Applied AI & Data Science Program** elective on Recommendation Systems. The dataset and starter notebook structure were provided as course materials. All analysis, modeling decisions, and write‑ups in this repository are my own work.

