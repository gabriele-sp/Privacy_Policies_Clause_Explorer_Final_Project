
# <span style='color:red'>🔍 **Privacy Policy Clause Explorer** </span>

It's an end-to-end NLP project that analyzes privacy policy clauses using **unsupervised learning**, **supervised learning**, **regex-based GDPR signals**, and **LLM explanations**. The goal is to help users understand what companies do with their data in clearer, simpler language.

---

## 1. 🎯 Project Overview

Privacy policies are often long, complex, and difficult for users to understand. This project builds a **Privacy Policy Clause Explorer** that:

- Takes privacy policy text as input  
- Splits it into sections  
- Uses **unsupervised learning (KMeans)** to discover clause types  
- Uses **supervised learning (LinearSVC)** to approximate these clause types quickly  
- Applies **GDPR-inspired keyword checks** and a simple risk score  
- Calls an **LLM** to provide plain-language explanations and high-level risk comments  
- Exposes everything through a **Streamlit app**

This project was developed as a **final bootcamp project**, using only real data from HuggingFace, in line with bootcamp rules.

---

## 2. 📊 Dataset

**Source:** [`RohithJ/Privacy_policy_dataset`](https://huggingface.co/datasets/RohithJ/Privacy_policy_dataset)

- Contains sections from real privacy policies from different companies  
- No clause-type labels (ideal for unsupervised learning)  
- After cleaning and filtering, the project uses **64 clause-level samples**

### 2.1 🧼 Data Cleaning & Normalization

Main steps (implemented in `01_EDA.ipynb` / data prep notebook):

- Load HuggingFace dataset and convert to a pandas DataFrame  
- Keep only relevant columns:
  - `company`
  - `clause` (original Content field)
  - `summary` (summary text when available)
- Clean text:
  - Trim whitespace
  - Remove strange unicode spacing (`\xa0`)
  - Normalize multiple spaces to single spaces
  - Create lowercase version: `clause_lower`
- Feature engineering:
  - `char_length` (character count)
  - `word_count` (word count)
  - GDPR-inspired keyword flags:
    - `mentions_collect`
    - `mentions_share`
    - `mentions_rights`
    - `mentions_delete`
    - `mentions_cookies`

Final cleaned CSV stored as:

- `data/privacy_policies_clean.csv`

This CSV is the **single source of truth** for all downstream notebooks and the app.

---

## 3. 🔍 Exploratory Data Analysis (01_EDA.ipynb)

The EDA notebook explores the cleaned dataset to understand its structure and content before modeling.

### 3.1 📈 What the EDA covers

- Dataset shape and basic info  
- Number of sections per company  
- Distribution of clause lengths:
  - Character length
  - Word count  
- Simple tokenization for EDA only to inspect:
  - Most frequent tokens
  - Top 30 words overall  
- GDPR keyword flag analysis:
  - Proportion of clauses mentioning collection, sharing, rights, deletion, cookies  
  - Heatmap of keyword presence per company  

### 3.2 📌 Role of EDA

- Provides intuition about how verbose different policies are  
- Shows which topics are most commonly discussed  
- Helps interpret later clusters and risk scores  
- Confirms the dataset is small and unlabeled, reinforcing the need for unsupervised learning

---

## 4. ⚒️ Modeling – Unsupervised + Supervised (02_ML_Modeling.ipynb)

This notebook combines both **unsupervised** and **supervised** modeling in a single pipeline.

### 4.1 ⛓️ Unsupervised Clustering (Core Model)

Because the dataset does not include ground-truth clause labels, the core method is **unsupervised KMeans clustering** applied to TF-IDF vectors.

**Steps:**

1. Convert `clause_lower` into TF-IDF features  
2. Run a hyperparameter search over:
   - Number of clusters `k` (e.g., 2–8)
   - `ngram_range` for TF-IDF (e.g., (1,1), (1,2))
   - `max_features` for TF-IDF (vocabulary size)  
3. For each configuration, compute:
   - **Inertia**
   - **Silhouette score**  
4. Choose the best configuration by maximizing silhouette score while keeping a reasonably small `k`  
5. Train the final KMeans model with best hyperparameters  
6. Assign cluster labels back to each clause, stored as `cluster`  
7. Inspect top terms per cluster to interpret clause themes

**Outputs:**

- `data/privacy_policies_with_clusters.csv`  
- `models/tfidf_privacy_best_clustering.joblib`  
- `models/kmeans_privacy_kX_best.joblib` (X = best number of clusters)

### 4.2 👀 Supervised Modeling (Secondary Layer)

After clusters are assigned, the project adds a **supervised classifier** to approximate cluster assignment from raw text.

**Why?**

- KMeans is the true discovery mechanism, but a supervised model can provide:
  - Faster prediction in production
  - A clearer ML baseline (TF-IDF + LinearSVC / Logistic Regression)
  - Additional evaluation metrics like classification reports and confusion matrices

**Targets:**

- `y = cluster` (pseudo-labels derived from KMeans)

**Models:**

- Logistic Regression  
- Linear SVM (LinearSVC) – best performing model

**Important design choice:**

- For supervised models, TF-IDF uses **unigrams only (`ngram_range=(1,1)`)**  
- This avoids leakage from the unsupervised step, which uses bigrams in some configurations

Hyperparameter tuning is performed using `GridSearchCV` over:

- `clf__C` (regularization strength)  
- `tfidf__max_features`  
- `tfidf__min_df` / `tfidf__max_df`  
- Optional: `tfidf__sublinear_tf`

Evaluation focuses on:

- **Macro F1** (to treat all clusters more fairly)  
- Classification report and confusion matrix on held-out test set

**Outputs:**

- `models/cluster_classifier_LinearSVC_tuned.joblib` (or equivalent best model)

### 4.3 Why Unsupervised Is the Core Approach

- No ground-truth labels exist → clustering is the only way to **discover** clause types  
- Supervised models only learn to imitate the cluster assignments  
- Unsupervised KMeans is responsible for:
  - Defining the semantic space
  - Discovering themes
  - Providing interpretable cluster centers

Supervised models are **useful**, but fundamentally **secondary** in this project.

---

## 5. 🛡️ GDPR Heuristics & Risk Scoring

On top of ML models, simple **regex-based GDPR signals** are applied per clause:

- `mentions_collect`: words like “collect”  
- `mentions_share`: words like “share”, “disclose”, “sell”  
- `mentions_rights`: words like “right”  
- `mentions_delete`: “delete”, “erase”, “erasure”  
- `mentions_cookies`: “cookie”  

A simple heuristic risk score is then computed, for example:

- **High risk:** sharing mentioned, but no rights / deletion mentioned  
- **Low risk:** collection + rights + deletion rights mentioned  
- **Medium risk:** all other combinations

This is not a legal risk score, but a **transparent heuristic** to highlight potential areas of concern.

---

## 6. 🧠 LLM Integration

An LLM (e.g., `gpt-4o-mini`) is used to:

1. Assign a **semantic category** to each clause (e.g., `data_collection`, `data_sharing`, `user_rights`, `cookies_tracking`, `security`, `other`)  
2. Provide a **plain-language explanation** of the clause  
3. Summarize any potential **privacy concern**

The LLM complements ML by:

- Making the output understandable to non-technical users  
- Providing human-like summaries of complex legal text  
- Helping validate whether clusters correspond to meaningful clause types

---

## 7. 💻 Streamlit App

The `streamlit_app.py` file (inside `app/`) exposes the whole pipeline in an interactive interface.

### 7.1 🏷️ Features

- **Input options:**
  - Paste your own privacy policy text
  - Sample a clause from the dataset
- **Text segmentation** into longer sections
- For each section:
  - Vectorize with hypertuned TF-IDF
  - Predict cluster using hypertuned KMeans
  - Compute GDPR flags and risk level
  - Call LLM for category + explanation + concern

### 7.2 💡 Running the App Locally

Make sure you are in the correct Python environment, then:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Open your browser at:

```text
http://localhost:8501
```

You also need a `.env` file with your OpenAI key:

```text
OPENAI_API_KEY=your_openai_key_here
```

---

## 8. 📁 Repository Structure

A suggested structure for this project:

```text
project_root/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── privacy_policies_clean.csv
│   └── privacy_policies_with_clusters.csv
├── models/
│   ├── tfidf_privacy_best_clustering.joblib
│   ├── kmeans_privacy_kX_best.joblib
│   └── cluster_classifier_LinearSVC_tuned.joblib
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_ML_Modeling.ipynb
│   └── 02_ML_Modeling.ipynb
├── extra/
│   └── final_presentation.pdf
├── requirements.txt
└── README.md
```

---

## 9. 🚀 How to Run This Project

1. **Clone or download** the repository  
2. Create and activate a virtual environment (recommended)  
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run notebooks in `notebooks/` to:
   - Clean the data
   - Perform EDA
   - Train unsupervised and supervised models  
5. Ensure `data/` and `models/` contain the saved artifacts  
6. Run the Streamlit app:

   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 10. 🔮 Future Work

- Expand the dataset with more privacy policies  
- Collect human-labeled clause types (e.g., data collection, cookies, rights, etc.)  
- Replace pseudo-labels with real supervised labels  
- Add named entity recognition (e.g., detect emails, IDs, financial data)  
- Improve clause segmentation and policy-level risk scoring  
- Extend support to multiple languages and jurisdictions

---

## 11. 👥 Authors & Acknowledgments

**Primary Developer:** Gabriele Sanches Pereira

**Dataset Source:** RohithJ on HuggingFace (https://huggingface.co/datasets/RohithJ/Privacy_policy_dataset)

**Bootcamp Project:** Developed as part of the IronHack Bootcamp final Project

**Special Thanks:**

The IronHack teacher team - Head Teacher and TA's

My family & friends

---

## 12. ⭐ Disclaimer

This project is for **educational purposes only**. It is not legal advice, and its risk scores and clause classifications should not be interpreted as legally authoritative. Always consult a qualified legal professional for compliance questions.
