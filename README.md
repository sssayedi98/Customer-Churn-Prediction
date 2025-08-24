# 🔁 Customer Churn Prediction (Classification)

Predict whether a customer will **churn** using contract, payment, and usage features.  
This is a recruiter‑friendly case study with **clear storytelling**, **visible results**, and a **real‑data pipeline**.

---

## 🌍 Why it matters
Churn hurts **revenue** and **LTV**. Predicting who’s at risk enables **targeted retention** (offers, outreach, product fixes). Nearly every telco/SaaS/fintech team needs this.

---

## ❓ Problem
**Binary classification**: `Churn = 1` if a customer is likely to leave, else `0`.

---

## 🛠️ Approach
- **Features**: tenure, contract type, payment method, internet service, add‑on services, charges.
- **Models**: Logistic Regression (explainable) + Random Forest (strong baseline).
- **Evaluation**: Accuracy, Precision, Recall, F1, ROC AUC + diagnostic plots.
- **Explainability**: coefficients (logistic) + feature importances (RF).
- **Thresholding**: we also compute an F1‑optimal threshold as a decision boundary.

> The repo ships with a **sample dataset** for instant charts.  
> Run `python src/train_model.py` to download a **real dataset** (IBM Telco Churn mirrors) and retrain automatically.

---

## 📈 Results (preview)
![RF Feature Importance](results/rf_feature_importance.png)

![ROC Curve — Random Forest](results/roc_curve_rf.png)

![Confusion Matrix — RF](results/confusion_matrix_rf.png)

---

## 📂 Project Structure
```
customer-churn-prediction/
├── src/
│   ├── train_model.py                     # downloads real IBM Telco dataset + trains
│   └── customer_churn_prediction.ipynb    # curated notebook (story + previews)
├── data/
│   └── sample_telco_churn.csv             # synthetic sample (Telco‑like)
├── results/
│   ├── metrics.json
│   ├── rf_feature_importance.csv
│   ├── logreg_coefficients.csv
│   ├── rf_feature_importance.png
│   ├── confusion_matrix_rf.png
│   ├── confusion_matrix_logreg.png
│   ├── roc_curve_rf.png
│   ├── pr_curve_rf.png
│   ├── churn_risk_scored.csv
│   └── best_threshold.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## ▶️ How to Run
```bash
pip install pandas scikit-learn matplotlib
python src/train_model.py   # trains on real data if mirrors are up
```
Artifacts will be written to `results/`.

---

## ⚡ Skills Demonstrated
- Supervised ML (classification) with **scikit‑learn**
- Feature engineering & encoding (ColumnTransformer, OHE, scaling)
- Model evaluation (ROC AUC, F1, PR/ROC curves)
- Explainability (coefficients, feature importances)
- Reproducible project structure & storytelling

---

## 📜 License
MIT License — free to use and adapt.