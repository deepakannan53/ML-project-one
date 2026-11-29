# MC6106 – Mini Student Manager & Machine Learning Lab Portal

A full-stack **Mini Student Manager** web application built with **Python (Flask), SQLite, NumPy, Pandas, and Scikit-Learn**, featuring a light-mode dot-matrix and glassmorphic UI.

## Dataset
- Uses your exact uploaded **`data/student_performance.csv`** (`500` student records, `11` attributes: `student_id`, `gender`, `age`, `study_hours_per_week`, `attendance_rate`, `parent_education`, `internet_access`, `extracurricular`, `previous_score`, `final_score`, `passed`).

## Features Mapped to Assignment 1
1. **Mini Student Manager (CRUD + SQLite)**: Search, filter by pass status or merit tier, add new student records, delete records, or reset back to the original 500 CSV rows.
2. **Question 1 (CO1 — 20 Marks)**: Live audit of the `117` missing `parent_education` values, mode imputation, categorical encoding, `StandardScaler` & `MinMaxScaler`, 5 NumPy operations (`np.mean`/`np.std`, `np.median`/`np.percentile`, vectorized `score_improvement`, `np.where` merit tiering, `np.corrcoef`), before/after preview tables, and one-click **CSV / Excel (.xlsx)** export.
3. **Question 2 (CO2 — 20 Marks)**: Trains **Linear Regression** (`final_score`) and **Logistic Regression** (`passed`), displaying R², RMSE, MAE, Accuracy, Precision, F1-Score, scatter plot, and Confusion Matrix.
4. **Question 3 (CO3 — 10 Marks)**: Trains an **RBF SVM Classifier** (plus Linear SVM comparison), showing Accuracy Score, Confusion Matrix, Support Vectors, and a 2D PCA classification chart.
5. **Live AI Student Predictor**: Enter custom student metrics to get real-time predictions across Linear Regression, Logistic Regression, and SVM simultaneously.

## How to Run
1. Extract `MC6106_Mini_Student_Manager.zip` into a regular folder (not inside the ZIP preview).
2. Double-click **`run_student_manager.bat`** — it installs dependencies, starts the server at `http://127.0.0.1:5000`, and opens your browser automatically.
