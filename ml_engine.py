import os
import io
import sqlite3
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

DB_PATH = os.path.join("data", "student_manager.db")
DEFAULT_CSV = os.path.join("data", "student_performance.csv")
EXPORT_CSV = os.path.join("exports", "processed_student_performance.csv")
EXPORT_XLSX = os.path.join("exports", "processed_student_performance.xlsx")


def init_db_from_csv(csv_path: str = DEFAULT_CSV, force_reset: bool = False):
    """Loads student_performance.csv into SQLite so the Mini Student Manager supports full CRUD + ML."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("exports", exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            row_id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            gender TEXT,
            age INTEGER,
            study_hours_per_week REAL,
            attendance_rate REAL,
            parent_education TEXT,
            internet_access TEXT,
            extracurricular TEXT,
            previous_score REAL,
            final_score REAL,
            passed TEXT
        )
        """
    )
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM students")
    count = cur.fetchone()[0]
    if count == 0 or force_reset:
        cur.execute("DELETE FROM students")
        df = pd.read_csv(csv_path)
        df.to_sql("students", conn, if_exists="append", index=False)
        conn.commit()
    conn.close()


def get_raw_dataframe() -> pd.DataFrame:
    init_db_from_csv()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT student_id, gender, age, study_hours_per_week, attendance_rate,
               parent_education, internet_access, extracurricular,
               previous_score, final_score, passed
        FROM students
        """,
        conn,
    )
    conn.close()
    return df


def add_student_record(record: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO students (
            student_id, gender, age, study_hours_per_week, attendance_rate,
            parent_education, internet_access, extracurricular,
            previous_score, final_score, passed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["student_id"],
            record["gender"],
            int(record["age"]),
            float(record["study_hours_per_week"]),
            float(record["attendance_rate"]),
            record["parent_education"] if record["parent_education"] else None,
            record["internet_access"],
            record["extracurricular"],
            float(record["previous_score"]),
            float(record["final_score"]),
            record["passed"],
        ),
    )
    conn.commit()
    conn.close()


def delete_student_record(student_id: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()


def run_full_ml_pipeline() -> dict:
    """Executes CO1 (Preprocessing + 5 NumPy ops + Export), CO2 (Linear & Logistic Reg), CO3 (SVM)."""
    df_raw = get_raw_dataframe()

    # =========================================================================
    # CO1: DATA IMPORT, AUDIT, PREPROCESSING & 5 NUMPY OPERATIONS
    # =========================================================================
    raw_rows, raw_cols = df_raw.shape
    dtypes_map = {col: str(dtype) for col, dtype in df_raw.dtypes.items()}
    missing_before = {col: int(val) for col, val in df_raw.isnull().sum().items()}
    total_missing_before = int(sum(missing_before.values()))
    duplicates_found = int(df_raw.duplicated().sum())
    categorical_cols = df_raw.select_dtypes(include=["object"]).columns.tolist()

    # Check inconsistencies (whitespace/casing/bounds)
    df = df_raw.copy()
    for c in ["gender", "parent_education", "internet_access", "extracurricular", "passed"]:
        df[c] = df[c].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # 1. Remove duplicates
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Handle missing values (Mode for parent_education; Median for any missing numeric)
    parent_mode = df["parent_education"].mode()[0]
    df["parent_education"] = df["parent_education"].fillna(parent_mode)
    for num_c in ["age", "study_hours_per_week", "attendance_rate", "previous_score", "final_score"]:
        if df[num_c].isnull().any():
            df[num_c] = df[num_c].fillna(df[num_c].median())

    # 3. Demonstrate 5+ NumPy Operations
    final_np = df["final_score"].to_numpy(dtype=float)
    prev_np = df["previous_score"].to_numpy(dtype=float)
    att_np = df["attendance_rate"].to_numpy(dtype=float)
    hrs_np = df["study_hours_per_week"].to_numpy(dtype=float)

    # Op 1: Mean and Standard Deviation
    final_mean = float(np.mean(final_np))
    final_std = float(np.std(final_np))

    # Op 2: Median and Interquartile Range (Percentiles 25 & 75)
    q25, att_median, q75 = np.percentile(att_np, [25, 50, 75])
    att_iqr = float(q75 - q25)

    # Op 3: Vectorized Score Improvement Delta (final_score - previous_score)
    score_delta = np.round(final_np - prev_np, 2)
    df["score_improvement"] = score_delta
    improved_students = int(np.sum(score_delta > 0))

    # Op 4: Conditional Performance Tier via np.where()
    df["performance_tier"] = np.where(
        final_np >= 75.0, "High", np.where(final_np >= 50.0, "Average", "At-Risk")
    )
    tier_counts = df["performance_tier"].value_counts().to_dict()

    # Op 5: Pearson Correlation Matrix via np.corrcoef()
    corr_matrix = np.corrcoef(np.vstack([hrs_np, att_np, prev_np, final_np]))
    corr_att_final = float(corr_matrix[1, 3])
    corr_hrs_final = float(corr_matrix[0, 3])

    numpy_ops = [
        {
            "op": "np.mean() & np.std()",
            "attribute": "final_score",
            "output": f"Mean = {final_mean:.2f}, Std Dev = {final_std:.2f}",
        },
        {
            "op": "np.median() & np.percentile()",
            "attribute": "attendance_rate",
            "output": f"Median = {att_median:.2f}%, IQR = {att_iqr:.2f}%",
        },
        {
            "op": "Vectorized Subtraction & np.round()",
            "attribute": "score_improvement",
            "output": f"{improved_students} / {len(df)} students improved over previous_score",
        },
        {
            "op": "np.where() Conditional Tagging",
            "attribute": "performance_tier",
            "output": f"High: {tier_counts.get('High',0)} | Avg: {tier_counts.get('Average',0)} | At-Risk: {tier_counts.get('At-Risk',0)}",
        },
        {
            "op": "np.corrcoef() Correlation Matrix",
            "attribute": "attendance & study_hours vs final_score",
            "output": f"r(attendance) = {corr_att_final:.3f}, r(study_hrs) = {corr_hrs_final:.3f}",
        },
    ]

    # 4. Encode categorical variables
    df_clean_readable = df.copy()
    df_enc = df.copy()
    df_enc["gender_enc"] = df_enc["gender"].map({"Male": 1, "Female": 0}).fillna(0).astype(int)
    df_enc["internet_enc"] = df_enc["internet_access"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df_enc["extra_enc"] = df_enc["extracurricular"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df_enc["passed_enc"] = df_enc["passed"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    parent_dummies = pd.get_dummies(df_enc["parent_education"], prefix="edu", dtype=int)
    df_enc = pd.concat(
        [
            df_enc.drop(
                columns=[
                    "student_id",
                    "gender",
                    "parent_education",
                    "internet_access",
                    "extracurricular",
                    "passed",
                    "performance_tier",
                ]
            ),
            parent_dummies,
        ],
        axis=1,
    )

    # 5. Feature Scaling (StandardScaler + MinMaxScaler)
    scale_cols = ["age", "study_hours_per_week", "attendance_rate", "previous_score", "final_score", "score_improvement"]
    std_scaler = StandardScaler()
    df_std = df_enc.copy()
    df_std[scale_cols] = std_scaler.fit_transform(df_std[scale_cols])

    minmax_scaler = MinMaxScaler()
    df_minmax = df_enc.copy()
    df_minmax[scale_cols] = minmax_scaler.fit_transform(df_minmax[scale_cols])

    # Export processed datasets (CSV & multi-sheet Excel)
    os.makedirs("exports", exist_ok=True)
    df_std.to_csv(EXPORT_CSV, index=False)
    with pd.ExcelWriter(EXPORT_XLSX, engine="openpyxl") as writer:
        df_std.to_excel(writer, sheet_name="Standardized_ML_Ready", index=False)
        df_minmax.to_excel(writer, sheet_name="MinMax_Normalized", index=False)
        df_clean_readable.to_excel(writer, sheet_name="Cleaned_Readable", index=False)

    # =========================================================================
    # CO2: LINEAR REGRESSION (final_score) & LOGISTIC REGRESSION (passed)
    # =========================================================================
    # Use unscaled predictors for intuitive regression metrics + scaled for classifier stability
    feature_cols = [c for c in df_enc.columns if c not in ["final_score", "passed_enc", "score_improvement"]]
    X_raw_feat = df_enc[feature_cols]
    y_reg = df_enc["final_score"]
    y_clf = df_enc["passed_enc"]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X_raw_feat, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )

    # Scale features for models
    model_scaler = StandardScaler()
    X_train_s = model_scaler.fit_transform(X_train)
    X_test_s = model_scaler.transform(X_test)

    # Linear Regression
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_s, y_reg_train)
    y_reg_pred = lin_reg.predict(X_test_s)

    lin_mae = float(mean_absolute_error(y_reg_test, y_reg_pred))
    lin_mse = float(mean_squared_error(y_reg_test, y_reg_pred))
    lin_rmse = float(np.sqrt(lin_mse))
    lin_r2 = float(r2_score(y_reg_test, y_reg_pred))

    reg_scatter = [
        {"actual": round(float(a), 1), "predicted": round(float(p), 1)}
        for a, p in list(zip(y_reg_test[:40], y_reg_pred[:40]))
    ]

    # Logistic Regression
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_s, y_clf_train)
    y_log_pred = log_reg.predict(X_test_s)

    log_acc = float(accuracy_score(y_clf_test, y_log_pred))
    log_prec = float(precision_score(y_clf_test, y_log_pred, zero_division=0))
    log_rec = float(recall_score(y_clf_test, y_log_pred, zero_division=0))
    log_f1 = float(f1_score(y_clf_test, y_log_pred, zero_division=0))
    log_cm = confusion_matrix(y_clf_test, y_log_pred).tolist()

    # =========================================================================
    # CO3: SUPPORT VECTOR MACHINE (SVM) CLASSIFIER (passed)
    # =========================================================================
    svm_rbf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm_rbf.fit(X_train_s, y_clf_train)
    y_svm_pred = svm_rbf.predict(X_test_s)

    svm_acc = float(accuracy_score(y_clf_test, y_svm_pred))
    svm_prec = float(precision_score(y_clf_test, y_svm_pred, zero_division=0))
    svm_rec = float(recall_score(y_clf_test, y_svm_pred, zero_division=0))
    svm_f1 = float(f1_score(y_clf_test, y_svm_pred, zero_division=0))
    svm_cm = confusion_matrix(y_clf_test, y_svm_pred).tolist()

    svm_lin = SVC(kernel="linear", C=1.0, random_state=42)
    svm_lin.fit(X_train_s, y_clf_train)
    svm_lin_acc = float(accuracy_score(y_clf_test, svm_lin.predict(X_test_s)))

    # 2D PCA points for interactive SVM scatter plot
    pca = PCA(n_components=2, random_state=42)
    X_test_2d = pca.fit_transform(X_test_s)
    pca_points = [
        {
            "x": round(float(pt[0]), 3),
            "y": round(float(pt[1]), 3),
            "actual": int(act),
            "predicted": int(prd),
        }
        for pt, act, prd in zip(X_test_2d[:80], y_clf_test[:80], y_svm_pred[:80])
    ]

    # Distribution stats for charts
    edu_dist = df_clean_readable["parent_education"].value_counts().to_dict()
    pass_dist = df_clean_readable["passed"].value_counts().to_dict()

    return {
        "kpis": {
            "total_students": int(len(df_clean_readable)),
            "avg_final_score": round(final_mean, 2),
            "avg_attendance": round(float(np.mean(att_np)), 2),
            "pass_rate_pct": round(float((df_clean_readable["passed"] == "Yes").mean() * 100), 1),
            "at_risk_count": int(tier_counts.get("At-Risk", 0)),
        },
        "co1": {
            "raw_shape": [int(raw_rows), int(raw_cols)],
            "processed_shape": [int(df_std.shape[0]), int(df_std.shape[1])],
            "dtypes": dtypes_map,
            "missing_before": missing_before,
            "total_missing_before": total_missing_before,
            "parent_edu_imputed_with": parent_mode,
            "duplicates_removed": duplicates_found,
            "categorical_cols": categorical_cols,
            "numpy_ops": numpy_ops,
            "before_sample": df_raw.head(6).fillna("NaN (Missing)").to_dict(orient="records"),
            "after_sample": df_std.head(6).round(3).to_dict(orient="records"),
            "edu_distribution": edu_dist,
            "pass_distribution": pass_dist,
        },
        "co2": {
            "train_count": int(len(X_train)),
            "test_count": int(len(X_test)),
            "linear_regression": {
                "target": "final_score",
                "mae": round(lin_mae, 3),
                "mse": round(lin_mse, 3),
                "rmse": round(lin_rmse, 3),
                "r2": round(lin_r2, 4),
                "scatter": reg_scatter,
            },
            "logistic_regression": {
                "target": "passed (Yes / No)",
                "accuracy": round(log_acc * 100, 2),
                "precision": round(log_prec * 100, 2),
                "recall": round(log_rec * 100, 2),
                "f1": round(log_f1 * 100, 2),
                "cm": log_cm,
            },
        },
        "co3": {
            "rbf_accuracy": round(svm_acc * 100, 2),
            "linear_accuracy": round(svm_lin_acc * 100, 2),
            "precision": round(svm_prec * 100, 2),
            "recall": round(svm_rec * 100, 2),
            "f1": round(svm_f1 * 100, 2),
            "support_vectors": [int(v) for v in svm_rbf.n_support_],
            "cm": svm_cm,
            "pca_points": pca_points,
        },
        "students": df_clean_readable.to_dict(orient="records"),
    }


def predict_single_student(payload: dict) -> dict:
    """Predicts final_score (Linear Reg), pass probability (Logistic Reg), and SVM class for a new/custom student."""
    df_raw = get_raw_dataframe()
    df = df_raw.drop_duplicates().reset_index(drop=True)
    parent_mode = df["parent_education"].mode()[0]
    df["parent_education"] = df["parent_education"].fillna(parent_mode)

    df["gender_enc"] = df["gender"].map({"Male": 1, "Female": 0}).fillna(0).astype(int)
    df["internet_enc"] = df["internet_access"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df["extra_enc"] = df["extracurricular"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df["passed_enc"] = df["passed"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    parent_dummies = pd.get_dummies(df["parent_education"], prefix="edu", dtype=int)
    df_enc = pd.concat(
        [
            df.drop(
                columns=["student_id", "gender", "parent_education", "internet_access", "extracurricular", "passed"]
            ),
            parent_dummies,
        ],
        axis=1,
    )

    feature_cols = [c for c in df_enc.columns if c not in ["final_score", "passed_enc"]]
    X = df_enc[feature_cols]
    y_reg = df_enc["final_score"]
    y_clf = df_enc["passed_enc"]

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    lin = LinearRegression().fit(X_s, y_reg)
    log = LogisticRegression(max_iter=1000, random_state=42).fit(X_s, y_clf)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42).fit(X_s, y_clf)

    row = {col: 0 for col in feature_cols}
    row["age"] = int(payload.get("age", 17))
    row["study_hours_per_week"] = float(payload.get("study_hours_per_week", 15))
    row["attendance_rate"] = float(payload.get("attendance_rate", 80))
    row["previous_score"] = float(payload.get("previous_score", 65))
    row["gender_enc"] = 1 if payload.get("gender") == "Male" else 0
    row["internet_enc"] = 1 if payload.get("internet_access") == "Yes" else 0
    row["extra_enc"] = 1 if payload.get("extracurricular") == "Yes" else 0

    edu_key = f"edu_{payload.get('parent_education', 'Bachelor')}"
    if edu_key in row:
        row[edu_key] = 1

    input_df = pd.DataFrame([row])[feature_cols]
    input_s = scaler.transform(input_df)

    pred_score = float(np.clip(lin.predict(input_s)[0], 0, 100))
    log_prob = float(log.predict_proba(input_s)[0][1])
    svm_pred = int(svm.predict(input_s)[0])
    svm_prob = float(svm.predict_proba(input_s)[0][1])

    return {
        "predicted_final_score": round(pred_score, 2),
        "logistic_pass_probability": round(log_prob * 100, 1),
        "logistic_decision": "Yes" if log_prob >= 0.5 else "No",
        "svm_decision": "Yes" if svm_pred == 1 else "No",
        "svm_confidence": round(svm_prob * 100, 1),
    }
