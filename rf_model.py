# rf_model.py
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score
)

import joblib


# ===================== 配置（快跑 & 去掉DelayRate & 不含ET/HGB） =====================
FILE_PATH = "副本航空公司延误数据集.xlsx"
RESULT_DIR = "results_cls_no_delayrate_fast_simple"

RANDOM_STATE = 42
CV_SPLITS = 4          # 更快
N_JOBS = -1
VERBOSE = 1

SCORING = "roc_auc"    # 仍按 AUC


# ===================== 工具函数 =====================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def evaluate_binary(y_true, y_pred, y_prob=None, name="model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)

    auc = None
    ap = None
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            auc = None
        try:
            ap = average_precision_score(y_true, y_prob)
        except Exception:
            ap = None

    msg = f"\n[{name}] ACC={acc:.4f} P={prec:.4f} R={rec:.4f} F1={f1:.4f}"
    if auc is not None:
        msg += f" AUC={auc:.4f}"
    if ap is not None:
        msg += f" AP={ap:.4f}"
    print(msg)
    print(f"[{name}] Confusion Matrix:\n{cm}")
    print(f"[{name}] Classification Report:\n{report}")

    return {
        "model": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "ap": ap
    }, cm


# ===================== 特征工程（不含 DelayRate + 新增 AirlineRoute 交互） =====================
class FeatureBuilderNoDelayRate(BaseEstimator, TransformerMixin):
    """
    生成：
    - Route = AirportFrom-AirportTo
    - AirlineRoute = Airline + "_" + Route
    - IsWeekend（若有 DayOfWeek）
    - IsLongFlight（用训练集 Length 中位数阈值）
    """
    def fit(self, X, y=None):
        X = X.copy()
        self.length_median_ = None
        if "Length" in X.columns:
            self.length_median_ = float(pd.to_numeric(X["Length"], errors="coerce").median())
        return self

    def transform(self, X):
        X = X.copy()

        # Route
        if "Route" not in X.columns and ("AirportFrom" in X.columns and "AirportTo" in X.columns):
            X["Route"] = X["AirportFrom"].astype(str) + "-" + X["AirportTo"].astype(str)

        # AirlineRoute（Airline + Route）
        if "AirlineRoute" not in X.columns:
            if "Airline" in X.columns and "Route" in X.columns:
                X["AirlineRoute"] = X["Airline"].astype(str) + "_" + X["Route"].astype(str)

        # IsWeekend
        if "DayOfWeek" in X.columns and "IsWeekend" not in X.columns:
            X["IsWeekend"] = X["DayOfWeek"].isin([6, 7]).astype(int)

        # IsLongFlight（使用 fit 时保存的训练集中位数阈值）
        if "Length" in X.columns and self.length_median_ is not None and "IsLongFlight" not in X.columns:
            L = pd.to_numeric(X["Length"], errors="coerce")
            X["IsLongFlight"] = (L > self.length_median_).astype(int)

        return X


# ===================== 预处理：自动选列 =====================
num_selector = make_column_selector(dtype_include=np.number)
cat_selector = make_column_selector(dtype_exclude=np.number)

preprocess_onehot = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), num_selector),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_selector),
    ],
    remainder="drop"
)

preprocess_scaled = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_selector),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_selector),
    ],
    remainder="drop"
)


def export_route_constraints(df: pd.DataFrame, out_path: str):
    """
    导出 airline -> from -> [to list] 供网页联动
    """
    need = ["Airline", "AirportFrom", "AirportTo"]
    for c in need:
        if c not in df.columns:
            return

    constraints = {}
    sub = df[need].dropna().copy()
    sub["Airline"] = sub["Airline"].astype(str)
    sub["AirportFrom"] = sub["AirportFrom"].astype(str)
    sub["AirportTo"] = sub["AirportTo"].astype(str)

    for (air, frm), grp in sub.groupby(["Airline", "AirportFrom"]):
        constraints.setdefault(air, {})
        constraints[air][frm] = sorted(grp["AirportTo"].unique().tolist())

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(constraints, f, ensure_ascii=False, indent=2)


def run_grid(name, pipe, grid, X_train, y_train, X_test, y_test, cv):
    gs = GridSearchCV(
        pipe,
        grid,
        scoring=SCORING,     # AUC
        cv=cv,
        n_jobs=N_JOBS,
        verbose=VERBOSE,
        refit=True
    )
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    y_pred = best.predict(X_test)

    y_prob = None
    if hasattr(best.named_steps["clf"], "predict_proba"):
        y_prob = best.predict_proba(X_test)[:, 1]

    res, cm = evaluate_binary(y_test, y_pred, y_prob=y_prob, name=f"{name}(best)")
    res["cv_best_roc_auc"] = float(gs.best_score_)

    return res, cm, gs.best_params_, best


# ===================== 风险折扣（不依赖 BasePrice，只输出折扣建议） =====================
def discount_suggestion(p: float,
                        thresholds=(0.2, 0.4, 0.6),
                        discounts=(0, -10, -30, -50)):
    """
    输入：延误概率 p（0~1）
    输出：风险等级 + 折扣建议（<=0，满足当天不涨价）
    """
    p = float(p)
    t1, t2, t3 = thresholds
    d0, d1, d2, d3 = discounts

    if p < t1:
        return "Low", d0
    elif p < t2:
        return "Medium", d1
    elif p < t3:
        return "High", d2
    else:
        return "VeryHigh", d3


def main():
    ensure_dir(RESULT_DIR)

    # 1) 读数据
    df = pd.read_excel(FILE_PATH)
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]

    if "Class" not in df.columns:
        raise ValueError("缺少列: Class")
    y = df["Class"].astype(int)

    # 2) 选择特征
    drop_cols = [c for c in ["Class", "Flight", "Time", "起飞时间", "飞行时间"] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    # 3) 切分训练/测试（分层）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    results, best_params, best_models = [], {}, {}

    # ========== LogReg（线性，小网格：4组） ==========
    logreg = Pipeline([
        ("feat", FeatureBuilderNoDelayRate()),
        ("prep", preprocess_scaled),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    logreg_grid = {
        "clf__C": [0.5, 1.0],
        "clf__class_weight": [None, "balanced"]
    }
    res, cm, bp, bm = run_grid("LogReg", logreg, logreg_grid, X_train, y_train, X_test, y_test, cv)
    results.append(res); best_params[res["model"]] = bp; best_models[res["model"]] = bm

    # ========== DecisionTree ==========
    dt = Pipeline([
        ("feat", FeatureBuilderNoDelayRate()),
        ("prep", preprocess_onehot),
        ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ])
    dt_grid = {
        "clf__max_depth": [10, None],
        "clf__min_samples_leaf": [1, 5],
        "clf__class_weight": [None, "balanced"]
    }
    res, cm, bp, bm = run_grid("DecisionTree", dt, dt_grid, X_train, y_train, X_test, y_test, cv)
    results.append(res); best_params[res["model"]] = bp; best_models[res["model"]] = bm

    # ========== RandomForest ==========
    rf = Pipeline([
        ("feat", FeatureBuilderNoDelayRate()),
        ("prep", preprocess_onehot),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS))
    ])
    rf_grid = {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [16, None],
        "clf__min_samples_leaf": [1, 2],
        "clf__max_features": ["sqrt"],
        "clf__class_weight": [None, "balanced_subsample"]
    }
    res, cm, bp, bm = run_grid("RandomForest", rf, rf_grid, X_train, y_train, X_test, y_test, cv)
    results.append(res); best_params[res["model"]] = bp; best_models[res["model"]] = bm

    # ========== KNN ==========
    knn = Pipeline([
        ("feat", FeatureBuilderNoDelayRate()),
        ("prep", preprocess_scaled),
        ("clf", KNeighborsClassifier())
    ])
    knn_grid = {
        "clf__n_neighbors": [21, 41],
        "clf__weights": ["distance"],
        "clf__p": [2]
    }
    res, cm, bp, bm = run_grid("KNN", knn, knn_grid, X_train, y_train, X_test, y_test, cv)
    results.append(res); best_params[res["model"]] = bp; best_models[res["model"]] = bm

    # ========== 汇总保存 ==========
    compare_df = pd.DataFrame(results).sort_values(by="auc", ascending=False)
    compare_path = os.path.join(RESULT_DIR, "model_compare_classifier.csv")
    compare_df.to_csv(compare_path, index=False, encoding="utf-8-sig")

    print("\n=== Compare (sorted by Test AUC) ===")
    print(compare_df)
    print("Saved:", compare_path)

    params_path = os.path.join(RESULT_DIR, "best_params_classifier.json")
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, ensure_ascii=False, indent=2)
    print("Saved:", params_path)

    # 选择测试集 AUC 最高的模型作为最终模型
    best_name = compare_df.iloc[0]["model"]
    final_model = best_models[best_name]

    model_path = os.path.join(RESULT_DIR, "best_model_classifier.joblib")
    joblib.dump(final_model, model_path)
    print("\nBest model (by Test AUC):", best_name)
    print("Saved:", model_path)

    # 导出航线约束（给网页联动用）
    route_path = os.path.join(RESULT_DIR, "route_constraints.json")
    export_route_constraints(df, route_path)
    print("Saved:", route_path)

    # ========== 示例：输出概率风险 + 折扣建议 ==========
    sample = X_test.iloc[0].to_dict()
    pred = int(final_model.predict(pd.DataFrame([sample]))[0])
    prob = float(final_model.predict_proba(pd.DataFrame([sample]))[:, 1][0])

    level, discount = discount_suggestion(prob)

    print("\nSample input:")
    print(sample)
    print(f"Pred class={pred} | Delay probability={prob:.6f}")
    print(f"RiskLevel={level} | DiscountSuggestion={discount}")

    print("\nDone. Check ./%s/" % RESULT_DIR)


if __name__ == "__main__":
    main()
