# app.py
# -*- coding: utf-8 -*-

import json
import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from feature_builder import FeatureBuilderNoDelayRate
import __main__
__main__.FeatureBuilderNoDelayRate = FeatureBuilderNoDelayRate



# ====== 路径 ======
RESULT_DIR = r"C:\Users\sijie\Desktop\flight app\results_cls_no_delayrate_fast_simple"
MODEL_PATH = os.path.join(RESULT_DIR, "best_model_classifier.joblib")
ROUTE_JSON = os.path.join(RESULT_DIR, "route_constraints.json")
DATA_PATH  = r"C:\Users\sijie\Desktop\flight app\副本航空公司延误数据集.xlsx"

# ====== 训练里出现过的列名（你报错里出现过这些）======
DEP_BIN_COL = "起飞时间离散化"
ARR_BIN_COL = "到达时间离散化"
ARR_TIME_COL = "到达时间"

app = FastAPI(title="Flight Delay Prediction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"模型文件不存在: {MODEL_PATH}")
if not os.path.exists(ROUTE_JSON):
    raise FileNotFoundError(f"联动JSON不存在: {ROUTE_JSON}")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"数据文件不存在: {DATA_PATH}")

model = joblib.load(MODEL_PATH)

with open(ROUTE_JSON, "r", encoding="utf-8") as f:
    route_constraints = json.load(f)

# ====== 读取 Excel（只做 options / 类型识别） ======
try:
    df_meta = pd.read_excel(DATA_PATH, nrows=5000)  # 多读点，避免只读 200 行导致 all 不全
except Exception:
    df_meta = pd.read_excel(DATA_PATH)

def _safe_unique_list(series):
    if series is None:
        return []
    return sorted(pd.Series(series).dropna().astype(str).unique().tolist())

airlines_all = _safe_unique_list(df_meta["Airline"]) if "Airline" in df_meta.columns else []
airports_all = sorted(set(
    (df_meta["AirportFrom"].dropna().astype(str).tolist() if "AirportFrom" in df_meta.columns else [])
    + (df_meta["AirportTo"].dropna().astype(str).tolist() if "AirportTo" in df_meta.columns else [])
))

routes_all = []
if "AirportFrom" in df_meta.columns and "AirportTo" in df_meta.columns:
    sub = df_meta[["AirportFrom", "AirportTo"]].dropna()
    routes_all = sorted((sub["AirportFrom"].astype(str) + "-" + sub["AirportTo"].astype(str)).unique().tolist())

def _infer_bin_mode(col: str):
    if col not in df_meta.columns:
        return None
    s = df_meta[col].dropna()
    if len(s) == 0:
        return None
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "string"

DEP_BIN_MODE = _infer_bin_mode(DEP_BIN_COL)
ARR_BIN_MODE = _infer_bin_mode(ARR_BIN_COL)

# ====== 折扣：更细（8档） ======
def discount_suggestion(p: float):
    p = float(p)
    bins = [
        (0.10, "VeryLow",   0),
        (0.20, "Low",      -5),
        (0.30, "Medium",  -10),
        (0.40, "MedHigh", -15),
        (0.50, "High",    -25),
        (0.60, "VeryHigh",-35),
        (0.70, "Severe",  -45),
        (1.01, "Extreme", -55),
    ]
    for th, label, disc in bins:
        if p < th:
            return label, disc
    return "Extreme", -55

# ====== 时间段编码（上午/下午/晚上） ======
def label_to_code(label: str) -> int:
    s = str(label).strip()
    if s == "上午": return 0
    if s == "下午": return 1
    if s == "晚上": return 2
    raise HTTPException(status_code=422, detail="DepBin/ArrBin 只能是：上午 / 下午 / 晚上")

def code_to_label(code: int) -> str:
    return {0:"上午", 1:"下午", 2:"晚上"}.get(int(code), "未知")

def encode_bin_from_label(label: str, mode: str):
    code = label_to_code(label)
    if mode == "numeric":
        return int(code)
    if mode == "string":
        return code_to_label(code)
    return None

# ====== 输入 ======
class PredictIn(BaseModel):
    Airline: str
    AirportFrom: str
    AirportTo: str
    DayOfWeek: int
    Length: float
    DepBin: str   # 上午/下午/晚上
    ArrBin: str   # 上午/下午/晚上

@app.get("/")
def home():
    return {"status": "ok", "message": "API is running. Go to /docs for testing."}

@app.get("/options")
def options():
    return {
        "constraints": route_constraints,
        "all": {
            "airlines": airlines_all,
            "airports": airports_all,
            "routes": routes_all
        },
        "timebin_mode": {
            "dep_col": DEP_BIN_COL,
            "dep_mode": DEP_BIN_MODE,
            "arr_col": ARR_BIN_COL,
            "arr_mode": ARR_BIN_MODE
        }
    }

@app.get("/debug/expected")
def debug_expected():
    cols = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None
    return {"expected_columns": cols, "has_feature_names_in": bool(cols)}

@app.post("/predict")
def predict(x: PredictIn):
    # 组装 row（先放基础列）
    row = {
        "Airline": str(x.Airline),
        "AirportFrom": str(x.AirportFrom),
        "AirportTo": str(x.AirportTo),
        "DayOfWeek": int(x.DayOfWeek),
        "Length": float(x.Length),
    }

    # 训练里出现过的中文列：如果模型要，就补
    # ARR_TIME_COL 一般是数值到达时间，但你现在用的是时间段模式，模型没用它也没关系
    # 这里给个可用值（NA 会被补 np.nan）
    if ARR_TIME_COL:
        row[ARR_TIME_COL] = np.nan

    # ✅ 按训练时真实类型编码（中文 or 数字）
    dep_bin_val = encode_bin_from_label(x.DepBin, DEP_BIN_MODE) if DEP_BIN_MODE else None
    arr_bin_val = encode_bin_from_label(x.ArrBin, ARR_BIN_MODE) if ARR_BIN_MODE else None
    if dep_bin_val is not None:
        row[DEP_BIN_COL] = dep_bin_val
    if arr_bin_val is not None:
        row[ARR_BIN_COL] = arr_bin_val

    df = pd.DataFrame([row])

    # ✅ 对齐到模型训练时输入列：缺的补 np.nan，多的删
    expected = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None
    if expected:
        for c in expected:
            if c not in df.columns:
                df[c] = np.nan
        df = df[expected]

    try:
        p = float(model.predict_proba(df)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {repr(e)}")

    level, disc = discount_suggestion(p)

    return {
        "delay_probability": p,
        "delay_probability_percent": round(p * 100, 2),
        "risk_level": level,
        "discount_percent": disc,

        "dep_bin_value_sent": dep_bin_val,
        "arr_bin_value_sent": arr_bin_val,

        "expected_has_time_cols": {
            "DepTime_in_expected": (expected and "DepTime" in expected),
            "ArrTime_in_expected": (expected and "ArrTime" in expected),
            "dep_bin_in_expected": (expected and DEP_BIN_COL in expected),
            "arr_bin_in_expected": (expected and ARR_BIN_COL in expected),
            "arr_timecol_in_expected": (expected and ARR_TIME_COL in expected),
        }
    }
