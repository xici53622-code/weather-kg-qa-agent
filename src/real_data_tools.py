"""面向 MCP / HTTP API 的真实观测数据查询与 RNN 预测工具。"""
import csv
import json
import statistics
from collections import Counter

import numpy as np

from .config import ARTIFACTS_DIR, DATA_DIR
from .real_rnn import CLASSES, FEATURES, SEQ_LEN

_ROWS = None


def get_rows():
    global _ROWS
    if _ROWS is None:
        with open(DATA_DIR / "real_observations.csv", encoding="utf-8-sig", newline="") as f:
            _ROWS = list(csv.DictReader(f))
    return _ROWS


def query_observations(city=None, station=None, start_date=None, end_date=None,
                       weather_label=None, limit=10):
    rows = [
        r for r in get_rows()
        if (city is None or r["city"] == city)
        and (station is None or r["station"] == station)
        and (start_date is None or r["date"] >= start_date)
        and (end_date is None or r["date"] <= end_date)
        and (weather_label is None or r["weather_label"] == weather_label)
    ]
    rows.sort(key=lambda r: r["date"])
    return {
        "matched_count": len(rows),
        "returned": len(rows[:limit]),
        "records": rows[:limit],
    }


def weather_stats(city=None, start_date=None, end_date=None):
    rows = [
        r for r in get_rows()
        if (city is None or r["city"] == city)
        and (start_date is None or r["date"] >= start_date)
        and (end_date is None or r["date"] <= end_date)
    ]
    if not rows:
        return {"matched_count": 0, "note": "无匹配观测记录"}
    def mean_of(k):
        v = [float(r[k]) for r in rows if r[k] != ""]
        return round(statistics.mean(v), 2) if v else None
    flags = Counter(p for r in rows for p in r["phenomena"].split(",") if p)
    return {
        "matched_count": len(rows),
        "stations": len({r["station"] for r in rows}),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        "mean_temperature_c": mean_of("temperature"),
        "mean_pressure_hpa": mean_of("pressure"),
        "mean_humidity_pct": mean_of("humidity"),
        "mean_wind_speed_ms": mean_of("wind_speed"),
        "mean_visibility_m": mean_of("visibility"),
        "min_temperature_c": round(min(float(r["temperature"]) for r in rows), 2),
        "max_temperature_c": round(max(float(r["temperature"]) for r in rows), 2),
        "phenomenon_rate_pct": {k: round(100 * v / len(rows), 2) for k, v in flags.most_common()},
        "single_label_distribution": dict(Counter(r["weather_label"] for r in rows)),
    }


def association_query(phenomenon=None):
    p = ARTIFACTS_DIR / "real_gnn_report.json"
    if not p.exists():
        return {"error": "请先运行 python -m src.real_gnn"}
    report = json.load(open(p, encoding="utf-8"))
    elems = report["element_associations"]
    stations = report["top_station_associations"]
    if phenomenon:
        elems = [x for x in elems if x["phenomenon"] == phenomenon]
        stations = [x for x in stations if x["phenomenon"] == phenomenon]
    return {
        "phenomenon_filter": phenomenon,
        "element_associations": elems,
        "top_station_associations": stations[:10],
        "note": "Cohen's d 为真实观测组间效果量；lift 为站点出现率相对全局出现率倍数",
    }


_RNN = None


def predict_from_history(station, end_date=None):
    """取站点连续 7 天真实观测，预测次日天气现象类别。"""
    global _RNN
    rows = [r for r in get_rows() if r["station"] == station]
    if end_date:
        rows = [r for r in rows if r["date"] <= end_date]
    rows.sort(key=lambda r: r["date"])
    if len(rows) < SEQ_LEN:
        return {"error": f"站点 {station} 有效连续观测不足 {SEQ_LEN} 条"}
    window = rows[-SEQ_LEN:]
    x = np.array([[float(r[k]) if r[k] != "" else np.nan for k in FEATURES]
                  for r in window], dtype=np.float64)
    w = np.load(ARTIFACTS_DIR / "real_rnn_weights.npz")
    x = (x - w["mean"]) / w["std"]
    h = np.zeros((1, w["b"].shape[0]))
    states = [h]
    for t in range(SEQ_LEN):
        h = np.tanh(x[None, t, :] @ w["Wxh"] + h @ w["Whh"] + w["b"])
        states.append(h)
    pooled = np.mean(np.concatenate(states[-4:], axis=0), axis=0)
    probs = np.exp(pooled @ w["Why"] + w["by"])
    probs = (probs / probs.sum()).ravel()
    return {
        "station": station,
        "history_start": window[0]["date"],
        "history_end": window[-1]["date"],
        "predicted_next_day_label": CLASSES[int(probs.argmax())],
        "confidence": round(float(probs.max()), 4),
        "class_probabilities": {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))},
        "last_observed_label": window[-1]["weather_label"],
        "model": "real_rnn_weights.npz（2013-2016 真实观测训练，2017 测试 Acc 0.6363）",
    }
