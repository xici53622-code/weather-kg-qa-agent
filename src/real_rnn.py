"""真实观测数据上的 RNN 次日天气现象分类实验。

任务：给定某站点连续 7 天的 6 项气象要素观测（温度、气压、湿度、风速、能见度、降水量），
预测第 8 天的天气现象类别（rain / fog / clear / cloudy / haze）。
按时间顺序切分：2013-01-01 ~ 2016-12-31 训练，2017-01-01 ~ 2017-12-31 测试，杜绝未来信息泄漏。
"""
import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .config import ARTIFACTS_DIR, DATA_DIR
from .rnn_model import WeatherRNN

FEATURES = ["temperature", "pressure", "humidity", "wind_speed", "visibility", "rain20"]
CLASSES = ["rain", "fog", "clear", "cloudy", "haze"]
SEQ_LEN = 7
SPLIT_DATE = "2017-01-01"


def load_windows(seq_len=SEQ_LEN):
    path = DATA_DIR / "real_observations.csv"
    by_station = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                d = date.fromisoformat(row["date"])
            except ValueError:
                continue
            vals = [float(row[k]) if row[k] != "" else np.nan for k in FEATURES]
            by_station[row["station"]].append((d, vals, row["weather_label"]))

    xs, ys, prev_labels, dates = [], [], [], []
    for station, records in by_station.items():
        records.sort(key=lambda r: r[0])
        # 仅保留日期连续的窗口，避免跨缺测日插值造假
        run = []
        prev_day = None
        for d, vals, lab in records:
            if prev_day is not None and d - prev_day != timedelta(days=1):
                run = []
            run.append((d, vals, lab))
            prev_day = d
            if len(run) >= seq_len + 1:
                window, target = run[-(seq_len + 1):], run[-1]
                xs.append([w[1] for w in window])
                ys.append(CLASSES.index(target[2]))
                prev_labels.append(CLASSES.index(window[-2][2]))
                dates.append(target[0].isoformat())
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.int64)
    prev = np.array(prev_labels, dtype=np.int64)
    return x, y, prev, dates


def fill_missing(x, medians=None):
    x = x.copy()
    if medians is None:
        medians = np.nanmedian(x.reshape(-1, x.shape[-1]), axis=0)
    medians = np.nan_to_num(medians, nan=0.0)
    for j, m in enumerate(medians):
        col = x[:, :, j]
        mask = ~np.isfinite(col)
        col[mask] = m
        x[:, :, j] = col
    return x, medians


def confusion_and_prf(y_true, y_pred):
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        per_class[name] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(2 * prec * rec / (prec + rec + 1e-12)), 4),
            "support": int(cm[i, :].sum()),
        }
    return cm.tolist(), per_class


def train_and_evaluate(epochs=18, batch_size=2048, lr=0.004, save=True):
    x, y, prev, dates = load_windows()
    tr_mask = np.array([d < SPLIT_DATE for d in dates])
    te_mask = ~tr_mask
    x_tr, medians = fill_missing(x[tr_mask])
    y_tr = y[tr_mask]
    y_te = y[te_mask]
    x_te, _ = fill_missing(x[te_mask], medians)

    model = WeatherRNN(input_dim=len(FEATURES), hidden_dim=24, output_dim=len(CLASSES), seed=7)
    model.fit_batches(x_tr, y_tr, epochs=epochs, batch_size=batch_size, lr=lr)
    pred = model.predict(x_te)

    # 基线 1：训练集多数类；基线 2：持续性（预测前一天天气现象）
    majority = Counter(y_tr.tolist()).most_common(1)[0][0]
    acc_majority = float((y_te == majority).mean())
    acc_persistence = float((y_te == prev[te_mask]).mean())
    acc_model = float((y_te == pred).mean())
    cm, per_class = confusion_and_prf(y_te, pred)

    def macro_f1_of(preds):
        _, pc = confusion_and_prf(y_te, preds)
        return round(float(np.mean([v["f1"] for v in pc.values()])), 4)

    report = {
        "dataset": "data/real_observations.csv（中国地面站点真实逐日观测，2013-2017）",
        "source": "https://github.com/Youcout/weather_prediction",
        "task": "连续 7 天 × 6 要素 -> 次日天气现象 5 分类",
        "features": FEATURES,
        "classes": CLASSES,
        "seq_len": SEQ_LEN,
        "split": f"train < {SPLIT_DATE}, test >= {SPLIT_DATE}（按时间顺序，无未来泄漏）",
        "train_samples": int(tr_mask.sum()),
        "test_samples": int(te_mask.sum()),
        "train_class_distribution": dict(Counter(CLASSES[i] for i in y_tr)),
        "test_class_distribution": dict(Counter(CLASSES[i] for i in y_te)),
        "baselines": {
            "majority_class": {"label": CLASSES[majority], "accuracy": round(acc_majority, 4),
                               "macro_f1": macro_f1_of(np.full_like(y_te, majority))},
            "persistence_previous_day": {"accuracy": round(acc_persistence, 4),
                                         "macro_f1": macro_f1_of(prev[te_mask])},
        },
        "rnn": {
            "hidden_dim": 24, "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "test_accuracy": round(acc_model, 4),
            "test_macro_f1": macro_f1_of(pred),
            "gain_over_majority": round(acc_model - acc_majority, 4),
            "gain_over_persistence": round(acc_model - acc_persistence, 4),
            "per_class": per_class,
            "confusion_matrix": {"rows_true_cols_pred": CLASSES, "matrix": cm},
        },
    }
    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(ARTIFACTS_DIR / "real_rnn_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        np.savez(
            ARTIFACTS_DIR / "real_rnn_weights.npz",
            Wxh=model.Wxh, Whh=model.Whh, b=model.b, Why=model.Why, by=model.by,
            mean=model.mean, std=model.std,
        )
    return model, report


if __name__ == "__main__":
    _, r = train_and_evaluate()
    print(json.dumps({k: v for k, v in r.items() if k not in ("rnn",)}, ensure_ascii=False, indent=2))
    print("rnn:", json.dumps({k: v for k, v in r["rnn"].items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))
