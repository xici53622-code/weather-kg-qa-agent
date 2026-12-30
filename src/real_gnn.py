"""真实观测数据上的 GCN 天气关联挖掘与链接预测实验。

从 102,123 条真实站点逐日观测中统计构建异构图：
  站点节点(58) + 城市节点(3) + 天气现象节点(6) + 气象要素节点(5)
边类型：
  1) 站点 -> 所属城市（元数据）
  2) 站点 -> 高频天气现象（出现率相对全局提升 >= 1.25 且样本数 >= 50）
  3) 气象要素 -> 天气现象（Cohen's d 效果量 >= 0.20 的显著统计关联）
以 20% 的「站点-天气现象」边作为测试集做链接预测，输出 AUC / Hit@10 与挖掘出的Top关联。
"""
import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np

from .config import ARTIFACTS_DIR, DATA_DIR
from .gnn_model import WeatherGCN, _auc

PHENOMENA = ["rain", "fog", "cloudy", "sunny", "haze", "thunder"]
ELEMENTS = ["temperature", "pressure", "humidity", "wind_speed", "visibility"]
ELEMENT_CN = {"temperature": "温度", "pressure": "气压", "humidity": "湿度",
              "wind_speed": "风速", "visibility": "能见度"}
PHEN_CN = {"rain": "降雨", "fog": "大雾", "cloudy": "多云", "sunny": "晴",
           "haze": "霾", "thunder": "雷暴"}


def load_rows():
    with open(DATA_DIR / "real_observations.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_graph(rows, lift_threshold=1.25, min_count=50, effect_threshold=0.20, seed=42):
    by_station = defaultdict(list)
    by_city = defaultdict(list)
    for r in rows:
        by_station[r["station"]].append(r)
        by_city[r["city"]].append(r)

    stations = sorted(by_station)
    cities = sorted(by_city)
    nodes = ([f"站:{s}" for s in stations]
             + [f"城:{c}" for c in cities]
             + [f"象:{p}" for p in PHENOMENA]
             + [f"素:{e}" for e in ELEMENTS])
    idx = {name: i for i, name in enumerate(nodes)}
    station_idx = {s: idx[f"站:{s}"] for s in stations}
    phen_idx = {p: idx[f"象:{p}"] for p in PHENOMENA}
    city_idx = {c: idx[f"城:{c}"] for c in cities}
    elem_idx = {e: idx[f"素:{e}"] for e in ELEMENTS}

    n = len(nodes)
    # 节点特征：类型 one-hot(4) + 站点气候统计/全局统计(8)
    type_dims = {"站": 0, "城": 1, "象": 2, "素": 3}
    feat = np.zeros((n, 12), dtype=np.float64)
    for name, i in idx.items():
        feat[i, type_dims[name.split(":")[0]]] = 1.0

    def flag_rate(rs, flag):
        return sum(1 for r in rs if flag in r["phenomena"].split(",")) / len(rs)

    global_rates = {p: flag_rate(rows, p) for p in PHENOMENA}
    for s, rs in by_station.items():
        i = station_idx[s]
        vals = lambda k: np.array([float(r[k]) for r in rs if r[k] != ""], dtype=np.float64)
        feat[i, 4] = vals("temperature").mean() / 20.0
        feat[i, 5] = (vals("pressure").mean() - 1000.0) / 20.0
        feat[i, 6] = vals("humidity").mean() / 50.0
        feat[i, 7] = vals("wind_speed").mean() / 5.0
        feat[i, 8] = flag_rate(rs, "fog")
        feat[i, 9] = flag_rate(rs, "rain")
        feat[i, 10] = flag_rate(rs, "haze")
        feat[i, 11] = flag_rate(rs, "thunder")
    for c, rs in by_city.items():
        i = city_idx[c]
        feat[i, 4] = np.mean([float(r["temperature"]) for r in rs]) / 20.0
        feat[i, 6] = np.mean([float(r["humidity"]) for r in rs]) / 50.0
        feat[i, 8] = flag_rate(rs, "fog")
        feat[i, 9] = flag_rate(rs, "rain")
    for p in PHENOMENA:
        i = phen_idx[p]
        feat[i, 8] = global_rates[p]
    for e in ELEMENTS:
        i = elem_idx[e]
        all_v = np.array([float(r[e]) for r in rows if r[e] != ""], dtype=np.float64)
        feat[i, 4] = all_v.mean() / (all_v.std() + 1e-8)
        feat[i, 11] = np.log(len(all_v)) / 12.0

    city_edges = [(station_idx[s], city_idx[by_station[s][0]["city"]]) for s in stations]

    station_phen_edges = []
    mined_station_assoc = []
    for s, rs in by_station.items():
        for p in PHENOMENA:
            cnt = sum(1 for r in rs if p in r["phenomena"].split(","))
            rate = cnt / len(rs)
            lift = rate / (global_rates[p] + 1e-12)
            if cnt >= min_count and lift >= lift_threshold:
                station_phen_edges.append((station_idx[s], phen_idx[p]))
                mined_station_assoc.append({
                    "station": s, "city": rs[0]["city"], "phenomenon": PHEN_CN[p],
                    "count": cnt, "rate": round(rate, 4),
                    "global_rate": round(global_rates[p], 4), "lift": round(lift, 3),
                })

    element_phen_edges = []
    mined_element_assoc = []
    for e in ELEMENTS:
        all_v = np.array([float(r[e]) for r in rows if r[e] != ""], dtype=np.float64)
        mu, sd = all_v.mean(), all_v.std() + 1e-8
        for p in PHENOMENA:
            pos = np.array([float(r[e]) for r in rows
                            if p in r["phenomena"].split(",") and r[e] != ""], dtype=np.float64)
            neg = np.array([float(r[e]) for r in rows
                            if p not in r["phenomena"].split(",") and r[e] != ""], dtype=np.float64)
            if len(pos) < 30 or len(neg) < 30:
                continue
            d = (pos.mean() - neg.mean()) / math.sqrt((pos.var() + neg.var()) / 2 + 1e-8)
            if abs(d) >= effect_threshold:
                element_phen_edges.append((elem_idx[e], phen_idx[p]))
                mined_element_assoc.append({
                    "element": ELEMENT_CN[e], "phenomenon": PHEN_CN[p],
                    "cohens_d": round(float(d), 3),
                    "phenomenon_mean": round(float(pos.mean()), 2),
                    "other_mean": round(float(neg.mean()), 2),
                    "direction": "偏高" if d > 0 else "偏低",
                })

    mined_station_assoc.sort(key=lambda x: -x["lift"])
    mined_element_assoc.sort(key=lambda x: -abs(x["cohens_d"]))
    return {
        "nodes": nodes, "idx": idx, "feat": feat,
        "station_idx": station_idx, "phen_idx": phen_idx, "elem_idx": elem_idx,
        "city_edges": city_edges,
        "station_phen_edges": station_phen_edges,
        "element_phen_edges": element_phen_edges,
        "mined_station_assoc": mined_station_assoc,
        "mined_element_assoc": mined_element_assoc,
        "global_rates": global_rates,
    }


def train_and_evaluate(epochs=400, save=True, seed=42):
    rows = load_rows()
    g = build_graph(rows, seed=seed)
    n = len(g["nodes"])
    rng = np.random.default_rng(seed)
    pos = g["station_phen_edges"]
    perm = rng.permutation(len(pos))
    n_test = max(1, int(0.2 * len(pos)))
    test_edges = [pos[i] for i in perm[:n_test]]
    train_assoc = [pos[i] for i in perm[n_test:]]
    train_edges = g["city_edges"] + g["element_phen_edges"] + train_assoc
    adj = np.zeros((n, n), dtype=np.float64)
    for u, v in train_edges:
        adj[u, v] = adj[v, u] = 1.0

    model = WeatherGCN(adj, g["feat"], hidden_dim=24, out_dim=24, seed=11).fit(
        train_edges, epochs=epochs, forbidden=set(test_edges)
    )
    phen_nodes = list(g["phen_idx"].values())
    # 同类型负样本：站点 × 未观测/未入选的天气现象
    valid_neg = [(u, v) for u in g["station_idx"].values() for v in phen_nodes
                 if u != v and adj[u, v] == 0 and (u, v) not in set(test_edges)]
    neg_test = [valid_neg[i] for i in rng.permutation(len(valid_neg))[:len(test_edges) * 3]]
    pairs = test_edges + neg_test
    labels = np.array([1] * len(test_edges) + [0] * len(neg_test))
    auc = _auc(model.scores(pairs), labels)

    hit1 = 0
    reciprocal_ranks = []
    for u, v in test_edges:
        cand = [c for c in phen_nodes if adj[u, c] == 0]
        scores = model.scores([(u, c) for c in cand])
        true_score = model.scores([(u, v)])[0]
        rank = int((scores > true_score).sum()) + 1
        if rank == 1:
            hit1 += 1
        reciprocal_ranks.append(1.0 / rank)
    hit_at_1 = hit1 / max(1, len(test_edges))
    mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

    report = {
        "dataset": "data/real_observations.csv（真实观测统计构图）",
        "source": "https://github.com/Youcout/weather_prediction",
        "node_count": n,
        "node_types": {"station": len(g["station_idx"]), "city": 3,
                       "phenomenon": len(g["phen_idx"]), "element": len(g["elem_idx"])},
        "edge_rules": {
            "station_to_city": "站点所属城市",
            "station_to_phenomenon": f"出现率提升>=1.25且样本数>=50（全局出现率：{ {PHEN_CN[k]: v for k, v in g['global_rates'].items()} }）",
            "element_to_phenomenon": "Cohen's d >= 0.20",
        },
        "train_edges": len(train_edges),
        "test_edges": len(test_edges),
        "negative_test_edges": len(neg_test),
        "auc": round(auc, 4),
        "hit_at_1": round(hit_at_1, 4),
        "mrr": round(mrr, 4),
        "ranking_note": "候选集为 6 类天气现象节点，故采用 Hit@1 与 MRR（Hit@10 恒为 1 无区分度）",
        "top_station_associations": g["mined_station_assoc"][:15],
        "element_associations": g["mined_element_assoc"],
    }
    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(ARTIFACTS_DIR / "real_gnn_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        np.savez(ARTIFACTS_DIR / "real_gnn_embeddings.npz",
                 H=model.H, names=np.array(g["nodes"]))
    return model, report


if __name__ == "__main__":
    _, r = train_and_evaluate()
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("associations")},
                     ensure_ascii=False, indent=2))
    print("top station associations:", json.dumps(r["top_station_associations"][:5], ensure_ascii=False))
    print("element associations:", json.dumps(r["element_associations"], ensure_ascii=False))
