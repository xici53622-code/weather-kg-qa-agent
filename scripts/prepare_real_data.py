"""真实观测数据清洗 + 基于真实统计扩充知识语料 + 生成真实数据评测题。

输入：data/raw/weather_raw.csv（由 scripts/download_dataset.py 下载）
输出：
  - data/real_observations.csv      清洗后的逐日观测（核心 4 要素完整）
  - data/real_corpus.json           由真实统计生成的可溯源知识文档
  - data/real_eval_questions.json   基于真实统计答案的评测题
  - artifacts/data_profile.json     数据来源、清洗日志、统计画像

所有文档中的数字均由本脚本从原始观测实时计算，不手工编造。
"""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "weather_raw.csv"
CLEAN = ROOT / "data" / "real_observations.csv"
CORPUS = ROOT / "data" / "real_corpus.json"
EVAL = ROOT / "data" / "real_eval_questions.json"
PROFILE = ROOT / "artifacts" / "data_profile.json"

# 原始数据中 999999.0 为缺测哨兵值；以下为各要素物理合理区间
RANGES = {
    "pressure": (800.0, 1100.0),       # hPa
    "wind_speed": (0.0, 60.0),         # m/s
    "wind_direction": (0.0, 360.0),    # 度
    "temperature": (-40.0, 50.0),      # ℃
    "humidity": (0.0, 100.0),          # %
    "rain20": (0.0, 500.0),            # mm
    "rain08": (0.0, 500.0),            # mm
    "cloud": (0.0, 100.0),             # %
    "visibility": (0.0, 50000.0),      # m
}
CORE = ["temperature", "pressure", "humidity", "wind_speed"]
FLAGS = ["sunny", "cloudy", "rain", "fog", "haze", "dust", "thunder", "lightning", "snow", "hail", "wind"]


def valid(row, key):
    try:
        v = float(row[key])
    except (TypeError, ValueError):
        return None
    lo, hi = RANGES[key]
    return v if lo <= v <= hi else None


def label_of(row):
    """按气象优先级把多标签天气现象归一为单标签（用于监督学习）。"""
    if row["rain"] == "1" or row["snow"] == "1" or row["hail"] == "1":
        return "rain"
    if row["fog"] == "1":
        return "fog"
    if row["thunder"] == "1" or row["lightning"] == "1":
        return "rain"
    if row["haze"] == "1" or row["dust"] == "1":
        return "haze"
    if row["cloudy"] == "1":
        return "cloudy"
    return "clear"


def clean():
    seen = set()
    rows = []
    n_raw = n_dup = n_bad_core = 0
    sentinel_drops = Counter()
    with open(RAW, encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            n_raw += 1
            key = (raw["date"], raw["station"])
            if key in seen:
                n_dup += 1
                continue
            seen.add(key)
            vals = {}
            bad = False
            for k in RANGES:
                v = valid(raw, k)
                if v is None and raw.get(k) not in (None, ""):
                    sentinel_drops[k] += 1
                vals[k] = "" if v is None else v
                if k in CORE and v is None:
                    bad = True
            if bad:
                n_bad_core += 1
                continue
            row = {
                "date": f"{raw['date'][:4]}-{raw['date'][4:6]}-{raw['date'][6:8]}",
                "station": raw["station"],
                "city": raw["city"],
                "county": raw["county"],
                **{k: vals[k] for k in CORE + ["visibility", "rain20", "rain08", "cloud", "wind_direction"]},
                "weather_label": label_of(raw),
                "phenomena": ",".join(x for x in FLAGS if raw[x] == "1"),
            }
            rows.append(row)

    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    fields = ["date", "station", "city", "county"] + CORE + [
        "visibility", "rain20", "rain08", "cloud", "wind_direction", "weather_label", "phenomena"
    ]
    with open(CLEAN, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    profile = {
        "source": "https://github.com/Youcout/weather_prediction (datasets/weather.csv)",
        "raw_file": "data/raw/weather_raw.csv",
        "clean_file": "data/real_observations.csv",
        "raw_rows": n_raw,
        "duplicate_date_station_dropped": n_dup,
        "core_missing_dropped": n_bad_core,
        "clean_rows": len(rows),
        "stations": len({r["station"] for r in rows}),
        "cities": dict(Counter(r["city"] for r in rows)),
        "date_min": min(r["date"] for r in rows),
        "date_max": max(r["date"] for r in rows),
        "sentinel_or_outlier_drops_per_field": dict(sentinel_drops),
        "label_distribution": dict(Counter(r["weather_label"] for r in rows)),
        "phenomena_distribution": dict(Counter(
            p for r in rows for p in r["phenomena"].split(",") if p
        )),
        "numeric_summary": {},
    }
    for k in ["temperature", "pressure", "humidity", "wind_speed", "visibility", "rain20"]:
        v = [float(r[k]) for r in rows if r[k] != ""]
        profile["numeric_summary"][k] = {
            "count": len(v),
            "mean": round(statistics.mean(v), 3),
            "std": round(statistics.pstdev(v), 3),
            "min": round(min(v), 2),
            "max": round(max(v), 2),
        }
    return rows, profile


def mean_of(rows, key):
    v = [float(r[key]) for r in rows if r[key] != ""]
    return round(statistics.mean(v), 2) if v else None


def pct(rows, flag):
    return round(100.0 * sum(1 for r in rows if flag in r["phenomena"].split(",")) / len(rows), 2)


def build_corpus(rows, profile):
    docs = []
    by_city = defaultdict(list)
    by_label = defaultdict(list)
    by_station = defaultdict(list)
    by_season = defaultdict(list)
    for r in rows:
        by_city[r["city"]].append(r)
        by_label[r["weather_label"]].append(r)
        by_station[(r["city"], r["station"])].append(r)
        m = int(r["date"][5:7])
        by_season[{12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
                   6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}[m]].append(r)

    def add(doc_id, title, content, entities, source):
        docs.append({"id": doc_id, "title": title, "content": content,
                     "entities": entities, "source": source})

    src = "真实观测统计：中国地面站点逐日数据（2013-2017）"

    add("real_overview", "真实观测数据集总览（2013-2017 京沪渝）",
        f"地面气象站真实观测共 {profile['clean_rows']} 条，覆盖 {profile['stations']} 个站点、"
        f"北京 上海 重庆 3 个城市，时间范围 {profile['date_min']} 至 {profile['date_max']}。"
        f"平均温度 {profile['numeric_summary']['temperature']['mean']} 摄氏度，"
        f"平均气压 {profile['numeric_summary']['pressure']['mean']} 百帕，"
        f"平均湿度 {profile['numeric_summary']['humidity']['mean']}%，"
        f"平均风速 {profile['numeric_summary']['wind_speed']['mean']} 米每秒。"
        f"最低温度 {profile['numeric_summary']['temperature']['min']} 摄氏度，"
        f"最高温度 {profile['numeric_summary']['temperature']['max']} 摄氏度。",
        ["地面气象站", "温度", "气压", "湿度", "风速", "北京", "上海", "重庆"], src)

    city_ent = {
        "北京市": ["北京", "地面气象站"],
        "上海市": ["上海", "沿海", "地面气象站"],
        "重庆市": ["重庆", "山区", "地面气象站"],
    }
    for city, rs in sorted(by_city.items()):
        hot = max(rs, key=lambda r: float(r["temperature"]))
        cold = min(rs, key=lambda r: float(r["temperature"]))
        add(f"real_city_{city}", f"真实观测：{city}气候与天气现象统计",
            f"{city}共 {len(rs)} 条逐日观测，站点 {len({r['station'] for r in rs})} 个。"
            f"平均温度 {mean_of(rs, 'temperature')} 摄氏度，平均气压 {mean_of(rs, 'pressure')} 百帕，"
            f"平均湿度 {mean_of(rs, 'humidity')}%，平均风速 {mean_of(rs, 'wind_speed')} 米每秒，"
            f"平均能见度 {mean_of(rs, 'visibility')} 米。"
            f"大雾出现率 {pct(rs, 'fog')}%，降雨出现率 {pct(rs, 'rain')}%，"
            f"雷暴出现率 {pct(rs, 'thunder')}%，霾出现率 {pct(rs, 'haze')}%。"
            f"极端最高温度 {hot['temperature']} 摄氏度出现在 {hot['date']} {hot['station']}，"
            f"极端最低温度 {cold['temperature']} 摄氏度出现在 {cold['date']} {cold['station']}。",
            city_ent.get(city, [city]), src)

    for season, rs in sorted(by_season.items()):
        add(f"real_season_{season}", f"真实观测：{season}气象要素特征",
            f"{season}共 {len(rs)} 条观测，平均温度 {mean_of(rs, 'temperature')} 摄氏度，"
            f"平均气压 {mean_of(rs, 'pressure')} 百帕，平均湿度 {mean_of(rs, 'humidity')}%，"
            f"平均风速 {mean_of(rs, 'wind_speed')} 米每秒；降雨出现率 {pct(rs, 'rain')}%，"
            f"大雾出现率 {pct(rs, 'fog')}%，雷暴出现率 {pct(rs, 'thunder')}%。",
            [season, "温度", "气压", "湿度", "风速", "降雨", "大雾", "雷暴"], src)

    # 关联统计：降雨/大雾/霾 与 气压、湿度、能见度、风速的差异
    assoc_specs = [
        ("rain", "降雨", ["降雨", "气压", "湿度", "能见度", "降水量"]),
        ("fog", "大雾", ["大雾", "湿度", "能见度", "风速", "辐射冷却"]),
        ("haze", "霾", ["霾", "湿度", "能见度", "风速"]),
        ("thunder", "雷暴", ["雷暴", "对流", "温度", "湿度", "降水量"]),
    ]
    for flag, cname, ents in assoc_specs:
        pos = [r for r in rows if flag in r["phenomena"].split(",")]
        neg = [r for r in rows if flag not in r["phenomena"].split(",")]
        if not pos:
            continue
        add(f"real_assoc_{flag}", f"真实观测：{cname}天气的要素对比",
            f"{cname}样本 {len(pos)} 条，非{cname}样本 {len(neg)} 条。"
            f"{cname}日平均气压 {mean_of(pos, 'pressure')} 百帕（非{cname} {mean_of(neg, 'pressure')} 百帕），"
            f"平均湿度 {mean_of(pos, 'humidity')}%（非{cname} {mean_of(neg, 'humidity')}%），"
            f"平均温度 {mean_of(pos, 'temperature')} 摄氏度（非{cname} {mean_of(neg, 'temperature')} 摄氏度），"
            f"平均风速 {mean_of(pos, 'wind_speed')} 米每秒（非{cname} {mean_of(neg, 'wind_speed')} 米每秒），"
            f"平均能见度 {mean_of(pos, 'visibility')} 米（非{cname} {mean_of(neg, 'visibility')} 米），"
            f"平均降水量 {mean_of(pos, 'rain20')} 毫米（非{cname} {mean_of(neg, 'rain20')} 毫米）。",
            ents, src)

    # 单标签类别统计（对应 RNN 实验标签体系）
    label_cn = {"rain": "降雨", "fog": "大雾", "clear": "晴", "cloudy": "多云", "haze": "霾"}
    parts = [f"{label_cn.get(k, k)} {len(v)} 条（{round(100*len(v)/len(rows),2)}%）"
             for k, v in sorted(by_label.items(), key=lambda x: -len(x[1]))]
    add("real_label_dist", "真实观测：天气现象单标签分布",
        "按降雨优先、大雾其次、霾与多云再次的优先级归一后，" + "；".join(parts) +
        "。该分布作为次日天气现象分类实验的类别先验与多数类基线。",
        ["降雨", "大雾", "晴", "多云", "地面气象站"], src)

    # 观测最多的 8 个站点画像
    top_stations = sorted(by_station.items(), key=lambda x: -len(x[1]))[:8]
    for (city, station), rs in top_stations:
        add(f"real_station_{station}", f"真实观测：{city}{station}站点统计",
            f"{city}{station}站点共 {len(rs)} 条逐日观测，时间 {rs[0]['date']} 至 {rs[-1]['date']}。"
            f"平均温度 {mean_of(rs, 'temperature')} 摄氏度，平均气压 {mean_of(rs, 'pressure')} 百帕，"
            f"平均湿度 {mean_of(rs, 'humidity')}%，平均风速 {mean_of(rs, 'wind_speed')} 米每秒，"
            f"降雨出现率 {pct(rs, 'rain')}%，大雾出现率 {pct(rs, 'fog')}%。",
            [city, station, "地面气象站", "温度", "气压", "湿度", "风速", "降雨", "大雾"], src)

    with open(CORPUS, "w", encoding="utf-8") as f:
        json.dump({"description": "基于真实观测统计生成的可溯源语料", "docs": docs}, f, ensure_ascii=False, indent=2)
    return docs, by_city, by_season, by_label


def build_eval(by_city, by_season, by_label, profile):
    qs = []
    def q(qid, question, points, refs):
        qs.append({"id": qid, "question": question, "answer_points": points, "reference_docs": refs})

    q("rq01", "真实观测数据覆盖哪些城市、多少个站点、共多少条记录？",
      [f"{profile['clean_rows']} 条", f"{profile['stations']} 个站点", "北京", "上海", "重庆"],
      ["real_overview"])
    q("rq02", "真实观测中平均温度、平均气压、平均湿度分别是多少？",
      [str(profile["numeric_summary"]["temperature"]["mean"]),
       str(profile["numeric_summary"]["pressure"]["mean"]),
       str(profile["numeric_summary"]["humidity"]["mean"])], ["real_overview"])
    for city in ["北京市", "上海市", "重庆市"]:
        rs = by_city[city]
        q(f"rq_city_{city}", f"真实观测中{city}的大雾出现率和降雨出现率分别是多少？",
          [f"大雾出现率 {pct(rs, 'fog')}%", f"降雨出现率 {pct(rs, 'rain')}%"],
          [f"real_city_{city}"])
        q(f"rq_city_ext_{city}", f"{city}观测到的极端最高温度和极端最低温度是多少？",
          [str(max(float(r["temperature"]) for r in rs)), str(min(float(r["temperature"]) for r in rs))],
          [f"real_city_{city}"])
    for season in ["春季", "夏季", "秋季", "冬季"]:
        rs = by_season[season]
        q(f"rq_season_{season}", f"真实观测中{season}的平均温度和降雨出现率是多少？",
          [f"平均温度 {mean_of(rs, 'temperature')} 摄氏度", f"降雨出现率 {pct(rs, 'rain')}%"],
          [f"real_season_{season}"])
    for flag, cname in [("rain", "降雨"), ("fog", "大雾"), ("haze", "霾")]:
        pos = [r for r in by_city["北京市"] + by_city["上海市"] + by_city["重庆市"] if flag in r["phenomena"].split(",")]
        q(f"rq_assoc_{flag}", f"{cname}日的平均湿度和平均能见度分别是多少？",
          [f"平均湿度 {mean_of(pos, 'humidity')}%", f"平均能见度 {mean_of(pos, 'visibility')} 米"],
          [f"real_assoc_{flag}"])

    with open(EVAL, "w", encoding="utf-8") as f:
        json.dump({"description": "基于真实观测统计生成的评测题（答案由数据计算得出）", "questions": qs},
                  f, ensure_ascii=False, indent=2)
    return qs


def main():
    rows, profile = clean()
    docs, by_city, by_season, by_label = build_corpus(rows, profile)
    qs = build_eval(by_city, by_season, by_label, profile)
    profile["real_corpus_docs"] = len(docs)
    profile["real_eval_questions"] = len(qs)
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROFILE, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    print(json.dumps({
        "clean_rows": profile["clean_rows"],
        "stations": profile["stations"],
        "docs": len(docs),
        "eval_questions": len(qs),
        "label_distribution": profile["label_distribution"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
