"""LLM 模式评测：一次推理同时输出「严格子串」与「归一化」两套评分口径。

运行前通过环境变量配置密钥（不要写入代码或提交到仓库）：
    WEATHER_LLM_API_KEY=sk-... python scripts/eval_llm.py
未配置时自动降级为离线证据抽取模式，脚本仍可运行。
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import _normalize, build_system
from src.config import ARTIFACTS_DIR, DATA_DIR, EVAL_PATH


def _fact_hit(point, answer):
    """同句事实核对：要点中的全部数字与关键词需出现在同一句中，容忍措辞与排版差异。"""
    p = _normalize(point)
    if p in _normalize(answer):
        return True
    nums = re.findall(r"-?\d+(?:\.\d+)?", p)
    words = [w for w in re.findall(r"[\u4e00-\u9fffA-Za-z]{2,}", p)]
    if not nums:
        return False
    for sent in re.split(r"[。；！？\n]", answer):
        s = _normalize(sent)
        if all(n in s for n in nums) and any(w in s for w in words):
            return True
    return False


def evaluate_one(agent, question_path, report_name):
    with open(question_path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    acc = {t: [0, 0, 0] for t in ("exact", "normalized", "fact_check")}  # [ret_hit, point_hits, strict]
    point_total = 0
    details = []
    for q in questions:
        r = agent.ask(q["question"], remember=False)
        got = {s["id"] for s in r["sources"]}
        ret_hit = bool(set(q["reference_docs"]) & got)
        res = {"id": q["id"], "question": q["question"], "retrieval_hit": ret_hit,
               "top_docs": [s["id"] for s in r["sources"]], "answer_points": q["answer_points"]}
        funcs = {
            "exact": lambda p: p in r["answer"],
            "normalized": lambda p: _normalize(p) in _normalize(r["answer"]),
            "fact_check": lambda p: _fact_hit(p, r["answer"]),
        }
        for tag, fn in funcs.items():
            hits = [p for p in q["answer_points"] if fn(p)]
            acc[tag][0] += ret_hit
            acc[tag][1] += len(hits)
            acc[tag][2] += int(len(hits) == len(q["answer_points"]))
            res[f"matched_{tag}"] = hits
            res[f"strict_{tag}"] = len(hits) == len(q["answer_points"])
        point_total += len(q["answer_points"])
        details.append(res)
    n = len(questions)
    report = {
        "question_count": n,
        "mode": "llm" if agent.llm.available else "offline_evidence_extraction",
        "model": agent.llm.model,
        "scoring": {
            "exact": "严格子串匹配",
            "normalized": "去除 Markdown/千分位/空白后匹配",
            "fact_check": "同句数值+关键词事实核对（容忍措辞与排版差异）",
        },
        "metrics": {
            tag: {
                "retrieval_hit_rate": round(v[0] / n, 4),
                "answer_point_coverage": round(v[1] / point_total, 4),
                "strict_accuracy": round(v[2] / n, 4),
            } for tag, v in acc.items()
        },
        "details": details,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / report_name, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main():
    kg, emb, retriever, agent = build_system(train_models=False)
    a = evaluate_one(agent, EVAL_PATH, "llm_eval_knowledge_50.json")
    b = evaluate_one(agent, DATA_DIR / "real_eval_questions.json", "llm_eval_real_15.json")
    print(json.dumps({
        "mode": a["mode"], "model": a["model"],
        "knowledge_50": a["metrics"], "real_data_15": b["metrics"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
