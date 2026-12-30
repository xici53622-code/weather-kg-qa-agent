"""50 题评测：检索命中率、回答要点覆盖率与严格准确率。"""
import json
import re

from src.agent import WeatherQAAgent
from src.config import ARTIFACTS_DIR, EVAL_PATH, TOP_K
from src.embeddings import VectorRetriever, WordEmbedder
from src.gnn_model import train_and_evaluate as gnn_eval
from src.kg import KnowledgeGraph
from src.rnn_model import train_and_evaluate as rnn_eval


def build_system(train_models=True):
    kg = KnowledgeGraph()
    emb = WordEmbedder().fit(
        kg.triples_as_text() + kg.entity_descriptions() + kg.doc_texts(), kg.vocab()
    )
    retriever = VectorRetriever(kg, emb)
    rnn, gnn = None, None
    if train_models:
        rnn, _ = rnn_eval(save=True)
        gnn, _ = gnn_eval(kg, embedder=emb, save=True)
    agent = WeatherQAAgent(kg, retriever, rnn=rnn, gcn=gnn)
    return kg, emb, retriever, agent


def _normalize(text):
    """去除 Markdown 强调符、千分位逗号与空白，避免生成式回答因排版差异被误判。"""
    return re.sub(r"\s+", "", text.replace("*", "").replace("#", "").replace("`", "").replace(",", ""))


def evaluate(agent, top_k=TOP_K, save=True, question_path=EVAL_PATH,
             report_name="evaluation_report.json", normalize=False):
    with open(question_path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    retrieval_hits = 0
    strict_correct = 0
    point_hits = point_total = 0
    details = []
    for q in questions:
        result = agent.ask(q["question"], remember=False)
        got_docs = {s["id"] for s in result["sources"]}
        ret_hit = bool(set(q["reference_docs"]) & got_docs)
        retrieval_hits += ret_hit

        text = _normalize(result["answer"]) if normalize else result["answer"]
        points = [_normalize(p) for p in q["answer_points"]] if normalize else q["answer_points"]
        hits = [p for p in points if p in text]
        point_hits += len(hits)
        point_total += len(points)
        strict = len(hits) == len(points)
        strict_correct += strict
        details.append({
            "id": q["id"], "question": q["question"],
            "retrieval_hit": ret_hit, "answer_points": q["answer_points"],
            "matched_points": hits, "strict_correct": strict,
            "top_docs": [s["id"] for s in result["sources"]],
        })

    n = len(questions)
    report = {
        "question_count": n,
        "top_k": top_k,
        "retrieval_hit_rate": round(retrieval_hits / n, 4),
        "answer_point_coverage": round(point_hits / point_total, 4),
        "strict_accuracy": round(strict_correct / n, 4),
        "mode": "offline_evidence_extraction" if not agent.llm.available else "llm",
        "scoring": "normalized" if normalize else "exact_substring",
        "note": "离线模式按证据句覆盖答案要点自动评分；配置 LLM_API_KEY 后可切换为模型生成回答；normalized 口径去除 Markdown/千分位/空白后再匹配",
        "details": details,
    }
    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(ARTIFACTS_DIR / report_name, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report


if __name__ == "__main__":
    kg, emb, retriever, agent = build_system(train_models=True)
    r = evaluate(agent)
    print(json.dumps({
        "kg_stats": kg.stats(),
        "rnn_and_gnn": "见 artifacts/*.npz 与主程序输出",
        "qa_eval": {k: v for k, v in r.items() if k != "details"},
    }, ensure_ascii=False, indent=2))
