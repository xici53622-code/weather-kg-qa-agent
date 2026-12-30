"""全量实验评测与汇总：50 题知识问答 + 15 题真实数据问答 + RNN/GNN 真实数据指标。"""
import json

from evaluate import build_system, evaluate
from .config import ARTIFACTS_DIR, DATA_DIR, EVAL_PATH


def run_all(save=True):
    kg, emb, retriever, agent = build_system(train_models=False)
    base = evaluate(agent, save=save, question_path=EVAL_PATH,
                    report_name="evaluation_report.json")
    real = evaluate(agent, save=save,
                    question_path=DATA_DIR / "real_eval_questions.json",
                    report_name="real_qa_eval_report.json")

    def load(name):
        p = ARTIFACTS_DIR / name
        return json.load(open(p, encoding="utf-8")) if p.exists() else None

    profile = load("data_profile.json")
    rnn = load("real_rnn_report.json")
    gnn = load("real_gnn_report.json")
    summary = {
        "project": "气象知识图谱与智能问答系统（真实观测数据版）",
        "data_source": profile["source"] if profile else "",
        "data": {
            "raw_rows": profile["raw_rows"] if profile else None,
            "clean_rows": profile["clean_rows"] if profile else None,
            "stations": profile["stations"] if profile else None,
            "cities": profile["cities"] if profile else None,
            "date_range": [profile["date_min"], profile["date_max"]] if profile else None,
            "label_distribution": profile["label_distribution"] if profile else None,
        },
        "knowledge_base": kg.stats(),
        "embedding": {"vocab_size": len(emb.vocab), "dim": emb.vectors.shape[1]},
        "qa_knowledge_50": {k: v for k, v in base.items() if k != "details"},
        "qa_real_data_15": {k: v for k, v in real.items() if k != "details"},
        "rnn_real": {
            "task": rnn["task"], "split": rnn["split"],
            "train_samples": rnn["train_samples"], "test_samples": rnn["test_samples"],
            "baselines": rnn["baselines"],
            "test_accuracy": rnn["rnn"]["test_accuracy"],
            "test_macro_f1": rnn["rnn"]["test_macro_f1"],
            "gain_over_persistence": rnn["rnn"]["gain_over_persistence"],
        } if rnn else None,
        "gnn_real": {
            "node_count": gnn["node_count"], "node_types": gnn["node_types"],
            "train_edges": gnn["train_edges"], "test_edges": gnn["test_edges"],
            "auc": gnn["auc"], "hit_at_1": gnn["hit_at_1"], "mrr": gnn["mrr"],
            "top_element_associations": gnn["element_associations"][:6],
            "top_station_associations": gnn["top_station_associations"][:5],
        } if gnn else None,
        "llm_mode": "offline_evidence_extraction" if not agent.llm.available else "llm",
    }
    if save:
        with open(ARTIFACTS_DIR / "full_experiment_report.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False, indent=2))
