import numpy as np

from evaluate import build_system, evaluate
from src.agent import WeatherQAAgent
from src.api import _dispatch
from src.embeddings import VectorRetriever, WordEmbedder
from src.gnn_model import train_and_evaluate as gnn_eval
from src.kg import KnowledgeGraph
from src.rnn_model import LABELS, train_and_evaluate as rnn_eval


def test_kg_stats_and_query():
    kg = KnowledgeGraph()
    s = kg.stats()
    assert s["entity_count"] == 62
    assert s["relation_count"] == 116
    assert len(kg.query("台风")) > 0
    assert "热带洋面" in kg.neighbors("台风", depth=1)


def test_retrieval_hits_gold_doc():
    kg = KnowledgeGraph()
    emb = WordEmbedder(dim=16).fit(
        kg.triples_as_text() + kg.entity_descriptions() + kg.doc_texts(), kg.vocab()
    )
    ret = VectorRetriever(kg, emb)
    hits = ret.search("清晨大雾是怎么形成的？", top_k=2)
    assert any(r["doc"]["id"] in ("D07", "D29") for r in hits)


def test_rnn_and_gnn_metrics():
    _, rnn_m = rnn_eval(epochs=250, save=False)
    assert rnn_m["test_accuracy"] >= 0.9
    kg = KnowledgeGraph()
    emb = WordEmbedder(dim=16).fit(kg.doc_texts(), kg.vocab())
    _, gnn_m = gnn_eval(kg, epochs=200, save=False, embedder=emb)
    assert 0 <= gnn_m["auc"] <= 1
    assert 0 <= gnn_m["hit_at_10"] <= 1


def test_agent_ask_and_api_dispatch():
    kg, emb, retriever, agent = build_system(train_models=False)
    res = agent.ask("台风是怎么形成的？")
    assert res["answer"] and res["sources"]
    assert "retrieve_knowledge" in res["tools_used"]
    assert _dispatch(agent, "GET", "/health", {}, None)["status"] == "ok"
    assert _dispatch(agent, "POST", "/ask", {}, {"question": "冷锋过境会带来什么？"})["answer"]
    assert "error" in _dispatch(agent, "POST", "/ask", {}, {})


def test_question_count_and_report():
    kg, emb, retriever, agent = build_system(train_models=False)
    r = evaluate(agent, save=False)
    assert r["question_count"] == 50
    assert r["retrieval_hit_rate"] >= 0.8
    assert r["strict_accuracy"] >= 0.7


def test_real_data_tools_and_mcp():
    from mcp_server import handle
    from src import real_data_tools as rdt

    rows = rdt.get_rows()
    assert len(rows) > 100000
    assert len({r["station"] for r in rows}) == 58
    s = rdt.weather_stats(city="上海市")
    assert s["matched_count"] > 10000 and s["mean_temperature_c"] is not None
    assert rdt.query_observations(station="北京", limit=3)["matched_count"] > 1000
    pred = rdt.predict_from_history("北京", "2017-12-24")
    assert pred["predicted_next_day_label"] in ("rain", "fog", "clear", "cloudy", "haze")
    assert 0 <= pred["confidence"] <= 1

    from mcp_server import build_agent
    agent = build_agent()
    resp = handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                   "params": {"name": "real_weather_stats", "arguments": {"city": "北京市"}}}, agent)
    assert resp["result"]["content"][0]["text"]
