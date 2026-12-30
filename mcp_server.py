"""MCP 工具服务端（stdio JSON-RPC 2.0，标准库实现）。

暴露 7 个工具，覆盖知识问答、真实观测查询、统计、关联挖掘与 RNN 预测；
可用于 Claude Desktop / Cursor 等 MCP Host。
"""
import json
import sys

from src.agent import WeatherQAAgent
from src.embeddings import WordEmbedder, VectorRetriever
from src.kg import KnowledgeGraph
from src import real_data_tools as rdt

SERVER_INFO = {"name": "weather-kg-agent", "version": "2.0.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "weather_search",
        "description": "在气象知识库与真实观测统计语料中检索相关文档",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题或关键词"},
                "top_k": {"type": "integer", "description": "返回条数", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "weather_ask",
        "description": "基于气象知识图谱、真实观测统计与 RAG 回答气象问题",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "气象问题"}},
            "required": ["question"],
        },
    },
    {
        "name": "kg_stats",
        "description": "获取气象本体库的实体数、关系数与文档数",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "real_observations_query",
        "description": "按城市/站点/日期/天气标签查询 2013-2017 真实逐日气象观测记录",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市，如 北京市"},
                "station": {"type": "string", "description": "站点名称，如 北京"},
                "start_date": {"type": "string", "description": "起始日期 YYYY-MM-DD"},
                "end_date": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
                "weather_label": {"type": "string", "description": "rain/fog/clear/cloudy/haze"},
                "limit": {"type": "integer", "description": "最多返回条数", "default": 10},
            },
        },
    },
    {
        "name": "real_weather_stats",
        "description": "对真实观测按城市与时间段做要素均值、极值与天气现象发生率统计",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市，如 上海市"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
    },
    {
        "name": "real_association_query",
        "description": "查询基于真实观测挖掘的气象要素-天气现象效果量(Cohen's d)与站点关联提升(lift)",
        "inputSchema": {
            "type": "object",
            "properties": {"phenomenon": {"type": "string", "description": "如 大雾 / 降雨 / 霾"}},
        },
    },
    {
        "name": "real_rnn_predict",
        "description": "取某站点连续 7 天真实观测，用训练好的 RNN 预测次日天气现象类别",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station": {"type": "string", "description": "站点名称，如 北京"},
                "end_date": {"type": "string", "description": "历史窗口截止日期 YYYY-MM-DD"},
            },
            "required": ["station"],
        },
    },
]


def build_agent():
    kg = KnowledgeGraph()
    emb = WordEmbedder().fit(
        kg.triples_as_text() + kg.entity_descriptions() + kg.doc_texts(), kg.vocab()
    )
    return WeatherQAAgent(kg, VectorRetriever(kg, emb))


def handle(msg, agent):
    method = msg.get("method")
    rid = msg.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "weather_search":
            out = agent.tool_retrieve(args.get("query", ""), args.get("top_k", 3))
        elif name == "weather_ask":
            out = agent.ask(args.get("question", ""), remember=False)
        elif name == "kg_stats":
            out = agent.kg.stats()
        elif name == "real_observations_query":
            out = rdt.query_observations(**args)
        elif name == "real_weather_stats":
            out = rdt.weather_stats(**args)
        elif name == "real_association_query":
            out = rdt.association_query(**args)
        elif name == "real_rnn_predict":
            out = rdt.predict_from_history(**args)
        else:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown tool"}}
        return {
            "jsonrpc": "2.0", "id": rid,
            "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]},
        }
    if rid is None:
        return None
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}


def main():
    agent = build_agent()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            resp = handle(msg, agent)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": None,
                "error": {"code": -32603, "message": str(exc)},
            }, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
