"""MCP 真实数据调用演示：通过 stdio JSON-RPC 2.0 与 mcp_server.py 完整交互并保存会话记录。

用法：python demo_mcp.py
输出：artifacts/mcp_demo_transcript.json
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "mcp_demo_transcript.json"

REQUESTS = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
     "params": {"name": "kg_stats", "arguments": {}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
     "params": {"name": "real_weather_stats",
                "arguments": {"city": "上海市", "start_date": "2017-01-01", "end_date": "2017-12-31"}}},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
     "params": {"name": "real_association_query", "arguments": {"phenomenon": "大雾"}}},
    {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
     "params": {"name": "real_rnn_predict",
                "arguments": {"station": "北京", "end_date": "2017-12-24"}}},
    {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
     "params": {"name": "weather_ask",
                "arguments": {"question": "真实观测中上海市的大雾出现率和降雨出现率分别是多少？"}}},
]


def main():
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in REQUESTS) + "\n"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "mcp_server.py")],
        input=payload, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MCP Server 退出码 {proc.returncode}: {proc.stderr[:1000]}")
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    responses = [json.loads(l) for l in lines]
    transcript = {"protocol": "MCP stdio JSON-RPC 2.0", "server": "mcp_server.py",
                  "exchange": [{"request": req, "response": rep}
                               for req, rep in zip(REQUESTS, responses)]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    print(f"MCP 会话完成：{len(responses)} 条响应 -> {OUT}")
    for ex in transcript["exchange"]:
        req, rep = ex["request"], ex["response"]
        label = req.get("method") if req["method"] != "tools/call" else "tools/call:" + req["params"]["name"]
        content = rep.get("result", {}).get("content")
        text = content[0]["text"] if content else json.dumps(rep.get("result", rep.get("error")), ensure_ascii=False)
        print(f"  [{req['id']}] {label} -> {text[:220]}")


if __name__ == "__main__":
    main()
