"""HTTP API：FastAPI 可用时自动使用，否则降级到标准库 HTTP 服务（接口一致）。"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False


if _HAS_FASTAPI:
    class AskRequest(BaseModel):
        question: str
        series: list | None = None


def create_fastapi_app(agent):
    app = FastAPI(title="气象知识图谱与智能问答系统", version="1.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": agent.llm.available and "llm" or "offline"}

    @app.get("/kg/stats")
    def kg_stats():
        return agent.kg.stats()

    @app.get("/search")
    def search(q: str, top_k: int = 3):
        return {"results": agent.tool_retrieve(q, top_k)}

    @app.post("/ask")
    def ask(req: AskRequest):
        return agent.ask(req.question, series=req.series, remember=False)

    return app


def _dispatch(agent, method, path, query, body):
    if method == "GET" and path == "/health":
        return {"status": "ok", "mode": "llm" if agent.llm.available else "offline"}
    if method == "GET" and path == "/kg/stats":
        return agent.kg.stats()
    if method == "GET" and path == "/search":
        q = query.get("q", [""])[0]
        top_k = int(query.get("top_k", ["3"])[0])
        return {"results": agent.tool_retrieve(q, top_k)}
    if method == "POST" and path == "/ask":
        question = (body or {}).get("question", "")
        series = (body or {}).get("series")
        if not question:
            return {"error": "question 不能为空"}
        return agent.ask(question, series=series, remember=False)
    return {"error": "not found", "path": path}


def create_std_handler(agent):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, data, code=200):
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            u = urlparse(self.path)
            self._reply(_dispatch(agent, "GET", u.path, parse_qs(u.query), None))

        def do_POST(self):
            u = urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            self._reply(_dispatch(agent, "POST", u.path, parse_qs(u.query), body))

        def log_message(self, fmt, *args):
            pass

    return Handler


def run_server(agent, host="127.0.0.1", port=8000):
    if _HAS_FASTAPI:
        import uvicorn
        uvicorn.run(create_fastapi_app(agent), host=host, port=port)
    else:
        server = ThreadingHTTPServer((host, port), create_std_handler(agent))
        print(f"HTTP API running at http://{host}:{port} (stdlib mode)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
