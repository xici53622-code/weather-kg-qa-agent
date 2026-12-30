"""气象知识图谱与智能问答系统 —— 统一 CLI 入口。"""
import argparse
import json

from evaluate import build_system, evaluate
from src.api import run_server


def main():
    parser = argparse.ArgumentParser(description="气象知识图谱与智能问答系统")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="构建知识底座并训练 RNN/GNN，输出全部指标")
    p_ask = sub.add_parser("ask", help="提问")
    p_ask.add_argument("question")
    p_serve = sub.add_parser("serve", help="启动 HTTP API")
    p_serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("eval", help="运行 50 题评测")
    sub.add_parser("mcp", help="以 MCP Server 模式运行（stdio）")
    args = parser.parse_args()

    if args.cmd == "mcp":
        from mcp_server import main as mcp_main
        mcp_main()
        return

    kg, emb, retriever, agent = build_system(train_models=args.cmd == "eval")
    if args.cmd == "build":
        from src.gnn_model import train_and_evaluate as gnn_eval
        from src.rnn_model import train_and_evaluate as rnn_eval
        _, rnn_metrics = rnn_eval(save=True)
        _, gnn_metrics = gnn_eval(kg, embedder=emb, save=True)
        print(json.dumps({
            "kg": kg.stats(),
            "embedding": {"vocab_size": len(emb.vocab), "dim": emb.vectors.shape[1]},
            "rnn": rnn_metrics,
            "gnn": gnn_metrics,
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        print(json.dumps(agent.ask(args.question), ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        run_server(agent, port=args.port)
    elif args.cmd == "eval":
        r = evaluate(agent)
        print(json.dumps({k: v for k, v in r.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
