"""气象 RAG 问答 Agent：检索 + 工具调用 + 上下文管理 + 可插拔 LLM。"""
import re

import numpy as np

from .config import MAX_CONTEXT_TURNS, TOP_K
from .embeddings import tokenize
from .llm import LLMClient


class ContextManager:
    def __init__(self, max_turns=MAX_CONTEXT_TURNS):
        self.max_turns = max_turns
        self.history = []

    def add(self, question, answer):
        self.history.append({"question": question, "answer": answer})
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]

    def as_messages(self):
        out = []
        for turn in self.history:
            out.append({"role": "user", "content": turn["question"]})
            out.append({"role": "assistant", "content": turn["answer"]})
        return out

    def clear(self):
        self.history = []


class WeatherQAAgent:
    SYSTEM_PROMPT = (
        "你是气象知识图谱问答助手。仅依据提供的知识库证据与工具结果回答问题，"
        "不臆造数据；回答需简洁、条理清晰，并在末尾列出引用来源编号。"
        "若证据不足，明确说明知识库中没有依据，并建议补充实时观测数据。"
    )

    def __init__(self, kg, retriever, rnn=None, gcn=None, llm=None, top_k=TOP_K):
        self.kg = kg
        self.retriever = retriever
        self.rnn = rnn
        self.gcn = gcn
        self.llm = llm or LLMClient()
        self.top_k = top_k
        self.context = ContextManager()
        self.vocab = kg.vocab()

    # ---------- 工具层 ----------
    def tool_retrieve(self, query, top_k=None):
        return self.retriever.search(query, top_k or self.top_k)

    def tool_query_kg(self, entity, relation=None):
        return [
            {"head": t.head, "relation": t.relation, "tail": t.tail}
            for t in self.kg.query(entity, relation)
        ]

    def tool_related_entities(self, entity, depth=1):
        return self.kg.neighbors(entity, depth)

    def tool_predict_trend(self, series):
        if self.rnn is None:
            return {"error": "趋势模型未加载"}
        from .rnn_model import LABELS
        arr = np.asarray(series, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            return {"error": "输入应为 N×4 数组：温度,气压,湿度,风速"}
        proba = self.rnn.predict_proba(arr[None, ...])[0]
        return {"label": LABELS[int(proba.argmax())], "confidence": round(float(proba.max()), 4)}

    def _plan_tools(self, question, series=None):
        q_tokens = tokenize(question, self.vocab)
        entities = [e for e in self.kg.entities if e in q_tokens]
        # 长实体优先，避免「降雨」掩盖「暴雨」
        entities = sorted(set(entities), key=lambda e: (-len(e), e))[:4]
        tools = ["retrieve_knowledge"]
        if entities:
            tools += ["query_kg", "related_entities"]
        if series is not None:
            tools.append("predict_trend")
        return tools, entities

    def build_prompt(self, question, evidence, kg_facts, tool_names):
        ev_text = "\n".join(
            f"[{i+1}] {r['doc']['title']}：{r['doc']['content']}"
            for i, r in enumerate(evidence)
        ) or "（无检索证据）"
        kg_text = "\n".join(
            f"- {t['head']} {t['relation']} {t['tail']}" for t in kg_facts
        ) or "（无直接图谱关系）"
        user = (
            f"已调用工具：{', '.join(tool_names)}\n"
            f"知识库证据：\n{ev_text}\n\n"
            f"图谱关系：\n{kg_text}\n\n"
            f"历史对话轮数：{len(self.context.history)}\n\n"
            f"问题：{question}"
        )
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            *self.context.as_messages(),
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _split_sentences(text):
        return [s.strip() for s in re.split(r"[。；！？]", text) if len(s.strip()) >= 6]

    def _offline_answer(self, question, evidence, kg_facts):
        q_tokens = set(tokenize(question, self.vocab))
        picked = []
        for rank, item in enumerate(evidence):
            doc = item["doc"]
            scored = []
            for sent in self._split_sentences(doc["content"]):
                s_tokens = set(tokenize(sent, self.vocab))
                overlap = len(q_tokens & s_tokens)
                entity_hit = len(q_tokens & set(doc["entities"]))
                scored.append((overlap + 0.3 * entity_hit, sent))
            scored.sort(key=lambda x: -x[0])
            for score, sent in scored[:2]:
                if score > 0 and sent not in picked:
                    picked.append(f"[{rank+1}] {sent}")
        if not picked and evidence:
            picked = [f"[1] {evidence[0]['doc']['content']}"]
        if not picked:
            return "知识库中暂未找到可靠依据，建议补充实时观测数据或扩展语料。"

        lines = ["依据知识库与气象图谱，回答如下：", *picked]
        if kg_facts:
            lines.append("相关图谱关系：" + "；".join(
                f"{t['head']}{t['relation']}{t['tail']}" for t in kg_facts[:4]
            ))
        return "\n".join(lines)

    def ask(self, question, series=None, remember=True):
        tool_names, entities = self._plan_tools(question, series)
        evidence = self.tool_retrieve(question)
        kg_facts = []
        related = []
        for e in entities:
            kg_facts.extend(self.tool_query_kg(e))
            related.extend(self.tool_related_entities(e, depth=1))
        trend = self.tool_predict_trend(series) if series is not None else None

        messages = self.build_prompt(question, evidence, kg_facts, tool_names)
        llm_text = None
        if self.llm.available:
            try:
                llm_text = self.llm.chat(messages)
            except Exception as exc:
                llm_text = None
                tool_names.append(f"llm_error:{type(exc).__name__}")
        answer = llm_text or self._offline_answer(question, evidence, kg_facts)
        mode = "llm" if llm_text else "offline_evidence_extraction"

        result = {
            "question": question,
            "answer": answer,
            "mode": mode,
            "tools_used": tool_names,
            "entities": entities,
            "related_entities": sorted(set(related))[:10],
            "sources": [
                {"id": r["doc"]["id"], "title": r["doc"]["title"], "score": r["score"]}
                for r in evidence
            ],
            "trend": trend,
        }
        if remember:
            self.context.add(question, answer)
        return result
