import math
import re
from collections import Counter

import numpy as np

from .config import EMBEDDING_DIM, TOP_K


def tokenize(text, vocab):
    """领域词典最大正向匹配 + 汉字 2-gram 兜底，无需外部分词库。"""
    tokens = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not ("\u4e00" <= ch <= "\u9fff"):
            m = re.match(r"[A-Za-z0-9.+-]+", text[i:])
            if m:
                tok = m.group(0).lower()
                if tok not in ("the", "and", "of", "to", "a"):
                    tokens.append(tok)
                i += len(m.group(0))
            else:
                i += 1
            continue
        matched = None
        for w in vocab:
            if text.startswith(w, i):
                matched = w
                break
        if matched:
            tokens.append(matched)
            i += len(matched)
        else:
            j = i
            while j < n and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            seg = text[i:j]
            for k in range(len(seg) - 1):
                tokens.append(seg[k:k + 2])
            if len(seg) == 1:
                tokens.append(seg)
            i = j
    return tokens


class WordEmbedder:
    """基于共现矩阵 PPMI + Truncated SVD 的词嵌入（NumPy 原生实现）。"""

    def __init__(self, dim=EMBEDDING_DIM, window=3):
        self.dim = dim
        self.window = window
        self.vocab = []
        self.word2id = {}
        self.vectors = None
        self.idf = None

    def fit(self, sentences, domain_vocab):
        counter = Counter()
        tokenized = []
        for s in sentences:
            toks = tokenize(s, domain_vocab)
            tokenized.append(toks)
            counter.update(toks)

        # 仅保留至少出现 2 次的词，并强制纳入领域词典中已命中的词
        self.vocab = sorted(
            [w for w, c in counter.items() if c >= 2 or w in domain_vocab],
            key=lambda w: (-counter[w], w),
        )
        self.word2id = {w: i for i, w in enumerate(self.vocab)}
        n = len(self.vocab)
        cooc = np.zeros((n, n), dtype=np.float64)
        unigram = np.zeros(n, dtype=np.float64)

        for toks in tokenized:
            ids = [self.word2id[t] for t in toks if t in self.word2id]
            for pos, a in enumerate(ids):
                unigram[a] += 1
                for b in ids[pos + 1:pos + 1 + self.window]:
                    if a != b:
                        cooc[a, b] += 1
                        cooc[b, a] += 1

        total = unigram.sum() or 1.0
        p_a = unigram / total
        p_ab = cooc / (cooc.sum() or 1.0)
        denom = np.outer(p_a, p_a)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(np.divide(p_ab, denom))
        ppmi = np.maximum(pmi, 0.0)
        ppmi = np.nan_to_num(ppmi, nan=0.0, posinf=0.0, neginf=0.0)

        k = min(self.dim, n - 1)
        if k < 1:
            self.vectors = np.zeros((n, 1))
        else:
            u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
            self.vectors = u[:, :k] * np.sqrt(s[:k] + 1e-12)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = self.vectors / np.maximum(norms, 1e-12)

        df = np.zeros(n)
        for toks in tokenized:
            for t in set(toks):
                if t in self.word2id:
                    df[self.word2id[t]] += 1
        self.idf = np.log((len(tokenized) + 1) / (df + 1)) + 1.0
        return self

    def embed(self, tokens):
        weights = []
        vecs = []
        for t in tokens:
            if t in self.word2id:
                idx = self.word2id[t]
                weights.append(self.idf[idx])
                vecs.append(self.vectors[idx])
        if not vecs:
            return np.zeros(self.vectors.shape[1], dtype=np.float64)
        w = np.array(weights, dtype=np.float64)
        v = np.array(vecs, dtype=np.float64)
        out = (v * w[:, None]).sum(axis=0) / (w.sum() + 1e-12)
        norm = np.linalg.norm(out)
        return out / norm if norm > 1e-12 else out

    def sentence_vector(self, text, domain_vocab):
        return self.embed(tokenize(text, domain_vocab))


class VectorRetriever:
    def __init__(self, kg, embedder):
        self.kg = kg
        self.embedder = embedder
        self.domain_vocab = kg.vocab()
        self.doc_ids = list(kg.docs)
        texts = []
        for d in kg.docs.values():
            texts.append(f"{d['title']} {d['title']} {d['content']} {' '.join(d['entities'])}")
        self.matrix = np.array(
            [embedder.sentence_vector(t, self.domain_vocab) for t in texts],
            dtype=np.float64,
        )

    def search(self, query, top_k=TOP_K):
        qv = self.embedder.sentence_vector(query, self.domain_vocab)
        scores = self.matrix @ qv
        q_tokens = tokenize(query, self.domain_vocab)
        # 查询意图路由：问「真实观测/统计值」优先真实统计文档，问「形成机制」优先领域知识文档
        real_intent = any(k in query for k in
                          ("真实观测", "出现率", "平均温度", "平均气压", "平均湿度",
                           "极端", "多少条", "多少个站点", "覆盖率", "平均能见度", "2013", "2017"))
        # 全局统计意图：问「覆盖哪些城市 / 多少个站点 / 共多少条」时必须召回数据集总览文档，
        # 否则向量相似度易被站点级统计文档挤占，导致模型基于局部证据给出错误的全局结论
        global_intent = any(k in query for k in
                            ("覆盖哪些城市", "多少个站点", "共多少条", "总览", "数据集", "整体统计"))
        for i, doc_id in enumerate(self.doc_ids):
            hits = sum(1 for e in self.kg.docs[doc_id]["entities"] if e in q_tokens)
            scores[i] += 0.04 * hits
            is_real = doc_id.startswith("real_")
            if real_intent and is_real:
                scores[i] += 0.06
            elif not real_intent and not is_real:
                scores[i] += 0.05
            if global_intent and doc_id == "real_overview":
                scores[i] += 0.30
        order = np.argsort(-scores)[:top_k]
        return [
            {"score": round(float(scores[i]), 4), "doc": self.kg.docs[self.doc_ids[i]]}
            for i in order
        ]
