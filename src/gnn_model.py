"""两层 GCN 气象要素关联挖掘与链接预测（NumPy 原生实现）。"""
import numpy as np

from .config import ARTIFACTS_DIR


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = ranks[labels == 1].sum()
    n1 = (labels == 1).sum()
    n0 = (labels == 0).sum()
    return float((pos - n1 * (n1 + 1) / 2) / (n1 * n0 + 1e-12))


class WeatherGCN:
    def __init__(self, adj, feat, hidden_dim=24, out_dim=24, seed=11):
        self.adj = adj
        self.feat = feat
        n = adj.shape[0]
        d = adj + np.eye(n)
        deg = d.sum(axis=1)
        inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
        self.a_norm = inv_sqrt @ d @ inv_sqrt
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / (feat.shape[1] + hidden_dim)), (feat.shape[1], hidden_dim))
        self.W2 = rng.normal(0, np.sqrt(2.0 / (hidden_dim + out_dim)), (hidden_dim, out_dim))
        self.H = self._forward()

    def _forward(self):
        h1 = np.maximum(0.0, self.a_norm @ self.feat @ self.W1)
        h2 = self.a_norm @ h1 @ self.W2
        norms = np.linalg.norm(h2, axis=1, keepdims=True)
        return h2 / np.maximum(norms, 1e-12)

    def fit(self, train_edges, epochs=600, lr=0.01, seed=3, forbidden=None):
        n = self.adj.shape[0]
        rng = np.random.default_rng(seed)
        forbidden = forbidden or set()
        neg = []
        while len(neg) < len(train_edges) * 2:
            u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
            if u != v and self.adj[u, v] == 0 and (u, v) not in forbidden and (v, u) not in forbidden:
                neg.append((u, v))
        edges = list(train_edges) + neg
        u = np.array([e[0] for e in edges])
        v = np.array([e[1] for e in edges])
        y = np.array([1] * len(train_edges) + [0] * len(neg), dtype=np.float64)

        params = [self.W1, self.W2]
        m = [np.zeros_like(p) for p in params]
        vv = [np.zeros_like(p) for p in params]
        h1 = np.maximum(0.0, self.a_norm @ self.feat @ self.W1)
        h2 = self.a_norm @ h1 @ self.W2
        for ep in range(1, epochs + 1):
            logits = (h2[u] * h2[v]).sum(axis=1)
            dlog = (_sigmoid(logits) - y) / len(edges)
            dH2 = np.zeros_like(h2)
            np.add.at(dH2, u, dlog[:, None] * h2[v])
            np.add.at(dH2, v, dlog[:, None] * h2[u])
            dW2 = h1.T @ (self.a_norm.T @ dH2)
            dH1 = self.a_norm @ dH2 @ self.W2.T
            dW1 = self.feat.T @ (self.a_norm.T @ (dH1 * (h1 > 0)))
            for i, (p, g) in enumerate(zip(params, [dW1, dW2])):
                g = g + 1e-3 * p
                m[i] = 0.9 * m[i] + 0.1 * g
                vv[i] = 0.999 * vv[i] + 0.001 * g * g
                p -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(vv[i] / (1 - 0.999 ** ep)) + 1e-8)
            h1 = np.maximum(0.0, self.a_norm @ self.feat @ self.W1)
            h2 = self.a_norm @ h1 @ self.W2
        self.H = h2 / np.maximum(np.linalg.norm(h2, axis=1, keepdims=True), 1e-12)
        return self

    def scores(self, pairs):
        u = np.array([p[0] for p in pairs])
        v = np.array([p[1] for p in pairs])
        return (self.H[u] * self.H[v]).sum(axis=1)


def train_and_evaluate(kg, epochs=600, save=True, embedder=None):
    names = list(kg.entities)
    idx = {name: i for i, name in enumerate(names)}
    n = len(names)
    test_set = {(t.head, t.tail) for t in kg.test_edges}
    train_edges, test_edges = [], []
    adj = np.zeros((n, n), dtype=np.float64)
    for t in kg.triples:
        u, v = idx[t.head], idx[t.tail]
        if (t.head, t.tail) in test_set:
            test_edges.append((u, v))
        else:
            train_edges.append((u, v))
            adj[u, v] = 1.0
            adj[v, u] = 1.0

    types = sorted({e["type"] for e in kg.entities.values()})
    type_idx = {tp: i for i, tp in enumerate(types)}
    rng = np.random.default_rng(17)
    sem_dim = embedder.vectors.shape[1] if embedder is not None else 10
    feat = np.zeros((n, len(types) + sem_dim))
    for name, e in kg.entities.items():
        i = idx[name]
        feat[i, type_idx[e["type"]]] = 1.0
        if embedder is not None:
            feat[i, len(types):] = embedder.sentence_vector(name, kg.vocab())
        else:
            feat[i, len(types):] = rng.normal(0, 0.2, sem_dim)

    model = WeatherGCN(adj, feat).fit(train_edges, epochs=epochs)

    neg_test = []
    while len(neg_test) < len(test_edges) * 3:
        u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
        if u != v and adj[u, v] == 0 and (u, v) not in test_edges:
            neg_test.append((u, v))
    pairs = test_edges + neg_test
    labels = np.array([1] * len(test_edges) + [0] * len(neg_test))
    auc = _auc(model.scores(pairs), labels)

    # Hit@10：对每条测试边，在全部候选尾节点中排名（排除已知训练边）
    hit = 0
    for u, v in test_edges:
        known = set(np.where(adj[u] > 0)[0]) | {u}
        cand = [c for c in range(n) if c not in known]
        cand_scores = model.scores([(u, c) for c in cand])
        rank = int((cand_scores > model.scores([(u, v)])[0]).sum()) + 1
        if rank <= 10:
            hit += 1
    metrics = {
        "node_count": n,
        "train_edges": len(train_edges),
        "test_edges": len(test_edges),
        "auc": round(auc, 4),
        "hit_at_10": round(hit / len(test_edges), 4) if test_edges else 0.0,
    }
    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(ARTIFACTS_DIR / "gcn_embeddings.npz", H=model.H, names=np.array(names))
    return model, metrics
