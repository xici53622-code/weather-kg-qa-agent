"""Elman RNN 气象要素时序建模（NumPy 原生实现）。

演示用序列为可复现的模拟站点观测，可通过 load_series_csv 替换为真实观测数据。
"""
import numpy as np

from .config import ARTIFACTS_DIR

LABELS = ["维持晴好", "转雨/降水增强", "降温大风"]


def _synthesize(n_samples=240, seq_len=12, seed=42):
    """生成 4 要素（温度、气压、湿度、风速）的 12 步序列与 3 类趋势标签。"""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n_samples):
        base = np.array([20.0, 1010.0, 60.0, 2.5])
        label = int(rng.integers(0, 3))
        trend = {
            0: np.array([0.08, 0.14, -0.45, -0.03]),
            1: np.array([-0.22, -0.65, 3.0, 0.22]),
            2: np.array([-0.85, 0.95, -1.2, 0.85]),
        }[label]
        seq = np.zeros((seq_len, 4))
        state = base + rng.normal(0, [0.2, 0.3, 0.8, 0.1])
        for t in range(seq_len):
            state = state + trend + rng.normal(0, [0.1, 0.15, 0.4, 0.08])
            seq[t] = state
        xs.append(seq)
        ys.append(label)
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.int64)


class WeatherRNN:
    def __init__(self, input_dim=4, hidden_dim=16, output_dim=3, seed=7):
        rng = np.random.default_rng(seed)
        self.Wxh = rng.normal(0, 0.3, (input_dim, hidden_dim))
        self.Whh = rng.normal(0, 0.3, (hidden_dim, hidden_dim))
        self.b = np.zeros(hidden_dim)
        self.Why = rng.normal(0, 0.3, (hidden_dim, output_dim))
        self.by = np.zeros(output_dim)
        self.hidden_dim = hidden_dim
        self.mean = None
        self.std = None

    @staticmethod
    def _softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        h = np.zeros((batch, self.hidden_dim))
        states = [h]
        for t in range(seq_len):
            h = np.tanh(x[:, t, :] @ self.Wxh + h @ self.Whh + self.b)
            states.append(h)
        pooled = np.mean(states[-4:], axis=0)
        logits = pooled @ self.Why + self.by
        return self._softmax(logits), states, logits

    def fit(self, x, y, epochs=400, lr=0.015, verbose=False):
        self.mean = x.reshape(-1, x.shape[-1]).mean(axis=0)
        self.std = x.reshape(-1, x.shape[-1]).std(axis=0) + 1e-8
        x = (x - self.mean) / self.std
        params = [self.Wxh, self.Whh, self.b, self.Why, self.by]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n = len(y)
        for ep in range(1, epochs + 1):
            probs, states, _ = self.forward(x)
            dlogits = (probs - np.eye(probs.shape[1])[y]) / n
            pooled = np.mean(states[-4:], axis=0)
            dWhy = pooled.T @ dlogits
            dby = dlogits.sum(axis=0)
            dh_pool = (dlogits @ self.Why.T) / 4.0
            dh = dh_pool.copy()
            seq_len = x.shape[1]
            dWxh = np.zeros_like(self.Wxh)
            dWhh = np.zeros_like(self.Whh)
            db = np.zeros_like(self.b)
            for t in range(seq_len - 1, -1, -1):
                dRaw = dh * (1.0 - states[t + 1] ** 2)
                dWxh += x[:, t, :].T @ dRaw
                dWhh += states[t].T @ dRaw
                db += dRaw.sum(axis=0)
                dh = dRaw @ self.Whh.T + (dh_pool if t >= seq_len - 3 else 0.0)
            grads = [dWxh, dWhh, db, dWhy, dby]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mh = m[i] / (1 - 0.9 ** ep)
                vh = v[i] / (1 - 0.999 ** ep)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
            if verbose and ep % 100 == 0:
                print(f"  epoch {ep}: acc={self.accuracy(x, y):.3f}")
        return self

    def fit_batches(self, x, y, epochs=60, batch_size=1024, lr=0.005, seed=7):
        """小批量 Adam 训练：适配数万条真实观测序列，标准化参数只计算一次。"""
        self.mean = x.reshape(-1, x.shape[-1]).mean(axis=0)
        self.std = x.reshape(-1, x.shape[-1]).std(axis=0) + 1e-8
        x = (x - self.mean) / self.std
        params = [self.Wxh, self.Whh, self.b, self.Why, self.by]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        rng = np.random.default_rng(seed)
        n_classes = self.Why.shape[1]
        seq_len = x.shape[1]
        step = 0
        for _ in range(epochs):
            perm = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = x[idx], y[idx]
                bsz = len(yb)
                probs, states, _ = self.forward(xb)
                dlogits = (probs - np.eye(n_classes)[yb]) / bsz
                pooled = np.mean(states[-4:], axis=0)
                dWhy = pooled.T @ dlogits
                dby = dlogits.sum(axis=0)
                dh_pool = (dlogits @ self.Why.T) / 4.0
                dh = dh_pool.copy()
                dWxh = np.zeros_like(self.Wxh)
                dWhh = np.zeros_like(self.Whh)
                db = np.zeros_like(self.b)
                for t in range(seq_len - 1, -1, -1):
                    dRaw = dh * (1.0 - states[t + 1] ** 2)
                    dWxh += xb[:, t, :].T @ dRaw
                    dWhh += states[t].T @ dRaw
                    db += dRaw.sum(axis=0)
                    dh = dRaw @ self.Whh.T + (dh_pool if t >= seq_len - 3 else 0.0)
                step += 1
                for i, (p, g) in enumerate(zip(params, [dWxh, dWhh, db, dWhy, dby])):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        return self

    def predict_proba(self, x):
        if self.mean is not None:
            x = (x - self.mean) / self.std
        probs, _, _ = self.forward(x)
        return probs

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def macro_f1(self, x, y, n_classes=None):
        pred = self.predict(x)
        f1s = []
        for c in range(n_classes or len(LABELS)):
            tp = ((pred == c) & (y == c)).sum()
            fp = ((pred == c) & (y != c)).sum()
            fn = ((pred != c) & (y == c)).sum()
            f1s.append(2 * tp / (2 * tp + fp + fn + 1e-12))
        return float(np.mean(f1s))


def train_and_evaluate(epochs=400, save=True):
    x, y = _synthesize()
    idx = np.random.default_rng(42).permutation(len(y))
    x, y = x[idx], y[idx]
    n_train = int(0.8 * len(y))
    x_tr, y_tr, x_te, y_te = x[:n_train], y[:n_train], x[n_train:], y[n_train:]

    model = WeatherRNN()
    model.fit(x_tr, y_tr, epochs=epochs)
    mean, std = model.mean, model.std
    metrics = {
        "train_samples": len(y_tr),
        "test_samples": len(y_te),
        "train_accuracy": round(model.accuracy(x_tr, y_tr), 4),
        "test_accuracy": round(model.accuracy(x_te, y_te), 4),
        "test_macro_f1": round(model.macro_f1(x_te, y_te), 4),
        "data_note": "模拟站点 12 步 × 4 要素序列，可替换为真实观测 CSV",
    }
    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            ARTIFACTS_DIR / "rnn_weights.npz",
            Wxh=model.Wxh, Whh=model.Whh, b=model.b, Why=model.Why, by=model.by,
            mean=mean, std=std,
        )
    return model, metrics


def load_series_csv(path):
    """读取真实观测 CSV：每行 4 列依次为 温度,气压,湿度,风速。"""
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    return (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-8)
