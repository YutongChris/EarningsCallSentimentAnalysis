"""
mha_sentiment.py
================
Passage-level financial sentiment with a from-scratch Multi-Head Attention
classifier on top of frozen Qwen3-Embedding sentence vectors.

    article -> sentences -> Qwen3-Embedding (frozen) -> [N x E]
            -> MLP projection (Linear-GELU-Linear)
            -> self-attention block (from-scratch MHA, padding-masked)
            -> attention pooling with a learned query (gives per-sentence weights)
               + masked mean pooling (skip connection)
            -> logits (negative / positive)
    Defaults were chosen by an ablation (see the training notebook):
    the MLP projection lets attention pick out strongly positive AND strongly
    negative sentences; the mean-pooling skip keeps small-data training stable.

Fixes vs. the 2025 notebook (Final_PassageLevelSentimentAnalysis.ipynb):
  * every sentence of an article is used (the old `drop_duplicates("Article_ID")`
    kept only the first sentence, so attention ran over a single vector)
  * padding is masked inside attention and pooling
  * train / validation / test split; early stopping on validation loss;
    only *test* accuracy is reported; repeated over several random splits
  * baselines on the same inputs: BiLSTM, logistic regression on the mean
    embedding, FinBERT (zero-shot) -> fair comparison
  * weights are saved, and `MHACallScorer` plugs the model into ec_pipeline
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
class SentenceEmbedder:
    """Frozen sentence encoder (default Qwen3-Embedding-0.6B). Callable: list[str] -> (n, dim)."""

    PROMPT = "Instruct: Classify the sentiment of this financial text as positive or negative\nQuery: "

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: Optional[str] = None,
                 batch_size: int = 32, max_seq_length: int = 256, prompt: Optional[str] = PROMPT):
        from sentence_transformers import SentenceTransformer
        self.device = device or best_device()
        self.model = SentenceTransformer(model_name, device=self.device)
        if self.device == "cuda":
            self.model.half()
        self.model.max_seq_length = max_seq_length
        self.dim = self.model.get_sentence_embedding_dimension()
        self.batch_size, self.prompt, self.name = batch_size, prompt, model_name
        print(f"{model_name} on {self.device}, dim={self.dim}")

    def __call__(self, sentences: Sequence[str], show_progress: bool = False) -> np.ndarray:
        if len(sentences) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        e = self.model.encode(list(sentences), batch_size=self.batch_size, prompt=self.prompt,
                              normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=show_progress)
        return e.astype(np.float32)


def embed_passages(passages: list[list[str]], embedder, cache_path: Optional[str] = None) -> list[np.ndarray]:
    """Embed every sentence of every passage once; cached as .npz (embeddings + lengths)."""
    lens = np.array([len(p) for p in passages])
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        if np.array_equal(z["lens"], lens):
            return np.split(z["E"], np.cumsum(lens)[:-1])
        print("cache does not match the passages -> re-embedding")
    flat = [s for p in passages for s in p]
    E = embedder(flat, show_progress=True)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez_compressed(cache_path, E=E, lens=lens)
    return np.split(E, np.cumsum(lens)[:-1])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention, written out explicitly (no nn.MultiheadAttention)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.wq, self.wk = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.wv, self.wo = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, key_padding_mask=None):
        """q:(B,Lq,d) k,v:(B,Lk,d) mask:(B,Lk) True=padding -> out:(B,Lq,d), attn:(B,h,Lq,Lk)"""
        B, Lq, d = q.shape
        Lk = k.shape[1]
        Q = self.wq(q).view(B, Lq, self.h, self.dk).transpose(1, 2)
        K = self.wk(k).view(B, Lk, self.h, self.dk).transpose(1, 2)
        V = self.wv(v).view(B, Lk, self.h, self.dk).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = (self.drop(attn) @ V).transpose(1, 2).reshape(B, Lq, d)
        return self.wo(out), attn


class MHASentimentModel(nn.Module):
    def __init__(self, emb_dim: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 1,
                 dropout: float = 0.3, max_len: int = 512, use_pos: bool = False,
                 nonlinear_proj: bool = True, mean_skip: bool = True):
        super().__init__()
        self.config = dict(emb_dim=emb_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                           dropout=dropout, max_len=max_len, use_pos=use_pos,
                           nonlinear_proj=nonlinear_proj, mean_skip=mean_skip)
        layers = [nn.Dropout(dropout), nn.Linear(emb_dim, d_model)]
        if nonlinear_proj:          # lets attention scores depend on |signal|, not just its sign
            layers += [nn.GELU(), nn.Linear(d_model, d_model)]
        self.inp = nn.Sequential(*layers)
        self.mean_skip = mean_skip
        self.pos = nn.Embedding(max_len, d_model) if use_pos else None
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict({
                "attn": MultiHeadAttention(d_model, n_heads, dropout),
                "ln1": nn.LayerNorm(d_model),
                "ff": nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(2 * d_model, d_model)),
                "ln2": nn.LayerNorm(d_model),
            }))
        self.drop = nn.Dropout(dropout)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool = MultiHeadAttention(d_model, n_heads, dropout=0.0)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 2))

    def forward(self, x, mask, return_attn: bool = False):
        B, N, _ = x.shape
        h = self.inp(x)
        if self.pos is not None:
            pos = torch.arange(N, device=x.device).clamp(max=self.pos.num_embeddings - 1)
            h = h + self.pos(pos)[None]
        for blk in self.blocks:
            a, _ = blk["attn"](h, h, h, mask)
            h = blk["ln1"](h + self.drop(a))
            h = blk["ln2"](h + self.drop(blk["ff"](h)))
        z, w = self.pool(self.pool_q.expand(B, -1, -1), h, h, mask)      # w: (B,h,1,N)
        z = z.squeeze(1)
        if self.mean_skip:          # attention pooling + masked mean pooling (never worse than averaging)
            keep = (~mask).unsqueeze(-1).float()
            z = z + (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        logits = self.head(z)
        if return_attn:
            return logits, w.mean(1).squeeze(1)                          # (B,N) sentence weights
        return logits


class BiLSTMModel(nn.Module):
    """Baseline: BiLSTM over the same sentence-embedding sequence (masked mean + final states)."""

    def __init__(self, emb_dim: int, hidden: int = 64, dropout: float = 0.3, proj: int = 128):
        super().__init__()
        self.config = dict(emb_dim=emb_dim, hidden=hidden, dropout=dropout, proj=proj)
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim, proj), nn.GELU())
        self.lstm = nn.LSTM(proj, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, 2))

    def forward(self, x, mask):
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        lengths = (~mask).sum(1).cpu().long()
        h = self.inp(x)
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, (hn, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        m = (~mask).unsqueeze(-1).float()
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1)
        last = torch.cat([hn[-2], hn[-1]], dim=-1)
        return self.head(torch.cat([mean, last], dim=-1))


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------
def pad_batch(seqs: Sequence[np.ndarray], max_len: Optional[int] = None):
    seqs = [s[:max_len] if max_len else s for s in seqs]
    B, N, E = len(seqs), max(len(s) for s in seqs), seqs[0].shape[1]
    x = torch.zeros(B, N, E)
    mask = torch.ones(B, N, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.as_tensor(s, dtype=torch.float32)
        mask[i, :len(s)] = False
    return x, mask


@torch.no_grad()
def predict_proba(model, X: Sequence[np.ndarray], device=None, bs: int = 64, max_len: int = 64) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x, m = pad_batch(X[i:i + bs], max_len)
        out.append(torch.softmax(model(x.to(device), m.to(device)), -1)[:, 1].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_model(model, Xtr, ytr, Xva, yva, epochs: int = 300, lr: float = 1e-3, wd: float = 1e-2,
                bs: int = 32, patience: int = 30, max_len: int = 64, device=None, seed: int = 0,
                verbose: bool = False):
    """AdamW + class-weighted CE; keeps the weights with the best validation loss (early stopping)."""
    device = device or best_device()
    torch.manual_seed(seed)
    model = model.to(device)
    ytr, yva = np.asarray(ytr), np.asarray(yva)
    cw = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2).clip(min=1)), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    best, best_state, bad = math.inf, None, 0
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    yva_t = torch.as_tensor(yva, device=device)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr))
        tl, tc = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            x, m = pad_batch([Xtr[j] for j in idx], max_len)
            y = torch.as_tensor(ytr[idx], device=device)
            logits = model(x.to(device), m.to(device))
            loss = F.cross_entropy(logits, y, weight=cw)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(idx)
            tc += (logits.argmax(1) == y).sum().item()
        model.eval()
        with torch.no_grad():
            pv = torch.as_tensor(predict_proba(model, Xva, device, max_len=max_len), device=device)
            logp = torch.log(torch.stack([1 - pv, pv], 1).clamp(min=1e-7))
            vl = F.nll_loss(logp, yva_t, weight=cw).item()
            va = ((pv > 0.5).long() == yva_t).float().mean().item()
        for k, v in zip(hist, (ep, tl / len(Xtr), vl, tc / len(Xtr), va)):
            hist[k].append(v)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and ep % 10 == 0:
            print(f"ep {ep:3d} | loss {tl / len(Xtr):.4f}/{vl:.4f} | acc {tc / len(Xtr):.3f}/{va:.3f}")
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_loss"]) + 1)
    return model, hist


def classification_metrics(y, p, thr: float = 0.5) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p > thr).astype(int)
    return {"acc": accuracy_score(y, yhat), "bal_acc": balanced_accuracy_score(y, yhat),
            "f1": f1_score(y, yhat, zero_division=0),
            "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan}


def _logreg_mean(Xtr, ytr, Xva, yva, Xte):
    from sklearn.linear_model import LogisticRegression
    mean = lambda X: np.stack([x.mean(0) for x in X])
    A, B, Cte = mean(Xtr), mean(Xva), mean(Xte)
    best = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(A, ytr)
        acc = (clf.predict(B) == yva).mean()
        if best is None or acc > best[0]:
            best = (acc, C)
    clf = LogisticRegression(C=best[1], max_iter=5000, class_weight="balanced").fit(
        np.vstack([A, B]), np.r_[ytr, yva])
    return clf.predict_proba(Cte)[:, 1]


def run_experiment(X: list[np.ndarray], y: np.ndarray, seeds=(0, 1, 2, 3, 4),
                   finbert_scores: Optional[np.ndarray] = None, test_size: float = 0.2,
                   val_size: float = 0.2, max_len: int = 64, mha_kw: Optional[dict] = None,
                   lstm_kw: Optional[dict] = None, train_kw: Optional[dict] = None, device=None,
                   mha_variants: Optional[dict] = None):
    """
    Repeated stratified train/val/test splits (60/20/20 by default). For each split:
        logreg (mean embedding), BiLSTM, MHA  -> trained on train, early-stopped on val
        FinBERT zero-shot (optional)          -> threshold on tone tuned on train+val
    Returns (per-split results DataFrame, artifacts of the first seed).
    """
    from sklearn.model_selection import train_test_split
    mha_kw, lstm_kw, train_kw = mha_kw or {}, lstm_kw or {}, train_kw or {}
    y = np.asarray(y).astype(int)
    E = X[0].shape[1]
    rows, artifacts = [], {}
    idx_all = np.arange(len(y))
    for seed in seeds:
        i_tmp, i_te = train_test_split(idx_all, test_size=test_size, stratify=y, random_state=seed)
        i_tr, i_va = train_test_split(i_tmp, test_size=val_size / (1 - test_size), stratify=y[i_tmp],
                                      random_state=seed)
        g = lambda ii: [X[i] for i in ii]
        res = {}
        res["logreg (mean emb)"] = _logreg_mean(g(i_tr), y[i_tr], g(i_va), y[i_va], g(i_te))
        lstm, h_l = train_model(BiLSTMModel(E, **lstm_kw), g(i_tr), y[i_tr], g(i_va), y[i_va],
                                max_len=max_len, device=device, seed=seed, **train_kw)
        res["BiLSTM"] = predict_proba(lstm, g(i_te), max_len=max_len)
        mha, h_m = train_model(MHASentimentModel(E, **mha_kw), g(i_tr), y[i_tr], g(i_va), y[i_va],
                               max_len=max_len, device=device, seed=seed, **train_kw)
        res["MHA (ours)"] = predict_proba(mha, g(i_te), max_len=max_len)
        for vname, vkw in (mha_variants or {}).items():
            v, _ = train_model(MHASentimentModel(E, **{**mha_kw, **vkw}), g(i_tr), y[i_tr], g(i_va), y[i_va],
                               max_len=max_len, device=device, seed=seed, **train_kw)
            res[vname] = predict_proba(v, g(i_te), max_len=max_len)
        if finbert_scores is not None:
            s = np.asarray(finbert_scores)
            i_fit = np.r_[i_tr, i_va]
            cand = np.unique(np.quantile(s[i_fit], np.linspace(0.02, 0.98, 49)))
            thr = cand[np.argmax([((s[i_fit] > c) == y[i_fit]).mean() for c in cand])]
            res["FinBERT (zero-shot)"] = 1 / (1 + np.exp(-(s[i_te] - thr) * 20))   # monotone -> AUC uses raw order
        for name, p in res.items():
            m = classification_metrics(y[i_te], p)
            rows.append({"seed": seed, "model": name, "n_train": len(i_tr), "n_test": len(i_te), **m})
        if seed == seeds[0]:
            artifacts = {"mha": mha, "bilstm": lstm, "hist_mha": h_m, "hist_bilstm": h_l,
                         "i_tr": i_tr, "i_va": i_va, "i_te": i_te}
    return pd.DataFrame(rows), artifacts


def summarize_experiment(results: pd.DataFrame) -> pd.DataFrame:
    """Mean +- SD across splits, plus paired difference vs BiLSTM."""
    agg = results.groupby("model")[["acc", "bal_acc", "f1", "auc"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    piv = results.pivot(index="seed", columns="model", values="acc")
    if "BiLSTM" in piv:
        for mdl in piv.columns:
            d = piv[mdl] - piv["BiLSTM"]
            agg.loc[mdl, "acc_vs_BiLSTM"] = d.mean()
            agg.loc[mdl, "wins_vs_BiLSTM"] = f"{int((d > 0).sum())}/{len(d)}"
    return agg.sort_values("acc_mean", ascending=False)


@torch.no_grad()
def explain(model: MHASentimentModel, emb: np.ndarray, sentences: list[str], k: int = 3, max_len: int = 64):
    """Prediction + the k sentences with the highest attention-pooling weight."""
    device = next(model.parameters()).device
    model.eval()
    x, m = pad_batch([emb], max_len)
    logits, w = model(x.to(device), m.to(device), return_attn=True)
    p = torch.softmax(logits, -1)[0, 1].item()
    w = w[0].cpu().numpy()[:len(sentences[:max_len])]
    top = np.argsort(-w)[:k]
    return p, [(float(w[i]), sentences[i]) for i in top]


def save_checkpoint(model: nn.Module, path: str, meta: Optional[dict] = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config,
                "class": type(model).__name__, "meta": meta or {}}, path)


def load_checkpoint(path: str, device=None) -> nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cls = {"MHASentimentModel": MHASentimentModel, "BiLSTMModel": BiLSTMModel}[ck["class"]]
    model = cls(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.meta = ck.get("meta", {})
    return model.to(device or best_device()).eval()


# ---------------------------------------------------------------------------
# Plug into the earnings-call pipeline
# ---------------------------------------------------------------------------
class MHACallScorer:
    """
    ec_pipeline scorer: list[str] -> (n,3) [pos, neg, neu].
    Sentences of one speaker block are embedded, then scored in overlapping windows
    of `window` consecutive sentences (the model sees context, as in training);
    each sentence gets the mean P(positive) of the windows that contain it.
    """

    def __init__(self, checkpoint: str, embedder, window: int = 8, stride: int = 4, device=None):
        self.model = load_checkpoint(checkpoint, device)
        self.device = next(self.model.parameters()).device
        self.embedder, self.window, self.stride = embedder, window, stride

    def __call__(self, sentences: Sequence[str]) -> np.ndarray:
        n = len(sentences)
        if n == 0:
            return np.zeros((0, 3))
        E = self.embedder(list(sentences))
        starts = list(range(0, max(n - self.window, 0) + 1, self.stride))
        if starts[-1] + self.window < n:
            starts.append(n - self.window)
        wins = [E[s:s + self.window] for s in starts]
        pw = predict_proba(self.model, wins, self.device, max_len=self.window)
        acc, cnt = np.zeros(n), np.zeros(n)
        for s, p in zip(starts, pw):
            acc[s:s + self.window] += p
            cnt[s:s + self.window] += 1
        p = acc / np.maximum(cnt, 1)
        return np.column_stack([p, 1 - p, np.zeros(n)])
