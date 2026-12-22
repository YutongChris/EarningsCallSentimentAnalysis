"""
return_model.py
===============
Return-supervised attention model for earnings calls.

Instead of learning "positive vs negative" from labelled news, this model learns
directly which sentences of a call matter for the stock's 5-day abnormal return:

    call -> sentences (with speaker role: analyst / CEO / CFO / mgmt answer / prepared)
         -> frozen Qwen3-Embedding (same encoder as the sentiment model)
         -> MLP projection + role embedding
         -> self-attention (from-scratch MHA) -> attention pooling (+ mean skip)
         -> concat pre-call controls -> logit P(5-day abnormal return > 0)

Optionally initialised from the trained sentiment MHA (transfer learning).

Everything is evaluated with an expanding-window walk-forward on the SAME
out-of-sample calls as the linear baselines:
    controls | + FinBERT tone | + sentiment-MHA tone | mean-embedding PCA + logistic
    | return-attention (scratch) | return-attention (init from sentiment MHA)
plus a label-shuffle placebo, cluster-bootstrap CIs, McNemar, and attention-by-speaker.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import ec_pipeline as ep
from mha_sentiment import MultiHeadAttention, best_device

ROLES = ["pad", "analyst_question", "mgmt_answer", "ceo_prepared", "cfo_prepared", "prepared_other", "qa_other"]
ROLE_ID = {r: i for i, r in enumerate(ROLES)}


def role_of(tags) -> int:
    """Section first, then person: Q&A answers by any executive (incl. the CEO) -> mgmt_answer."""
    if "analyst" in tags:
        return ROLE_ID["analyst_question"]
    if "mgmt_qa" in tags:
        return ROLE_ID["mgmt_answer"]
    if "prep" in tags:
        if "ceo" in tags:
            return ROLE_ID["ceo_prepared"]
        if "cfo" in tags:
            return ROLE_ID["cfo_prepared"]
        return ROLE_ID["prepared_other"]
    return ROLE_ID["qa_other"]


# ---------------------------------------------------------------------------
# 1. Call embeddings (cached per call, resumable)
# ---------------------------------------------------------------------------
def embed_calls(calls: pd.DataFrame, cfg: ep.Config, embedder, cache_dir: str,
                max_sentences: int = 256, call_ids: Optional[set] = None) -> None:
    """
    For every call: sentences (in order, speaker-tagged, subsampled to max_sentences),
    their embeddings (float16) and role ids -> cache_dir/<call_id>.npz
    """
    from tqdm.auto import tqdm
    os.makedirs(cache_dir, exist_ok=True)
    c = cfg.__class__(**{**ep.asdict(cfg), "max_sentences_per_call": max_sentences})
    rng = np.random.default_rng(cfg.seed)
    todo = calls if call_ids is None else calls[calls.call_id.isin(call_ids)]
    todo = todo[[not os.path.exists(os.path.join(cache_dir, f"{cid}.npz")) for cid in todo.call_id]]
    for _, r in tqdm(todo.iterrows(), total=len(todo), desc="embedding calls"):
        sents, tags = ep.call_sentences(r["text"], r["turns"], c, rng)
        if not sents:
            continue
        E = embedder(sents).astype(np.float16)
        roles = np.array([role_of(t) for t in tags], dtype=np.int8)
        np.savez_compressed(os.path.join(cache_dir, f"{r['call_id']}.npz"),
                            E=E, roles=roles, sents=np.array(sents, dtype=str))


def load_call_embeddings(call_ids: Sequence[str], cache_dir: str):
    """Returns lists (E, roles, sents) aligned with call_ids; missing calls -> None."""
    Es, Rs, Ss = [], [], []
    for cid in call_ids:
        p = os.path.join(cache_dir, f"{cid}.npz")
        if os.path.exists(p):
            z = np.load(p)
            Es.append(z["E"]); Rs.append(z["roles"]); Ss.append(z["sents"])
        else:
            Es.append(None); Rs.append(None); Ss.append(None)
    return Es, Rs, Ss


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------
class ReturnAttentionModel(nn.Module):
    """Same encoder layout as MHASentimentModel (so it can be initialised from it)."""

    def __init__(self, emb_dim: int, n_ctrl: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 1, dropout: float = 0.3, use_roles: bool = True, ctrl_dim: int = 16):
        super().__init__()
        self.config = dict(emb_dim=emb_dim, n_ctrl=n_ctrl, d_model=d_model, n_heads=n_heads,
                           n_layers=n_layers, dropout=dropout, use_roles=use_roles, ctrl_dim=ctrl_dim)
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim, d_model), nn.GELU(),
                                 nn.Linear(d_model, d_model))
        self.role = nn.Embedding(len(ROLES), d_model, padding_idx=0) if use_roles else None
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
        self.ln_z = nn.LayerNorm(d_model)
        self.ctrl = nn.Sequential(nn.Linear(n_ctrl, ctrl_dim), nn.GELU()) if n_ctrl else None
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model + (ctrl_dim if n_ctrl else 0), 1))

    def forward(self, x, mask, roles=None, ctrl=None, return_attn=False):
        B = x.shape[0]
        h = self.inp(x)
        if self.role is not None and roles is not None:
            h = h + self.role(roles)
        for blk in self.blocks:
            a, _ = blk["attn"](h, h, h, mask)
            h = blk["ln1"](h + self.drop(a))
            h = blk["ln2"](h + self.drop(blk["ff"](h)))
        z, w = self.pool(self.pool_q.expand(B, -1, -1), h, h, mask)
        keep = (~mask).unsqueeze(-1).float()
        z = self.ln_z(z.squeeze(1) + (h * keep).sum(1) / keep.sum(1).clamp(min=1))
        if self.ctrl is not None and ctrl is not None:
            z = torch.cat([z, self.ctrl(ctrl)], dim=-1)
        logit = self.out(z).squeeze(-1)
        return (logit, w.mean(1).squeeze(1)) if return_attn else logit

    def init_from_sentiment(self, checkpoint: str) -> int:
        """Copy encoder weights (projection, attention blocks, pooling) from a sentiment MHA."""
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        src = ck["state_dict"]
        own = self.state_dict()
        n = 0
        for k, v in src.items():
            if (k.startswith(("inp.", "blocks.", "pool.", "pool_q"))) and k in own and own[k].shape == v.shape:
                own[k] = v.clone()
                n += 1
        self.load_state_dict(own)
        return n


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class PaddedCalls:
    """
    All calls pre-padded into one float16 tensor that lives on the training device
    (e.g. ~2.8 GB for 5,000 calls x 256 sentences x 1024 dims on a 16 GB T4).
    Batches are then pure GPU indexing -> tens of times faster than building them on the CPU.
    """

    def __init__(self, Es, Rs, max_len: int, device):
        self.device = torch.device(device)
        N, D = len(Es), Es[0].shape[1]
        L = min(max_len, max(len(e) for e in Es))
        self.max_len = L
        try:
            X = torch.zeros(N, L, D, dtype=torch.float16, device=self.device)
        except RuntimeError:                              # not enough device memory -> keep on CPU
            self.device = torch.device("cpu")
            X = torch.zeros(N, L, D, dtype=torch.float16)
        R = torch.zeros(N, L, dtype=torch.long)
        lens = torch.zeros(N, dtype=torch.long)
        for i, (e, r) in enumerate(zip(Es, Rs)):
            n = min(len(e), L)
            X[i, :n] = torch.from_numpy(np.asarray(e[:n], dtype=np.float16)).to(X.device)
            R[i, :n] = torch.from_numpy(np.asarray(r[:n], dtype=np.int64))
            lens[i] = n
        self.X, self.R, self.lens = X, R.to(X.device), lens.to(X.device)
        self.pos = torch.arange(L, device=X.device)

    def __len__(self):
        return self.X.shape[0]

    def batch(self, idx, train: bool = False, sent_dropout: float = 0.0, gen=None):
        ii = torch.as_tensor(np.asarray(idx), device=self.X.device)
        x, r, n = self.X[ii].float(), self.R[ii], self.lens[ii]
        mask = self.pos[None, :] >= n[:, None]                        # True = padding
        if train and sent_dropout > 0:
            drop = (torch.rand(mask.shape, device=self.X.device, generator=gen) < sent_dropout) & (n[:, None] > 4)
            drop[:, 0] = False                                         # never drop every sentence
            mask = mask | drop
        return x, mask, r


def _batch(Es, Rs, C, idx, max_len, train, rng, sent_dropout):
    seqs, rls = [], []
    for i in idx:
        E, R = Es[i], Rs[i]
        n = len(E)
        if train and sent_dropout > 0 and n > 4:
            keep = np.sort(np.where(rng.random(n) > sent_dropout)[0])
            if len(keep) >= 2:
                E, R = E[keep], R[keep]
        if len(E) > max_len:
            sel = np.sort(rng.choice(len(E), max_len, replace=False)) if train else np.arange(max_len)
            E, R = E[sel], R[sel]
        seqs.append(E); rls.append(R)
    B, N, D = len(seqs), max(len(s) for s in seqs), seqs[0].shape[1]
    x = torch.zeros(B, N, D)
    roles = torch.zeros(B, N, dtype=torch.long)
    mask = torch.ones(B, N, dtype=torch.bool)
    for j, (s, r) in enumerate(zip(seqs, rls)):
        x[j, :len(s)] = torch.from_numpy(s.astype(np.float32))
        roles[j, :len(s)] = torch.from_numpy(r.astype(np.int64))
        mask[j, :len(s)] = False
    c = torch.from_numpy(C[idx].astype(np.float32)) if C is not None else None
    return x, mask, roles, c


def _to_f32(a, device):
    """numpy -> float32 tensor on device (Apple MPS has no float64)."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)


def _get_batch(Es, Rs, C, idx, max_len, train, rng, sent_dropout, device, gen=None, Ct=None):
    """Fast path for PaddedCalls (GPU indexing), slow path for lists of arrays."""
    if isinstance(Es, PaddedCalls):
        x, m, r = Es.batch(idx, train, sent_dropout, gen)
        c = Ct[torch.as_tensor(np.asarray(idx), device=Ct.device)] if Ct is not None else None
        return x.to(device), m.to(device), r.to(device), (c.to(device) if c is not None else None)
    x, m, r, c = _batch(Es, Rs, C, idx, max_len, train, rng, sent_dropout)
    return x.to(device), m.to(device), r.to(device), (c.to(device) if c is not None else None)


@torch.no_grad()
def predict_logits(model, Es, Rs, C, idx, device, max_len=256, bs=64):
    model.eval()
    Ct = _to_f32(C, Es.X.device) if (isinstance(Es, PaddedCalls) and C is not None) else None
    out = []
    for i in range(0, len(idx), bs):
        x, m, r, c = _get_batch(Es, Rs, C, idx[i:i + bs], max_len, False, None, 0, device, None, Ct)
        out.append(model(x, m, r, c).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_return_model(make_model, Es, Rs, C, y, i_fit, i_val, device, seed=0, epochs=150,
                       lr=3e-4, wd=5e-2, bs=16, patience=20, max_len=256, sent_dropout=0.15):
    """Es/Rs: lists of per-call arrays, or a PaddedCalls object (then Rs is ignored)."""
    seed = int(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    yt = torch.from_numpy(y.astype(np.float32))
    pos = y[i_fit].mean()
    pos_w = torch.tensor(float((1 - pos) / max(pos, 1e-3)), dtype=torch.float32, device=device)
    fast = isinstance(Es, PaddedCalls)
    Ct = _to_f32(C, Es.X.device) if (fast and C is not None) else None
    gen = None
    if fast:
        try:
            gen = torch.Generator(device=Es.X.device); gen.manual_seed(seed)
        except Exception:                                # some backends have no device generator
            gen = None
    yt_dev = yt.to(device)
    best, state, bad = math.inf, None, 0
    for ep_ in range(epochs):
        model.train()
        perm = rng.permutation(i_fit)
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            x, m, r, c = _get_batch(Es, Rs, C, idx, max_len, True, rng, sent_dropout, device, gen, Ct)
            logit = model(x, m, r, c)
            loss = F.binary_cross_entropy_with_logits(logit, yt_dev[torch.as_tensor(idx, device=device)], pos_weight=pos_w)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        lv = predict_logits(model, Es, Rs, C, i_val, device, max_len)
        vl = F.binary_cross_entropy_with_logits(torch.from_numpy(lv), yt[i_val]).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


# ---------------------------------------------------------------------------
# 4. Walk-forward (neural and linear) on identical rows
# ---------------------------------------------------------------------------
def _ctrl_matrix(df, controls, fit_idx):
    X = df[controls].values.astype(float)
    mu, sd = np.nanmean(X[fit_idx], 0), np.nanstd(X[fit_idx], 0) + 1e-9
    return np.nan_to_num((X - mu) / sd)


def walk_forward_nn(df: pd.DataFrame, Es, Rs, controls: list[str], first_test_year: int,
                    make_model, device=None, n_seeds: int = 3, train_kw: Optional[dict] = None,
                    labels: Optional[np.ndarray] = None, verbose: bool = True,
                    cache_path: Optional[str] = None) -> pd.DataFrame:
    """
    For each test year Y: fit on years < Y-1, early-stop on year Y-1, predict Y;
    average logits over n_seeds. `labels` overrides the training labels (placebo).
    `cache_path`: predictions are saved after every test year, and finished years are
    skipped on the next run (survives a Colab disconnect).
    Es may be a PaddedCalls object (fast GPU path); then Rs is ignored.
    """
    device = device or best_device()
    train_kw = train_kw or {}
    y_true = (df["car_5d"].values > 0).astype(int)
    y_train = y_true if labels is None else labels
    yr = df["year"].values
    rows, done = [], set()
    if cache_path and os.path.exists(cache_path):
        prev = pd.read_parquet(cache_path)
        if len(prev) and set(prev["call_id"]) <= set(df["call_id"]):
            pos = {c: i for i, c in enumerate(df["call_id"])}
            prev["row"] = prev["call_id"].map(pos)
            rows.append(prev[["row", "score"]])
            done = set(prev["year"].unique())
            if verbose:
                print(f"  loaded cached years: {sorted(int(v) for v in done)}")
    for Y in sorted(y for y in np.unique(yr) if y >= first_test_year):
        if Y in done:
            continue
        i_fit, i_val, i_te = np.where(yr < Y - 1)[0], np.where(yr == Y - 1)[0], np.where(yr == Y)[0]
        if len(i_fit) < 100 or len(i_val) < 10 or len(i_te) == 0:
            continue
        C = _ctrl_matrix(df, controls, i_fit) if controls else None
        logits = np.zeros(len(i_te))
        for s in range(n_seeds):
            m = train_return_model(make_model, Es, Rs, C, y_train, i_fit, i_val, device,
                                   seed=1000 * Y + s, **train_kw)
            logits += predict_logits(m, Es, Rs, C, i_te, device, train_kw.get("max_len", 256)) / n_seeds
        rows.append(pd.DataFrame({"row": i_te, "score": logits}))
        if cache_path:
            allp = pd.concat(rows, ignore_index=True)
            pd.DataFrame({"call_id": df["call_id"].values[allp["row"].values], "year": yr[allp["row"].values],
                          "score": allp["score"].values}).to_parquet(cache_path, index=False)
        if verbose:
            acc = ((logits > 0) == y_true[i_te]).mean()
            print(f"  test {Y}: n={len(i_te):3d}  acc={acc:.3f}", flush=True)
    return pd.concat(rows, ignore_index=True)


def walk_forward_linear(df: pd.DataFrame, feats: list[str], first_test_year: int,
                        pca_emb: Optional[np.ndarray] = None, n_pca: int = 16, C: float = 0.1) -> pd.DataFrame:
    """Same splits as the NN (train on years < Y). Optional mean-embedding PCA features."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = (df["car_5d"].values > 0).astype(int)
    yr = df["year"].values
    rows = []
    for Y in sorted(v for v in np.unique(yr) if v >= first_test_year):
        tr, te = np.where(yr < Y)[0], np.where(yr == Y)[0]
        if len(tr) < 100 or len(te) == 0:
            continue
        parts_tr = [df[feats].values[tr]] if feats else []
        parts_te = [df[feats].values[te]] if feats else []
        if pca_emb is not None:
            p = PCA(n_components=n_pca, random_state=0).fit(pca_emb[tr])
            parts_tr.append(p.transform(pca_emb[tr])); parts_te.append(p.transform(pca_emb[te]))
        if not parts_tr:
            score = np.full(len(te), np.log(y[tr].mean() / (1 - y[tr].mean())))
        else:
            Xtr, Xte = np.hstack(parts_tr), np.hstack(parts_te)
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=C, max_iter=2000).fit(np.nan_to_num(sc.transform(Xtr)), y[tr])
            score = clf.decision_function(np.nan_to_num(sc.transform(Xte)))
        rows.append(pd.DataFrame({"row": te, "score": score}))
    return pd.concat(rows, ignore_index=True)


def oos_metrics(df: pd.DataFrame, preds: dict[str, pd.DataFrame], reference: str,
                n_boot: int = 2000, seed: int = 0, subset: Optional[np.ndarray] = None) -> pd.DataFrame:
    """
    Accuracy / AUC / IC for every model on the common OOS rows + tests vs `reference`.
    `subset`: boolean mask over df rows (e.g. only firms never used before).
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from statsmodels.stats.contingency_tables import mcnemar
    common = set.intersection(*[set(p["row"]) for p in preds.values()])
    if subset is not None:
        common &= set(np.where(np.asarray(subset))[0])
    rows = np.array(sorted(common))
    car = df["car_5d"].values[rows]
    up = car > 0
    yq = df["yq"].values[rows]
    S = {k: p.set_index("row").loc[rows, "score"].values for k, p in preds.items()}
    out = []
    for k, s in S.items():
        out.append({"model": k, "n_oos": len(rows), "acc": ((s > 0) == up).mean(),
                    "auc": roc_auc_score(up, s) if np.std(s) > 0 else 0.5,
                    "ic": spearmanr(s, car).correlation if np.std(s) > 0 else 0.0})
    res = pd.DataFrame(out).set_index("model")
    # tests vs reference
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(rows))).groupby(yq).apply(lambda s: s.values).tolist()
    ref = S[reference]
    for k, s in S.items():
        if k == reference:
            continue
        c0, c1 = (ref > 0) == up, (s > 0) == up
        tbl = [[int((c0 & c1).sum()), int((c0 & ~c1).sum())], [int((~c0 & c1).sum()), int((~c0 & ~c1).sum())]]
        res.loc[k, "mcnemar_p_vs_ref"] = mcnemar(tbl, exact=True).pvalue
        d_acc, d_ic = [], []
        for _ in range(n_boot):
            ii = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            d_acc.append(c1[ii].mean() - c0[ii].mean())
            d_ic.append(spearmanr(s[ii], car[ii]).correlation - spearmanr(ref[ii], car[ii]).correlation)
        res.loc[k, "acc_diff_vs_ref"] = c1.mean() - c0.mean()
        res.loc[k, "acc_diff_ci95"] = f"[{np.percentile(d_acc, 2.5):+.3f}, {np.percentile(d_acc, 97.5):+.3f}]"
        res.loc[k, "ic_diff_ci95"] = f"[{np.nanpercentile(d_ic, 2.5):+.3f}, {np.nanpercentile(d_ic, 97.5):+.3f}]"
    return res.sort_values("acc", ascending=False)


def placebo_labels(df: pd.DataFrame, seed: int) -> np.ndarray:
    """Shuffle the up/down labels within each year (keeps base rates and time structure)."""
    rng = np.random.default_rng(seed)
    y = (df["car_5d"].values > 0).astype(int).copy()
    for Y in np.unique(df["year"].values):
        ii = np.where(df["year"].values == Y)[0]
        y[ii] = y[rng.permutation(ii)]
    return y


# ---------------------------------------------------------------------------
# 5. Interpretability
# ---------------------------------------------------------------------------
@torch.no_grad()
def attention_by_role(model, Es, Rs, C, idx, device, max_len=256) -> pd.Series:
    """Share of pooling attention that goes to each speaker role vs. that role's share of sentences."""
    model.eval()
    att, cnt = np.zeros(len(ROLES)), np.zeros(len(ROLES))
    for i in idx:
        x, m, r, c = _batch(Es, Rs, C, np.array([i]), max_len, False, None, 0)
        _, w = model(x.to(device), m.to(device), r.to(device), c.to(device) if c is not None else None,
                     return_attn=True)
        w = w[0].cpu().numpy(); rr = r[0].numpy()
        for k in range(1, len(ROLES)):
            att[k] += w[rr == k].sum()
            cnt[k] += (rr == k).mean()
    n = max(len(idx), 1)
    return pd.DataFrame({"attention_share": att[1:] / n, "sentence_share": cnt[1:] / n,
                         "ratio": (att[1:] / np.maximum(cnt[1:], 1e-9))}, index=ROLES[1:])


@torch.no_grad()
def top_sentences(model, Es, Rs, Ss, C, i, device, k=5, max_len=256):
    model.eval()
    x, m, r, c = _batch(Es, Rs, C, np.array([i]), max_len, False, None, 0)
    logit, w = model(x.to(device), m.to(device), r.to(device), c.to(device) if c is not None else None,
                     return_attn=True)
    w = w[0].cpu().numpy()
    n = min(len(Ss[i]), max_len)
    top = np.argsort(-w[:n])[:k]
    return float(torch.sigmoid(logit)[0]), [(float(w[j]), ROLES[int(Rs[i][j])], str(Ss[i][j])) for j in top]



# ---------------------------------------------------------------------------
# 6. Sentiment tones from the cached sentences / embeddings (no re-encoding)
# ---------------------------------------------------------------------------
TONE_ROLES = ["analyst_question", "mgmt_answer", "ceo_prepared", "cfo_prepared", "prepared_other"]


def tones_from_probs(probs: np.ndarray, roles: np.ndarray) -> dict:
    """probs (n,3) [pos,neg,neu] -> all_tone + tone per speaker role (+ management-wide tones)."""
    t = probs[:, 0] - probs[:, 1]
    out = {"all_tone": float(t.mean()) if len(t) else np.nan}
    for r in TONE_ROLES:
        m = roles == ROLE_ID[r]
        out[f"{r}_tone"] = float(t[m].mean()) if m.any() else np.nan
    prep = np.isin(roles, [ROLE_ID["ceo_prepared"], ROLE_ID["cfo_prepared"], ROLE_ID["prepared_other"]])
    out["prep_tone"] = float(t[prep].mean()) if prep.any() else np.nan
    out["mgmt_tone"] = float(t[prep | (roles == ROLE_ID["mgmt_answer"])].mean()) if (prep | (roles == ROLE_ID["mgmt_answer"])).any() else np.nan
    return out


def _resumable(call_ids, cache_path, fn, desc, save_every=50):
    from tqdm.auto import tqdm
    done = pd.read_parquet(cache_path) if os.path.exists(cache_path) else pd.DataFrame(columns=["call_id"])
    todo = [c for c in call_ids if c not in set(done["call_id"])]
    rows = []
    for k, cid in enumerate(tqdm(todo, desc=desc)):
        r = fn(cid)
        if r is not None:
            rows.append({"call_id": cid, **r})
        if len(rows) >= save_every or (k == len(todo) - 1 and rows):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(cache_path, index=False)
            rows = []
    return done


def finbert_tones_cached(call_ids, emb_dir: str, cache_path: str, scorer=None) -> pd.DataFrame:
    """FinBERT on exactly the sentences stored with the embeddings (same sample for all models)."""
    scorer = scorer or ep.FinBertScorer()

    def fn(cid):
        p = os.path.join(emb_dir, f"{cid}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        return tones_from_probs(scorer(list(z["sents"])), z["roles"])
    return _resumable(list(call_ids), cache_path, fn, "FinBERT on cached sentences")


@torch.no_grad()
def mha_tones_cached(checkpoint: str, call_ids, emb_dir: str, cache_path: str, window: int = 8,
                     stride: int = 4, device=None) -> pd.DataFrame:
    """Sentiment-MHA tone from cached embeddings: overlapping windows inside each speaker block."""
    from mha_sentiment import load_checkpoint, predict_proba
    device = device or best_device()
    model = load_checkpoint(checkpoint, device)

    def fn(cid):
        p = os.path.join(emb_dir, f"{cid}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        E, R = z["E"].astype(np.float32), z["roles"]
        n = len(E)
        acc, cnt = np.zeros(n), np.zeros(n)
        wins, spans = [], []
        i = 0
        while i < n:                                     # contiguous same-role blocks
            j = i
            while j < n and R[j] == R[i]:
                j += 1
            L = j - i
            starts = list(range(i, i + max(L - window, 0) + 1, stride))
            if starts[-1] + window < j:
                starts.append(j - window)
            for s0 in starts:
                e0 = min(s0 + window, j)
                wins.append(E[s0:e0]); spans.append((s0, e0))
            i = j
        pw = predict_proba(model, wins, device, bs=128, max_len=window)
        for (a, b), pp in zip(spans, pw):
            acc[a:b] += pp; cnt[a:b] += 1
        p_pos = acc / np.maximum(cnt, 1)
        return tones_from_probs(np.column_stack([p_pos, 1 - p_pos, np.zeros(n)]), R)
    return _resumable(list(call_ids), cache_path, fn, "sentiment-MHA on cached embeddings")
