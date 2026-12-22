"""
pretrain_sentiment.py
=====================
Two-stage training for the sentiment MHA:

    stage 1  pre-train on ~6-7k labelled financial SENTENCES
             (Financial PhraseBank from the repo + Twitter Financial News + FiQA if available),
             each sentence fed as a one-sentence "passage"
    stage 2  fine-tune on the ~400 labelled news ARTICLES (Nath et al., the original task)

Evaluated on exactly the same 5 random article splits as mha_sentiment_training.ipynb,
so the numbers stay comparable with the 78% result and with the paper.
Binary task (positive / negative): neutral sentences are dropped, as in the article labels.
"""
from __future__ import annotations

import copy
import os
import re
from typing import Optional

import numpy as np
import pandas as pd
import torch

import mha_sentiment as ms


# ---------------------------------------------------------------------------
# 1. Sentence corpora
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def load_phrasebank(path: str = "DATA/labelled-news/all-data.csv") -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            d = pd.read_csv(path, header=None, names=["label", "text"], encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    d["label"] = d["label"].astype(str).str.strip().str.lower()
    d = d[d["label"].isin(["positive", "negative"])]
    return pd.DataFrame({"text": d["text"].astype(str), "y": (d["label"] == "positive").astype(int),
                         "source": "PhraseBank"})


def load_twitter() -> pd.DataFrame:
    from datasets import load_dataset
    parts = []
    for split in ("train", "validation"):
        d = load_dataset("zeroshot/twitter-financial-news-sentiment", split=split).to_pandas()
        d = d[d["label"].isin([0, 1])]                    # 0 Bearish, 1 Bullish, 2 Neutral
        parts.append(pd.DataFrame({"text": d["text"].astype(str), "y": d["label"].astype(int),
                                   "source": "Twitter"}))
    out = pd.concat(parts, ignore_index=True)
    out["text"] = out["text"].str.replace(r"https?://\S+", "", regex=True).str.strip()   # drop links
    return out


def load_fiqa(threshold: float = 0.1) -> pd.DataFrame:
    """FiQA task-1 sentences; continuous score -> positive (> t) / negative (< -t). Needs HF access."""
    from datasets import load_dataset
    parts = []
    for split in ("train", "valid", "test"):
        d = load_dataset("TheFinAI/fiqa-sentiment-classification", split=split).to_pandas()
        d = d[(d["score"] > threshold) | (d["score"] < -threshold)]
        parts.append(pd.DataFrame({"text": d["sentence"].astype(str), "y": (d["score"] > 0).astype(int),
                                   "source": "FiQA"}))
    return pd.concat(parts, ignore_index=True)


def build_corpus(exclude_texts: Optional[list[str]] = None, use_twitter: bool = True,
                 use_fiqa: bool = True, phrasebank_path: str = "DATA/labelled-news/all-data.csv",
                 min_words: int = 4) -> pd.DataFrame:
    """
    Merge, clean and de-duplicate. Sentences that appear in the evaluation articles
    (`exclude_texts`) are removed so stage 1 never sees test material.
    Texts with conflicting labels across sources are dropped.
    """
    parts = [load_phrasebank(phrasebank_path)]
    for name, fn, on in (("Twitter", load_twitter, use_twitter), ("FiQA", load_fiqa, use_fiqa)):
        if not on:
            continue
        try:
            parts.append(fn())
        except Exception as e:
            print(f"skip {name}: {type(e).__name__}: {str(e)[:120]}")
    d = pd.concat(parts, ignore_index=True)
    d = d[d["text"].str.split().str.len() >= min_words].copy()
    d["key"] = d["text"].map(_norm)
    conflict = d.groupby("key")["y"].nunique()
    d = d[~d["key"].isin(conflict[conflict > 1].index)]
    d = d.drop_duplicates("key")
    if exclude_texts:
        ex = {_norm(t) for t in exclude_texts}
        n0 = len(d)
        d = d[~d["key"].isin(ex)]
        if n0 - len(d):
            print(f"removed {n0 - len(d)} sentences that also occur in the evaluation articles")
    return d.drop(columns="key").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Stage 1: pre-training on single sentences
# ---------------------------------------------------------------------------
def pretrain(E: np.ndarray, y: np.ndarray, mha_kw: Optional[dict] = None, val_frac: float = 0.1,
             seed: int = 0, device=None, **train_kw):
    """E: (n, dim) sentence embeddings. Returns (model, history, val_acc)."""
    from sklearn.model_selection import train_test_split
    mha_kw = mha_kw or {}
    X = [e[None, :] for e in E]                                       # one-sentence passages
    idx = np.arange(len(y))
    i_tr, i_va = train_test_split(idx, test_size=val_frac, stratify=y, random_state=seed)
    model = ms.MHASentimentModel(E.shape[1], **mha_kw)
    kw = dict(epochs=100, lr=1e-3, patience=10, bs=128)
    kw.update(train_kw)
    model, hist = ms.train_model(model, [X[i] for i in i_tr], y[i_tr], [X[i] for i in i_va], y[i_va],
                                 max_len=1, device=device, seed=seed, **kw)
    p = ms.predict_proba(model, [X[i] for i in i_va], max_len=1)
    return model, hist, float(((p > 0.5) == y[i_va]).mean())


# ---------------------------------------------------------------------------
# 3. Stage 2 + evaluation on the same article splits as before
# ---------------------------------------------------------------------------
def run_two_stage_experiment(X: list[np.ndarray], y: np.ndarray, pretrained_state: dict,
                             seeds=(0, 1, 2, 3, 4), test_size: float = 0.2, val_size: float = 0.2,
                             max_len: int = 64, mha_kw: Optional[dict] = None,
                             train_kw: Optional[dict] = None, finetune_kw: Optional[dict] = None,
                             device=None):
    """
    For each split (identical to ms.run_experiment):
        MHA (news only)            trained from scratch on the articles   [previous result]
        MHA (pretrained only)      stage-1 model applied to articles, no fine-tuning
        MHA (pretrain + finetune)  stage-1 weights, fine-tuned on the articles
    """
    from sklearn.model_selection import train_test_split
    mha_kw = mha_kw or {}
    train_kw = train_kw or dict(epochs=300, lr=1e-3, patience=30)
    finetune_kw = finetune_kw or dict(epochs=300, lr=3e-4, patience=30)
    y = np.asarray(y).astype(int)
    E = X[0].shape[1]
    rows, art = [], {}
    for seed in seeds:
        i_tmp, i_te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
        i_tr, i_va = train_test_split(i_tmp, test_size=val_size / (1 - test_size), stratify=y[i_tmp],
                                      random_state=seed)
        g = lambda ii: [X[i] for i in ii]
        res = {}
        scratch, _ = ms.train_model(ms.MHASentimentModel(E, **mha_kw), g(i_tr), y[i_tr], g(i_va), y[i_va],
                                    max_len=max_len, device=device, seed=seed, **train_kw)
        res["MHA (news only)"] = ms.predict_proba(scratch, g(i_te), max_len=max_len)
        pre = ms.MHASentimentModel(E, **mha_kw)
        pre.load_state_dict(copy.deepcopy(pretrained_state))
        pre = pre.to(device or ms.best_device())
        res["MHA (pretrained only)"] = ms.predict_proba(pre, g(i_te), max_len=max_len)
        ft = ms.MHASentimentModel(E, **mha_kw)
        ft.load_state_dict(copy.deepcopy(pretrained_state))
        ft, h = ms.train_model(ft, g(i_tr), y[i_tr], g(i_va), y[i_va], max_len=max_len, device=device,
                               seed=seed, **finetune_kw)
        res["MHA (pretrain + finetune)"] = ms.predict_proba(ft, g(i_te), max_len=max_len)
        for name, p in res.items():
            rows.append({"seed": seed, "model": name, **ms.classification_metrics(y[i_te], p)})
        if seed == seeds[0]:
            art = {"finetuned": ft, "scratch": scratch, "hist_ft": h, "i_te": i_te}
    return pd.DataFrame(rows), art


def summarize(results: pd.DataFrame, reference: str = "MHA (news only)") -> pd.DataFrame:
    agg = results.groupby("model")[["acc", "bal_acc", "f1", "auc"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    piv = results.pivot(index="seed", columns="model", values="acc")
    for m in piv.columns:
        d = piv[m] - piv[reference]
        agg.loc[m, f"acc_vs_{reference}"] = d.mean()
        agg.loc[m, "wins"] = f"{int((d > 0).sum())}/{len(d)}"
    return agg.sort_values("acc_mean", ascending=False)


# ---------------------------------------------------------------------------
# 4. Downstream helpers (earnings calls)
# ---------------------------------------------------------------------------
def add_tone_change(df: pd.DataFrame, col: str, out: Optional[str] = None, max_gap_days: int = 200) -> pd.DataFrame:
    """Tone minus the same firm's previous call (NaN if the previous call is > max_gap_days back)."""
    out = out or f"d_{col}"
    df = df.sort_values(["ticker", "call_dt"]).copy()
    g = df.groupby("ticker")
    df[out] = df[col] - g[col].shift(1)
    gap = (df["call_dt"] - g["call_dt"].shift(1)).dt.days
    df.loc[gap > max_gap_days, out] = np.nan
    return df.sort_values("call_dt").reset_index(drop=True)
