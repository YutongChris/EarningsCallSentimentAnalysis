"""
ec_pipeline.py
==============
Earnings-call sentiment -> 5-day abnormal stock returns:
a test of the *marginal* (incremental) predictive power of sentiment
beyond price-based controls.

Pipeline
--------
1. load_transcripts()      transcripts (HuggingFace S&P 500 dataset or your own file)
2. score_calls()           FinBERT sentence-level sentiment, aggregated per call
                           (prepared remarks / Q&A / all), cached + resumable
3. download_prices()       daily adjusted closes (yfinance) + benchmark
4. build_events()          align each call to its reaction day, compute
                           market-model abnormal returns, targets and controls
5. fetch_eps_surprise()    optional EPS-surprise control (yfinance)
6. make_panel()            merge everything, add sentiment changes, winsorize
7. insample_tests()        OLS with firm-clustered SEs: does sentiment add to controls?
8. walk_forward()          expanding-window out-of-sample: baseline vs +sentiment
                           (R2_oos, IC, hit rate, AUC, Clark-West, McNemar)
9. permutation_test()      shuffle sentiment -> null distribution of the lift
10. portfolio_sort()       mean CAR by sentiment tercile, high-minus-low spread
11. summarize()            headline numbers + resume-ready sentence

All look-ahead is avoided: controls only use information available at the
close *before* the reaction day; out-of-sample models are trained only on
earlier years.
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # paths
    out_dir: str = "outputs"
    cache_dir: str = "cache"
    ticker_csv: str = "DATA/Data Collection/internet_companies.csv"
    transcripts_path: Optional[str] = None   # your own parquet/csv; None -> HuggingFace
    hf_dataset: str = "kurry/sp500_earnings_transcripts"

    # universe / sample
    universe: str = "internet"               # "internet" (ticker_csv) | "all"
    max_tickers_if_all: Optional[int] = None # subsample when universe="all"
    start_year: int = 2010
    end_year: int = 2025
    min_transcript_chars: int = 3000
    benchmark: str = "QQQ"                   # QQQ for internet/tech, SPY for broad
    unknown_timing: str = "post"             # assumption when call time is missing

    # sentiment
    finbert_model: str = "ProsusAI/finbert"
    batch_size: int = 64
    max_length: int = 128
    max_sentences_per_call: Optional[int] = None  # e.g. 150 for a quick CPU run
    min_sentence_words: int = 6

    # event study
    horizon: int = 5
    beta_window: int = 120
    beta_gap: int = 10
    min_beta_obs: int = 60
    winsor: float = 0.01                     # winsorize targets at 1% / 99%

    # tests
    time_fe: bool = True                     # year-quarter fixed effects in OLS
    first_test_year: Optional[int] = None    # None -> 4th year of sample
    n_permutations: int = 500
    n_bootstrap: int = 2000
    seed: int = 42

    def __post_init__(self):
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)


# Tickers that were renamed: old -> current
TICKER_ALIASES = {"PCLN": "BKNG", "FB": "META", "GOOG": "GOOGL", "TWTR": "TWTR"}


# ---------------------------------------------------------------------------
# 1. Transcripts
# ---------------------------------------------------------------------------
def load_universe(cfg: Config) -> list[str]:
    t = pd.read_csv(cfg.ticker_csv)["ticker"].astype(str).str.upper().str.strip()
    return sorted({TICKER_ALIASES.get(x, x) for x in t})


def _classify_timing(ts: pd.Timestamp) -> str:
    """Call time (assumed US/Eastern) -> 'pre' | 'during' | 'post' | 'unknown'."""
    if pd.isna(ts):
        return "unknown"
    h = ts.hour + ts.minute / 60
    if h == 0:
        return "unknown"
    if h < 9.5:
        return "pre"
    if h >= 16:
        return "post"
    return "during"


def load_transcripts(cfg: Config) -> pd.DataFrame:
    """
    Returns one row per call with columns:
        call_id, ticker, call_dt, timing, year, quarter, text, turns
    `turns` is a list of {"speaker", "text"} dicts when available, else None.

    Own data: set cfg.transcripts_path to a parquet/csv with at least
        ticker, date (datetime, ideally incl. time of day, US/Eastern), text
    """
    if cfg.transcripts_path:
        p = cfg.transcripts_path
        raw = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
        raw = raw.rename(columns={"symbol": "ticker", "content": "text",
                                  "transcript": "text", "datetime": "date"})
        if "structured_content" not in raw.columns:
            raw["structured_content"] = None
    else:
        from datasets import load_dataset  # pip install datasets
        ds = load_dataset(cfg.hf_dataset, split="train")
        if cfg.universe == "internet":
            keep = set(load_universe(cfg))
            ds = ds.filter(lambda s: s in keep, input_columns="symbol")
        cols = [c for c in ["symbol", "date", "content", "structured_content",
                            "year", "quarter"] if c in ds.column_names]
        raw = ds.select_columns(cols).to_pandas()
        raw = raw.rename(columns={"symbol": "ticker", "content": "text"})

    df = pd.DataFrame({
        "ticker": raw["ticker"].astype(str).str.upper().map(lambda x: TICKER_ALIASES.get(x, x)),
        "call_dt": pd.to_datetime(raw["date"], errors="coerce"),
        "text": raw["text"].fillna("").astype(str),
        "turns": raw.get("structured_content", pd.Series([None] * len(raw))).values,
    })
    df = df.dropna(subset=["call_dt"])
    df = df[df["text"].str.len() >= cfg.min_transcript_chars]
    df = df[(df.call_dt.dt.year >= cfg.start_year) & (df.call_dt.dt.year <= cfg.end_year)]

    if cfg.universe == "all" and cfg.max_tickers_if_all:
        rng = np.random.default_rng(cfg.seed)
        tick = df["ticker"].unique()
        pick = rng.choice(tick, size=min(cfg.max_tickers_if_all, len(tick)), replace=False)
        df = df[df["ticker"].isin(pick)]

    df = df.sort_values(["ticker", "call_dt"])
    df["call_date"] = df.call_dt.dt.normalize()
    df = df.drop_duplicates(["ticker", "call_date"], keep="last")
    df["timing"] = df["call_dt"].map(_classify_timing)
    df["year"] = df.call_dt.dt.year
    df["quarter"] = df.call_dt.dt.quarter
    df["call_id"] = df["ticker"] + "_" + df["call_dt"].dt.strftime("%Y%m%d")
    return df.reset_index(drop=True)[
        ["call_id", "ticker", "call_dt", "call_date", "timing", "year", "quarter", "text", "turns"]
    ]


# ---------------------------------------------------------------------------
# 2. Text processing + sentiment
# ---------------------------------------------------------------------------
_QA_MARKERS = re.compile(
    r"(question[- ]and[- ]answer|questions?[- ]and[- ]answers?|\bQ\s?&\s?A\b|"
    r"open (?:up )?the (?:call|line|lines|floor) (?:up )?(?:for|to) (?:your )?questions|"
    r"(?:our|your|the) first question|take (?:your|our) first question|"
    r"begin the question)", re.IGNORECASE)

_BOILERPLATE = re.compile(
    r"(forward[- ]looking|safe harbor|risk factors|non-gaap|reconciliation|"
    r"this call is being recorded|replay|webcast|press release|form 10-[kq]|"
    r"sec filings?|investor relations website|operator instructions)", re.IGNORECASE)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sections(text: str, turns=None) -> tuple[str, str]:
    """Split a transcript into (prepared remarks, Q&A)."""
    if turns is not None and len(turns) > 3:
        try:
            turns = list(turns)
            n = len(turns)
            for i, t in enumerate(turns):
                spk = str(t.get("speaker", "")).lower()
                txt = str(t.get("text", ""))
                if i > 1 and "operator" in spk and _QA_MARKERS.search(txt):
                    body = lambda ts: " ".join(str(x.get("text", "")) for x in ts
                                               if "operator" not in str(x.get("speaker", "")).lower())
                    return body(turns[:i]), body(turns[i:])
            # no operator marker -> fall back to raw text
            text = " ".join(str(t.get("text", "")) for t in turns) or text
        except Exception:
            pass
    m = None
    start = int(len(text) * 0.15)          # Q&A never starts in the first 15%
    for mm in _QA_MARKERS.finditer(text):
        if mm.start() >= start:
            m = mm
            break
    if m is None:
        return text, ""
    return text[:m.start()], text[m.start():]


def to_sentences(text: str, min_words: int = 6) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if len(s.split()) < min_words or _BOILERPLATE.search(s):
            continue
        out.append(s[:1000])
    return out


class FinBertScorer:
    """Callable: list[str] -> ndarray (n, 3) of probabilities [pos, neg, neu]."""

    def __init__(self, model_name="ProsusAI/finbert", batch_size=64, max_length=128, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.order = [next(i for i, l in id2label.items() if l.startswith(name))
                      for name in ("pos", "neg", "neu")]
        self.batch_size, self.max_length = batch_size, max_length
        print(f"FinBERT on {self.device}")

    def __call__(self, sentences: Sequence[str]) -> np.ndarray:
        torch = self.torch
        if len(sentences) == 0:
            return np.zeros((0, 3))
        idx = np.argsort([len(s) for s in sentences])        # length-sorted batches = faster
        probs = np.zeros((len(sentences), 3), dtype=np.float32)
        with torch.inference_mode():
            for b in range(0, len(idx), self.batch_size):
                bi = idx[b:b + self.batch_size]
                enc = self.tok([sentences[i] for i in bi], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                p = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                probs[bi] = p[:, self.order]
        return probs


def _aggregate(probs: np.ndarray, prefix: str) -> dict:
    if len(probs) == 0:
        return {f"{prefix}_tone": np.nan, f"{prefix}_net": np.nan,
                f"{prefix}_neg": np.nan, f"{prefix}_n": 0}
    lab = probs.argmax(1)
    npos, nneg = (lab == 0).sum(), (lab == 1).sum()
    return {
        f"{prefix}_tone": float((probs[:, 0] - probs[:, 1]).mean()),   # mean P(pos)-P(neg)
        f"{prefix}_net": float((npos - nneg) / (npos + nneg + 1)),      # net share of polar sentences
        f"{prefix}_neg": float(nneg / len(lab)),                        # share negative
        f"{prefix}_n": int(len(lab)),
    }


def score_calls(calls: pd.DataFrame, cfg: Config,
                scorer: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
                save_every: int = 25) -> pd.DataFrame:
    """
    Sentence-level scoring -> one row per call. Cached in cache/sentiment.parquet
    and resumable (already scored call_ids are skipped).

    `scorer` can be any callable list[str] -> (n,3) [pos,neg,neu] probabilities,
    e.g. a wrapper around your own Multi-Head-Attention classifier.
    """
    from tqdm.auto import tqdm
    path = os.path.join(cfg.cache_dir, "sentiment.parquet")
    done = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["call_id"])
    todo = calls[~calls["call_id"].isin(set(done["call_id"]))]
    if len(todo) == 0:
        return done
    scorer = scorer or FinBertScorer(cfg.finbert_model, cfg.batch_size, cfg.max_length)
    rng = np.random.default_rng(cfg.seed)
    rows = []

    def flush():
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(path, index=False)
            rows = []

    for _, r in tqdm(todo.iterrows(), total=len(todo), desc="scoring calls"):
        prep, qa = split_sections(r["text"], r["turns"])
        s_prep = to_sentences(prep, cfg.min_sentence_words)
        s_qa = to_sentences(qa, cfg.min_sentence_words)
        k = cfg.max_sentences_per_call
        if k and len(s_prep) + len(s_qa) > k:          # proportional subsample
            frac = k / (len(s_prep) + len(s_qa))
            s_prep = list(rng.choice(s_prep, max(1, int(len(s_prep) * frac)), replace=False)) if s_prep else []
            s_qa = list(rng.choice(s_qa, max(1, int(len(s_qa) * frac)), replace=False)) if s_qa else []
        p = scorer(s_prep + s_qa)
        pp, pq = p[:len(s_prep)], p[len(s_prep):]
        row = {"call_id": r["call_id"]}
        row.update(_aggregate(p, "all"))
        row.update(_aggregate(pp, "prep"))
        row.update(_aggregate(pq, "qa"))
        rows.append(row)
        if len(rows) >= save_every:
            flush()
    flush()
    return done


# ---------------------------------------------------------------------------
# 3. Prices
# ---------------------------------------------------------------------------
def download_prices(tickers: Sequence[str], start, end, cfg: Config) -> pd.DataFrame:
    """Wide DataFrame of adjusted closes (index = trading days). Cached."""
    path = os.path.join(cfg.cache_dir, "prices.parquet")
    want = sorted(set(tickers) | {cfg.benchmark})
    if os.path.exists(path):
        px = pd.read_parquet(path)
        if set(want) <= set(px.columns):
            return px[want]
    import yfinance as yf
    frames = []
    for i in range(0, len(want), 20):
        chunk = want[i:i + 20]
        d = yf.download(chunk, start=start, end=end, auto_adjust=True,
                        progress=False, group_by="column", threads=True)
        c = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": chunk[0]})
        frames.append(c)
    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()].sort_index()
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    missing = [t for t in want if t not in px.columns or px[t].notna().sum() < 100]
    if missing:
        print("No / too little price data (dropped):", missing)
    px = px[[t for t in want if t not in missing]]
    px.to_parquet(path)
    return px


# ---------------------------------------------------------------------------
# 4. Event alignment, abnormal returns, targets, controls
# ---------------------------------------------------------------------------
def build_events(calls: pd.DataFrame, px: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    For each call: reaction day r =
        first trading day >= call date   if the call is pre-market / during market
        first trading day >  call date   if after close (or unknown -> cfg.unknown_timing)
    Base price = close of day r-1, i.e. strictly *before* the call.

    Abnormal return: AR_t = r_t - beta * r_m,t, beta from a market model on
    [r - gap - window, r - gap).

    Targets (log, abnormal):
        car_5d    = sum AR over [r, r+4]    5-day reaction incl. announcement day
        car_drift = sum AR over [r+1, r+5]  5 days *after* the reaction day (tradable)
    Controls (known at close of r-1):
        mom_20  abnormal return over [r-20, r-1]
        vol_60  daily return volatility over [r-60, r-1]
        mkt_20  benchmark return over [r-20, r-1]
    """
    H = cfg.horizon
    lr = np.log(px).diff()
    days = lr.index.values
    m = lr[cfg.benchmark].values
    out = []
    for _, c in calls.iterrows():
        t = c["ticker"]
        if t not in lr.columns:
            continue
        s = lr[t].values
        timing = c["timing"] if c["timing"] != "unknown" else cfg.unknown_timing
        d = np.datetime64(c["call_date"])
        i_r = np.searchsorted(days, d, side="right" if timing == "post" else "left")
        lo_beta = i_r - cfg.beta_gap - cfg.beta_window
        if i_r - 61 < 0 or i_r + H + 1 > len(days):
            continue
        win = slice(max(lo_beta, 1), i_r - cfg.beta_gap)
        xs, ys = m[win], s[win]
        ok = ~(np.isnan(xs) | np.isnan(ys))
        beta = (np.cov(ys[ok], xs[ok])[0, 1] / np.var(xs[ok], ddof=1)
                if ok.sum() >= cfg.min_beta_obs else 1.0)
        ar = s - beta * m
        seg = lambda a, b: ar[i_r + a: i_r + b + 1]
        if np.isnan(seg(-60, H)).mean() > 0.1 or np.isnan(seg(0, H)).any():
            continue
        raw = ar[i_r - 5: min(i_r + 11, len(days))]
        path = np.r_[np.nancumsum(raw), np.full(16 - len(raw), np.nan)]
        out.append({
            "call_id": c["call_id"], "ticker": t, "call_dt": c["call_dt"],
            "timing": c["timing"], "reaction_day": pd.Timestamp(days[i_r]),
            "beta": beta,
            "car_5d": np.nansum(seg(0, H - 1)),
            "car_drift": np.nansum(seg(1, H)),
            "car_react": ar[i_r],
            "ret_5d": np.nansum(s[i_r: i_r + H]),
            "mom_20": np.nansum(seg(-20, -1)),
            "vol_60": np.nanstd(s[i_r - 60: i_r], ddof=1),
            "mkt_20": np.nansum(m[i_r - 20: i_r]),
            "car_path": path.astype(float).tolist(),   # CAR from day -5 to +10
        })
    ev = pd.DataFrame(out)
    print(f"events built: {len(ev)} / {len(calls)} calls")
    return ev


# ---------------------------------------------------------------------------
# 5. Optional EPS surprise
# ---------------------------------------------------------------------------
def fetch_eps_surprise(tickers: Sequence[str], cfg: Config, limit: int = 100) -> pd.DataFrame:
    """yfinance earnings dates with EPS surprise (%). Coverage varies; fails gracefully."""
    path = os.path.join(cfg.cache_dir, "eps_surprise.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    import yfinance as yf
    rows = []
    for t in tickers:
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=limit)
            if e is None or e.empty:
                continue
            e = e.reset_index()
            e.columns = [str(c) for c in e.columns]
            dcol = [c for c in e.columns if "Date" in c][0]
            scol = [c for c in e.columns if "Surprise" in c][0]
            e = e[[dcol, scol]].dropna()
            e["ticker"] = t
            e["earn_date"] = pd.to_datetime(e[dcol]).dt.tz_localize(None).dt.normalize()
            e["eps_surprise"] = pd.to_numeric(e[scol], errors="coerce") / 100
            rows.append(e[["ticker", "earn_date", "eps_surprise"]])
        except Exception as ex:
            print(f"  surprise {t}: {type(ex).__name__}")
    sp = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "earn_date", "eps_surprise"])
    sp.to_parquet(path, index=False)
    return sp


# ---------------------------------------------------------------------------
# 6. Panel
# ---------------------------------------------------------------------------
SENT_COLS = ["all_tone", "prep_tone", "qa_tone", "all_net", "all_neg"]


def make_panel(events: pd.DataFrame, sent: pd.DataFrame, cfg: Config,
               surprise: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    df = events.merge(sent, on="call_id", how="inner").sort_values(["ticker", "call_dt"])
    df["year"] = df.call_dt.dt.year
    df["yq"] = df.call_dt.dt.year.astype(str) + "Q" + df.call_dt.dt.quarter.astype(str)
    # sentiment *change* vs same firm's previous call (removes firm-level speaking style)
    g = df.groupby("ticker")
    df["d_tone"] = df["all_tone"] - g["all_tone"].shift(1)
    df["d_tone"] = df["d_tone"].where((df.call_dt - g["call_dt"].shift(1)).dt.days < 200)
    df["prev_car"] = g["car_5d"].shift(1)
    # firm-demeaned tone using only *past* calls (no look-ahead)
    past_mean = g["all_tone"].transform(lambda x: x.shift(1).expanding().mean())
    df["tone_vs_hist"] = df["all_tone"] - past_mean
    if surprise is not None and len(surprise):
        sp = surprise.sort_values("earn_date")
        df = pd.merge_asof(df.sort_values("call_dt"), sp.rename(columns={"earn_date": "call_dt_s"}),
                           left_on="call_dt", right_on="call_dt_s", by="ticker",
                           direction="nearest", tolerance=pd.Timedelta(days=3))
        df["eps_surprise"] = df["eps_surprise"].clip(-1, 1)
        df = df.drop(columns=["call_dt_s"])
    for tcol in ["car_5d", "car_drift", "car_react", "ret_5d"]:
        lo, hi = df[tcol].quantile([cfg.winsor, 1 - cfg.winsor])
        df[tcol] = df[tcol].clip(lo, hi)
    for c in ["mom_20", "prev_car"]:
        lo, hi = df[c].quantile([cfg.winsor, 1 - cfg.winsor])
        df[c] = df[c].clip(lo, hi)
    return df.sort_values("call_dt").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 7. In-sample regressions
# ---------------------------------------------------------------------------
def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def insample_tests(df: pd.DataFrame, target: str, controls: list[str], cfg: Config,
                   sent_specs: Optional[dict] = None) -> pd.DataFrame:
    """
    Nested OLS with firm-clustered SEs:
        M0:   target ~ controls (+ year-quarter FE)
        M_k:  M0 + sentiment spec k
    Sentiment variables are z-scored, so coefficients = return per 1 SD of sentiment.
    """
    import statsmodels.formula.api as smf
    sent_specs = sent_specs or {
        "tone (all)": ["all_tone"],
        "tone change vs prev call": ["d_tone"],
        "tone vs firm history": ["tone_vs_hist"],
        "prepared + Q&A": ["prep_tone", "qa_tone"],
        "net polar share": ["all_net"],
    }
    all_sent = sorted({v for vs in sent_specs.values() for v in vs})
    d = df.dropna(subset=[target] + controls + all_sent).copy()
    for v in all_sent + controls:
        d[v + "_z"] = _z(d[v])
    fe = " + C(yq)" if cfg.time_fe else ""
    rhs0 = " + ".join(c + "_z" for c in controls) if controls else "1"
    groups = d["ticker"].astype("category").cat.codes
    fit = lambda f: smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    m0 = fit(f"{target} ~ {rhs0}{fe}")
    rows = [{"spec": "baseline (controls only)", "n": int(m0.nobs), "adj_r2": m0.rsquared_adj,
             "r2": m0.rsquared}]
    for name, vs in sent_specs.items():
        rhs = rhs0 + " + " + " + ".join(v + "_z" for v in vs)
        m1 = fit(f"{target} ~ {rhs}{fe}")
        wald = m1.wald_test(" , ".join(f"{v}_z = 0" for v in vs), scalar=True)
        row = {"spec": name, "n": int(m1.nobs), "adj_r2": m1.rsquared_adj, "r2": m1.rsquared,
               "delta_r2": m1.rsquared - m0.rsquared, "joint_p": float(wald.pvalue)}
        for v in vs:
            row[f"{v}: coef(%/1SD)"] = 100 * m1.params[v + "_z"]
            row[f"{v}: t"] = m1.tvalues[v + "_z"]
            row[f"{v}: p"] = m1.pvalues[v + "_z"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Walk-forward out-of-sample
# ---------------------------------------------------------------------------
def _wf_predictions(df, target, base_feats, sent_feats, first_test_year, sent_override=None):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    years = sorted(df["year"].unique())
    preds = []
    X_sent = df[sent_feats].values if sent_override is None else sent_override
    Xb_all = df[base_feats].values if base_feats else np.zeros((len(df), 0))
    Xs_all = np.hstack([Xb_all, X_sent])
    y_all = df[target].values
    yr = df["year"].values
    for Y in [y for y in years if y >= first_test_year]:
        tr, te = yr < Y, yr == Y
        if tr.sum() < 100 or te.sum() == 0:
            continue
        ytr = y_all[tr]
        p = {"idx": np.where(te)[0], "mean": np.full(te.sum(), ytr.mean())}
        for tag, X in (("base", Xb_all), ("sent", Xs_all)):
            if X.shape[1] == 0:
                p[f"{tag}_reg"] = np.full(te.sum(), ytr.mean())
                p[f"{tag}_prob"] = np.full(te.sum(), (ytr > 0).mean())
                continue
            reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X[tr], ytr)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X[tr], ytr > 0)
            p[f"{tag}_reg"] = reg.predict(X[te])
            p[f"{tag}_prob"] = clf.predict_proba(X[te])[:, 1]
        preds.append(pd.DataFrame(p))
    P = pd.concat(preds, ignore_index=True)
    P["y"] = y_all[P["idx"]]
    P["yq"] = df["yq"].values[P["idx"]]
    return P


def _oos_metrics(P: pd.DataFrame) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    y, up = P["y"].values, (P["y"].values > 0)
    sse0 = ((y - P["mean"]) ** 2).sum()
    r = {}
    for tag in ("base", "sent"):
        f, pr = P[f"{tag}_reg"].values, P[f"{tag}_prob"].values
        r[f"{tag}_r2_oos"] = 1 - ((y - f) ** 2).sum() / sse0
        r[f"{tag}_ic"] = spearmanr(f, y).correlation if np.std(f) > 0 else 0.0
        r[f"{tag}_acc"] = ((pr > 0.5) == up).mean()
        r[f"{tag}_auc"] = roc_auc_score(up, pr) if np.std(pr) > 0 else 0.5
    r["lift_acc"] = r["sent_acc"] - r["base_acc"]
    r["lift_auc"] = r["sent_auc"] - r["base_auc"]
    r["lift_r2_oos"] = r["sent_r2_oos"] - r["base_r2_oos"]
    r["lift_ic"] = r["sent_ic"] - r["base_ic"]
    return r


def walk_forward(df: pd.DataFrame, target: str, base_feats: list[str], sent_feats: list[str],
                 cfg: Config) -> tuple[dict, pd.DataFrame]:
    """
    Expanding window: for each test year Y, fit on all calls before Y, predict year Y.
    Baseline = price controls; augmented = controls + sentiment.
    Significance:
      * Clark-West (2007) test for nested-model MSE (one-sided)
      * McNemar exact test on direction classification
      * cluster (year-quarter) bootstrap CI for the accuracy / AUC lift
    """
    from scipy.stats import norm
    from statsmodels.stats.contingency_tables import mcnemar
    d = df.dropna(subset=[target] + base_feats + sent_feats).sort_values("call_dt").reset_index(drop=True)
    years = sorted(d["year"].unique())
    fty = cfg.first_test_year or years[min(3, len(years) - 1)]
    P = _wf_predictions(d, target, base_feats, sent_feats, fty)
    res = _oos_metrics(P)
    res.update({"target": target, "n_oos": len(P), "first_test_year": int(fty),
                "test_years": f"{int(fty)}-{int(max(years))}"})

    # Clark-West, SE clustered by year-quarter
    y, f0, f1 = P["y"].values, P["base_reg"].values, P["sent_reg"].values
    cw = (y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2)
    cl = pd.Series(cw - cw.mean()).groupby(P["yq"].values).sum()
    G = len(cl)
    se = math.sqrt((cl ** 2).sum() * G / (G - 1)) / len(cw) if G > 1 else np.nan
    res["cw_t"] = cw.mean() / se if se and se > 0 else np.nan
    res["cw_p"] = 1 - norm.cdf(res["cw_t"]) if not np.isnan(res["cw_t"]) else np.nan

    # McNemar on direction
    up = y > 0
    c0, c1 = (P["base_prob"] > 0.5) == up, (P["sent_prob"] > 0.5) == up
    tbl = [[int((c0 & c1).sum()), int((c0 & ~c1).sum())],
           [int((~c0 & c1).sum()), int((~c0 & ~c1).sum())]]
    res["mcnemar_p"] = float(mcnemar(tbl, exact=True).pvalue)
    res["mcnemar_table"] = tbl

    # cluster bootstrap CI of lifts
    rng = np.random.default_rng(cfg.seed)
    groups = {k: v.index.values for k, v in P.groupby("yq")}
    keys = list(groups)
    boots = []
    for _ in range(cfg.n_bootstrap):
        ii = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        Pb = P.iloc[ii]
        if Pb["y"].gt(0).nunique() < 2:
            continue
        m = _oos_metrics(Pb)
        boots.append((m["lift_acc"], m["lift_auc"], m["lift_r2_oos"]))
    b = np.array(boots)
    for j, k in enumerate(["lift_acc", "lift_auc", "lift_r2_oos"]):
        res[f"{k}_ci95"] = (float(np.percentile(b[:, j], 2.5)), float(np.percentile(b[:, j], 97.5)))
    return res, P


# ---------------------------------------------------------------------------
# 9. Permutation test
# ---------------------------------------------------------------------------
def permutation_test(df: pd.DataFrame, target: str, base_feats: list[str], sent_feats: list[str],
                     cfg: Config, observed: dict) -> dict:
    """
    Null: sentiment carries no information. Shuffle sentiment rows *within year*
    (keeps the time structure), redo the whole walk-forward, record the lift.
    p = (1 + #{null lift >= observed}) / (1 + N).
    """
    from tqdm.auto import tqdm
    d = df.dropna(subset=[target] + base_feats + sent_feats).sort_values("call_dt").reset_index(drop=True)
    rng = np.random.default_rng(cfg.seed + 1)
    S = d[sent_feats].values
    yr = d["year"].values
    fty = observed["first_test_year"]
    null = {"lift_acc": [], "lift_auc": [], "lift_r2_oos": [], "lift_ic": []}
    for _ in tqdm(range(cfg.n_permutations), desc=f"permutations ({target})"):
        Sp = S.copy()
        for Y in np.unique(yr):
            ii = np.where(yr == Y)[0]
            Sp[ii] = S[rng.permutation(ii)]
        m = _oos_metrics(_wf_predictions(d, target, base_feats, sent_feats, fty, sent_override=Sp))
        for k in null:
            null[k].append(m[k])
    out = {}
    for k, v in null.items():
        v = np.asarray(v)
        out[f"perm_p_{k}"] = float((1 + (v >= observed[k]).sum()) / (1 + len(v)))
        out[f"perm_null95_{k}"] = float(np.percentile(v, 95))
    return out


# ---------------------------------------------------------------------------
# 10. Portfolio sort
# ---------------------------------------------------------------------------
def portfolio_sort(df: pd.DataFrame, sent_col: str, targets: list[str], n_groups: int = 3):
    """
    Within each calendar quarter, rank calls by sentiment into n_groups.
    Report mean CAR per group and the High-minus-Low spread (t-stat across quarters).
    """
    from scipy.stats import ttest_1samp
    d = df.dropna(subset=[sent_col] + targets).copy()
    d["grp"] = d.groupby("yq")[sent_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_groups, labels=False) if len(s) >= n_groups else np.nan)
    d = d.dropna(subset=["grp"])
    d["grp"] = d["grp"].astype(int) + 1
    table = d.groupby("grp")[targets].mean() * 100
    table["n"] = d.groupby("grp").size()
    spreads = {}
    for t in targets:
        q = d.groupby(["yq", "grp"])[t].mean().unstack()
        hl = (q[n_groups] - q[1]).dropna()
        tt = ttest_1samp(hl, 0)
        spreads[t] = {"hml_mean_pct": 100 * hl.mean(), "t": float(tt.statistic),
                      "p": float(tt.pvalue), "n_quarters": int(len(hl))}
    return table, spreads, d


def plot_car_paths(d_grouped: pd.DataFrame, n_groups: int, path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(-5, 11)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#c0392b", "#7f8c8d", "#2471a3"] if n_groups == 3 else None
    for g in range(1, n_groups + 1):
        arr = np.array([p for p in d_grouped.loc[d_grouped.grp == g, "car_path"]], dtype=float)
        mean = np.nanmean(arr, axis=0) * 100
        lab = {1: "Low sentiment", n_groups: "High sentiment"}.get(g, "Middle" if n_groups == 3 else f"Group {g}")
        ax.plot(x, mean - mean[4], marker="o", ms=3, label=lab,
                color=colors[g - 1] if colors else None)   # re-base at day -1
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Trading days relative to reaction day")
    ax.set_ylabel("Cumulative abnormal return (%)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Summary
# ---------------------------------------------------------------------------
def summarize(panel, insample, oos, perm, spreads, cfg: Config, target_main="car_5d") -> str:
    o, pm = oos[target_main], perm.get(target_main, {})
    ins = insample[target_main].set_index("spec").loc["tone (all)"]
    sig_in = ins["joint_p"] < 0.05
    # primary (pre-specified) OOS test = permutation p of the accuracy lift; others are robustness
    sig_oos = pm.get("perm_p_lift_acc", 1) < 0.05
    n_calls, n_firms = len(panel), panel["ticker"].nunique()
    yrs = f"{panel.year.min()}-{panel.year.max()}"
    lines = [
        "# Results summary", "",
        f"Sample: {n_calls} earnings calls, {n_firms} firms, {yrs}. Benchmark {cfg.benchmark}.", "",
        f"## Target: {target_main}",
        f"In-sample: 1 SD higher tone -> {ins['all_tone: coef(%/1SD)']:+.2f}% 5-day CAR "
        f"(t={ins['all_tone: t']:.2f}, p={ins['all_tone: p']:.3f}); "
        f"incremental R^2 = {100 * ins['delta_r2']:.2f} pp over controls.",
        f"Out-of-sample ({o['test_years']}, n={o['n_oos']}): direction accuracy "
        f"{100 * o['base_acc']:.1f}% -> {100 * o['sent_acc']:.1f}% "
        f"(lift {100 * o['lift_acc']:+.1f} pp, 95% CI [{100 * o['lift_acc_ci95'][0]:+.1f}, {100 * o['lift_acc_ci95'][1]:+.1f}], "
        f"McNemar p={o['mcnemar_p']:.3f}, permutation p={pm.get('perm_p_lift_acc', float('nan')):.3f}); "
        f"AUC {o['base_auc']:.3f} -> {o['sent_auc']:.3f}; "
        f"R2_oos {100 * o['base_r2_oos']:.2f}% -> {100 * o['sent_r2_oos']:.2f}% (Clark-West p={o['cw_p']:.3f}).",
    ]
    if "car_drift" in oos:
        od, sd = oos["car_drift"], spreads.get("car_drift", {})
        lines += ["", "## Post-reaction drift (car_drift, days +1..+5)",
                  f"OOS accuracy lift {100 * od['lift_acc']:+.1f} pp (McNemar p={od['mcnemar_p']:.3f}); "
                  f"High-minus-Low tercile spread {sd.get('hml_mean_pct', float('nan')):+.2f}% "
                  f"(t={sd.get('t', float('nan')):.2f})."]
    lines += ["", "## Resume sentence (pick the one that matches; numbers are filled in)"]
    if sig_oos:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls; adding sentiment to price-based controls lifted out-of-sample directional accuracy "
            f"from {100 * o['base_acc']:.0f}% to {100 * o['sent_acc']:.0f}% (permutation p={pm.get('perm_p_lift_acc', float('nan')):.2f}).")
    elif sig_in:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls; a 1-SD rise in tone was associated with a {ins['all_tone: coef(%/1SD)']:+.1f}% CAR "
            f"(t={ins['all_tone: t']:.1f}) beyond price controls, but the effect did not survive out-of-sample walk-forward tests.")
    else:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls with walk-forward and permutation tests; found no significant lift over price-based "
            f"controls (OOS accuracy {100 * o['base_acc']:.0f}% vs {100 * o['sent_acc']:.0f}%), suggesting tone is largely priced in.")
    txt = "\n".join(lines)
    with open(os.path.join(cfg.out_dir, "summary.md"), "w") as f:
        f.write(txt)
    return txt
