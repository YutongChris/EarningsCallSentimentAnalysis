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
    universe: str = "internet"               # "internet" (ticker_csv) | "all" | "list" (ticker_list)
    max_tickers_if_all: Optional[int] = None # subsample when universe="all"
    ticker_list: Optional[list] = None       # used when universe="list"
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


def pick_universe(cfg: Config, n_new: int = 90, min_calls: int = 40, seed: int = 0,
                  base: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Original firms (default: the internet list) + `n_new` randomly drawn firms from the
    transcript dataset with at least `min_calls` calls in [start_year, end_year].
    Returns DataFrame(ticker, group in {"original", "new"}, n_calls).
    """
    if cfg.transcripts_path:
        p = cfg.transcripts_path
        raw = pd.read_parquet(p, columns=None) if p.endswith(".parquet") else pd.read_csv(p)
        raw = raw.rename(columns={"symbol": "ticker"})[["ticker", "date"]]
    else:
        from datasets import load_dataset
        ds = load_dataset(cfg.hf_dataset, split="train")
        raw = ds.select_columns(["symbol", "date"]).to_pandas().rename(columns={"symbol": "ticker"})
    raw["ticker"] = raw["ticker"].astype(str).str.upper().map(lambda x: TICKER_ALIASES.get(x, x))
    yr = pd.to_datetime(raw["date"], errors="coerce").dt.year
    raw = raw[(yr >= cfg.start_year) & (yr <= cfg.end_year)]
    counts = raw.groupby("ticker").size()
    base = list(base) if base is not None else load_universe(cfg)
    orig = [t for t in base if t in counts.index]
    pool = sorted(t for t, n in counts.items() if n >= min_calls and t not in set(base))
    rng = np.random.default_rng(seed)
    new = list(rng.choice(pool, size=min(n_new, len(pool)), replace=False)) if pool else []
    out = pd.DataFrame({"ticker": orig + new, "group": ["original"] * len(orig) + ["new"] * len(new)})
    out["n_calls"] = out["ticker"].map(counts).astype(int)
    return out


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
        if cfg.universe in ("internet", "list"):
            keep = set(load_universe(cfg)) if cfg.universe == "internet" else set(cfg.ticker_list)
            keep |= {k for k, v in TICKER_ALIASES.items() if v in keep}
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

    if cfg.universe == "list" and cfg.ticker_list:
        df = df[df["ticker"].isin(set(cfg.ticker_list))]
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
# Strong markers = the operator actually taking the first question.
# (Weak phrases like "a question-and-answer session will follow" appear in the
#  intro and must NOT trigger the split.)
_QA_START = re.compile(
    r"(first question|our next question|question (?:comes|is coming) from|"
    r"questions? (?:will )?come[s]? from|from the line of|your line is (?:now )?open|"
    r"please go ahead with your question|we will now (?:begin|open|take) (?:the )?(?:question|q\s?&\s?a)|"
    r"(?:begin|open|start) (?:the )?(?:question[- ]and[- ]answer|q\s?&\s?a)(?: session| portion)?(?: now)?\.)",
    re.IGNORECASE)
_QA_WEAK_FUTURE = re.compile(r"(will follow|followed by|later|after (?:our|the) (?:prepared|remarks))", re.IGNORECASE)

_BOILERPLATE = re.compile(
    r"(forward[- ]looking|safe harbor|risk factors|non-gaap|reconciliation|"
    r"this call is being recorded|replay|webcast|press release|form 10-[kq]|"
    r"sec filings?|investor relations website|operator instructions)", re.IGNORECASE)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def _is_qa_start(txt: str) -> bool:
    m = _QA_START.search(txt)
    return bool(m) and not _QA_WEAK_FUTURE.search(txt[max(0, m.start() - 80): m.end() + 80])


def split_sections(text: str, turns=None) -> tuple[str, str]:
    """
    Split a transcript into (prepared remarks, Q&A).
    Q&A starts at the first operator/moderator turn that actually hands over the
    first question, and only after at least ~1,500 characters of management remarks.
    """
    if turns is not None and len(turns) > 3:
        try:
            turns = list(turns)
            seen = 0
            for i, t in enumerate(turns):
                spk = str(t.get("speaker", "")).lower()
                txt = str(t.get("text", ""))
                is_op = "operator" in spk or "moderator" in spk
                if is_op and seen >= 1500 and _is_qa_start(txt):
                    body = lambda ts: " ".join(str(x.get("text", "")) for x in ts
                                               if "operator" not in str(x.get("speaker", "")).lower())
                    return body(turns[:i]), body(turns[i:])
                if not is_op:
                    seen += len(txt)
            text = " ".join(str(t.get("text", "")) for t in turns) or text
        except Exception:
            pass
    start = max(1500, int(len(text) * 0.15))      # Q&A never starts in the first 15%
    for mm in _QA_START.finditer(text):
        if mm.start() >= start and _is_qa_start(text[max(0, mm.start() - 100): mm.end() + 100]):
            cut = text.rfind(". ", 0, mm.start())   # back up to the start of that sentence
            cut = cut + 2 if cut > start - 200 else mm.start()
            return text[:cut], text[cut:]
    return text, ""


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


_TITLE_CEO = re.compile(r"(chief executive|\bCEO\b|founder|chairman and chief)", re.IGNORECASE)
_TITLE_CFO = re.compile(r"(chief financial|\bCFO\b|finance chief|treasurer)", re.IGNORECASE)
_ANALYST_INTRO = re.compile(
    r"(?:question|line)\s+(?:comes|is|will come|is coming)?\s*(?:from|of)\s+(?:the line of\s+)?"
    r"([A-Z][\w'.-]+(?:\s+[A-Z][\w'.-]+){0,3})", re.IGNORECASE)


def _last_name(name: str) -> str:
    toks = [t for t in re.split(r"[\s,\-]+", re.sub(r"\(.*?\)", "", name)) if t and t[0].isalpha()]
    return toks[-1].lower() if toks else ""


def call_segments(text: str, turns=None) -> list[tuple[str, frozenset]]:
    """
    Split a call into ordered text pieces tagged by who is speaking:
        prep      management prepared remarks
        mgmt_qa   management answers in Q&A
        analyst   analyst questions in Q&A
        qa        everything (non-operator) in Q&A
        mgmt      prep + mgmt_qa
        ceo / cfo when the speaker's title can be identified
    Without speaker turns, falls back to (prep, qa) only.
    """
    if turns is None or len(turns) <= 3:
        prep, qa = split_sections(text, None)
        out = [(prep, frozenset({"prep", "mgmt"}))]
        if qa:
            out.append((qa, frozenset({"qa"})))
        return out
    try:
        turns = [{"speaker": str(t.get("speaker", "")), "text": str(t.get("text", ""))} for t in list(turns)]
    except Exception:
        return call_segments(" ".join(map(str, turns)), None)
    is_op = lambda spk: ("operator" in spk.lower()) or ("moderator" in spk.lower())
    # locate Q&A start (same rule as split_sections)
    i_qa, seen = len(turns), 0
    for i, t in enumerate(turns):
        if is_op(t["speaker"]) and seen >= 1500 and _is_qa_start(t["text"]):
            i_qa = i
            break
        if not is_op(t["speaker"]):
            seen += len(t["text"])
    prep_turns, qa_turns = turns[:i_qa], turns[i_qa:]
    mgmt = {t["speaker"] for t in prep_turns if not is_op(t["speaker"])}
    # analysts: named by the operator, or asking questions while not in management
    op_text = " ".join(t["text"] for t in qa_turns if is_op(t["speaker"]))
    analyst_last = {_last_name(m.group(1)) for m in _ANALYST_INTRO.finditer(op_text)}
    analysts = set()
    for t in qa_turns:
        spk = t["speaker"]
        if is_op(spk) or spk in mgmt:
            continue
        if _last_name(spk) in analyst_last or "analyst" in spk.lower():
            analysts.add(spk)
    for t in qa_turns:                                   # unnamed non-mgmt speakers asking questions
        spk = t["speaker"]
        if not is_op(spk) and spk not in mgmt and spk not in analysts and "?" in t["text"]:
            analysts.add(spk)
    # titles: from the speaker string itself, else from the intro text near the last name
    intro = " ".join(t["text"] for t in prep_turns[:4])
    role = {}
    for spk in mgmt | {t["speaker"] for t in qa_turns if not is_op(t["speaker"]) and t["speaker"] not in analysts}:
        if _TITLE_CEO.search(spk):
            role[spk] = "ceo"; continue
        if _TITLE_CFO.search(spk):
            role[spk] = "cfo"; continue
        ln = _last_name(spk)
        if len(ln) < 2:
            continue
        for m in re.finditer(r"\b" + re.escape(ln) + r"\b", intro, re.IGNORECASE):
            ctx = intro[m.end(): m.end() + 90]
            mc, mf = _TITLE_CEO.search(ctx), _TITLE_CFO.search(ctx)
            if mc or mf:                                   # the title closest to the name wins
                role[spk] = "ceo" if (mc and (not mf or mc.start() < mf.start())) else "cfo"
                break
    out = []
    for t in prep_turns:
        if is_op(t["speaker"]):
            continue
        tags = {"prep", "mgmt"} | ({role[t["speaker"]]} if t["speaker"] in role else set())
        out.append((t["text"], frozenset(tags)))
    for t in qa_turns:
        spk = t["speaker"]
        if is_op(spk):
            continue
        if spk in analysts:
            tags = {"qa", "analyst"}
        else:
            tags = {"qa", "mgmt_qa", "mgmt"} | ({role[spk]} if spk in role else set())
        out.append((t["text"], frozenset(tags)))
    return out


SEGMENT_TAGS = ["prep", "qa", "mgmt", "mgmt_qa", "analyst", "ceo", "cfo"]
_COLNAME = {"mgmt_qa": "mgmtqa"}


def _aggregate(probs: np.ndarray, prefix: str) -> dict:
    prefix = _COLNAME.get(prefix, prefix)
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


def call_sentences(text, turns, cfg: Config, rng) -> tuple[list[str], list[frozenset]]:
    """Sentences of a call (in order) with speaker tags; optional random subsample."""
    sents, tags = [], []
    for piece, tg in call_segments(text, turns):
        for s in to_sentences(piece, cfg.min_sentence_words):
            sents.append(s); tags.append(tg)
    k = cfg.max_sentences_per_call
    if k and len(sents) > k:
        keep = np.sort(rng.choice(len(sents), k, replace=False))     # keeps original order
        sents = [sents[i] for i in keep]; tags = [tags[i] for i in keep]
    return sents, tags


def score_calls(calls: pd.DataFrame, cfg: Config,
                scorer: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
                cache_name: str = "sentiment.parquet", save_every: int = 25) -> pd.DataFrame:
    """
    Sentence-level scoring -> one row per call, overall and by speaker group
    (all / prep / qa / mgmt / mgmtqa / analyst / ceo / cfo). Cached in
    cache/<cache_name> and resumable (already scored call_ids are skipped).

    `scorer`: any callable list[str] -> (n,3) [pos,neg,neu] probabilities
    (FinBERT by default; see mha_sentiment.py / llm_sentiment.py for others).
    It is called once per contiguous speaker block, so chunk-based scorers
    never mix management and analyst text.
    """
    from tqdm.auto import tqdm
    path = os.path.join(cfg.cache_dir, cache_name)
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

    for _, r in tqdm(todo.iterrows(), total=len(todo), desc=f"scoring calls -> {cache_name}"):
        sents, tags = call_sentences(r["text"], r["turns"], cfg, rng)
        probs = np.zeros((len(sents), 3))
        # score contiguous blocks with the same primary role
        primary = ["analyst" if "analyst" in t else "mgmt_qa" if "mgmt_qa" in t else
                   "prep" if "prep" in t else "qa" for t in tags]
        i = 0
        while i < len(sents):
            j = i
            while j < len(sents) and primary[j] == primary[i]:
                j += 1
            probs[i:j] = scorer(sents[i:j])
            i = j
        row = {"call_id": r["call_id"]}
        row.update(_aggregate(probs, "all"))
        for tg in SEGMENT_TAGS:
            idx = [k for k, t in enumerate(tags) if tg in t]
            row.update(_aggregate(probs[idx], tg))
        rows.append(row)
        if len(rows) >= save_every:
            flush()
    flush()
    return done


# ---------------------------------------------------------------------------
# 3. Prices
# ---------------------------------------------------------------------------
def _download_ohlc(want, start, end, cfg: Config):
    import yfinance as yf
    closes, opens = [], []
    for i in range(0, len(want), 20):
        chunk = want[i:i + 20]
        d = yf.download(chunk, start=start, end=end, auto_adjust=True,
                        progress=False, group_by="column", threads=False)
        if isinstance(d.columns, pd.MultiIndex):
            closes.append(d["Close"]); opens.append(d["Open"])
        else:
            closes.append(d[["Close"]].rename(columns={"Close": chunk[0]}))
            opens.append(d[["Open"]].rename(columns={"Open": chunk[0]}))
    out = []
    for frames in (closes, opens):
        x = pd.concat(frames, axis=1)
        x = x.loc[:, ~x.columns.duplicated()].sort_index()
        x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
        out.append(x)
    return out


def download_prices(tickers: Sequence[str], start, end, cfg: Config, retries: int = 2):
    """
    Adjusted daily closes AND opens (wide DataFrames, index = trading days).
    Cached in cache/prices.parquet and cache/opens.parquet.
    Returns (closes, opens).  Failed tickers are retried (yfinance's
    "database is locked" error is transient).
    """
    pc, po = os.path.join(cfg.cache_dir, "prices.parquet"), os.path.join(cfg.cache_dir, "opens.parquet")
    want = sorted(set(tickers) | {cfg.benchmark})
    if os.path.exists(pc) and os.path.exists(po):
        px, op = pd.read_parquet(pc), pd.read_parquet(po)
        if set(want) <= set(px.columns):
            return px[want], op[want]
    px, op = _download_ohlc(want, start, end, cfg)
    for _ in range(retries):
        bad = [t for t in want if t not in px.columns or px[t].notna().sum() < 100]
        if not bad:
            break
        import time; time.sleep(3)
        c2, o2 = _download_ohlc(bad, start, end, cfg)
        for t in bad:
            if t in c2.columns and c2[t].notna().sum() >= 100:
                px[t], op[t] = c2[t], o2[t]
    missing = [t for t in want if t not in px.columns or px[t].notna().sum() < 100]
    if missing:
        print("No / too little price data (dropped):", missing)
    keep = [t for t in want if t not in missing]
    px, op = px[keep], op.reindex(columns=keep)
    px.to_parquet(pc); op.to_parquet(po)
    return px, op


# ---------------------------------------------------------------------------
# 4. Event alignment, abnormal returns, targets, controls
# ---------------------------------------------------------------------------
def build_events(calls: pd.DataFrame, px: pd.DataFrame, cfg: Config,
                 opens: Optional[pd.DataFrame] = None) -> pd.DataFrame:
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
        gap_ar    = abnormal overnight return close(r-1) -> open(r)
                    (mostly the reaction to the EPS press release)
        car_open5 = abnormal return open(r) -> close(r+4)        [needs opens]
                    only for calls held *before* the open of r (pre-market / after-hours);
                    measures what the call adds beyond the press-release jump,
                    and is tradable at the open.
    Controls (known at close of r-1):
        mom_20  abnormal return over [r-20, r-1]
        vol_60  daily return volatility over [r-60, r-1]
        mkt_20  benchmark return over [r-20, r-1]
    """
    H = cfg.horizon
    lr = np.log(px).diff()
    C = px.values
    use_open = opens is not None
    if use_open:
        O = opens.reindex(index=px.index, columns=px.columns).values
        col = {t: j for j, t in enumerate(px.columns)}
        jm = col[cfg.benchmark]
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
        gap_ar = car_open5 = np.nan
        if use_open and timing in ("pre", "post"):
            j = col[t]
            o_s, o_m = O[i_r, j], O[i_r, jm]
            if o_s > 0 and o_m > 0 and not np.isnan(o_s + o_m):
                gap_ar = (np.log(o_s / C[i_r - 1, j]) - beta * np.log(o_m / C[i_r - 1, jm]))
                car_open5 = (np.log(C[i_r + H - 1, j] / o_s) - beta * np.log(C[i_r + H - 1, jm] / o_m))
        out.append({
            "call_id": c["call_id"], "ticker": t, "call_dt": c["call_dt"],
            "timing": c["timing"], "reaction_day": pd.Timestamp(days[i_r]),
            "beta": beta,
            "car_5d": np.nansum(seg(0, H - 1)),
            "car_drift": np.nansum(seg(1, H)),
            "car_react": ar[i_r],
            "gap_ar": gap_ar,
            "car_open5": car_open5,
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
        sp = surprise.copy()
        # same datetime resolution on both sides (parquet files written by different
        # pandas versions can come back as datetime64[us] vs datetime64[ns])
        sp["earn_date"] = pd.to_datetime(sp["earn_date"]).astype("datetime64[ns]")
        df["call_dt"] = pd.to_datetime(df["call_dt"]).astype("datetime64[ns]")
        sp = sp.sort_values("earn_date")
        df = pd.merge_asof(df.sort_values("call_dt"), sp.rename(columns={"earn_date": "call_dt_s"}),
                           left_on="call_dt", right_on="call_dt_s", by="ticker",
                           direction="nearest", tolerance=pd.Timedelta(days=3))
        df["eps_surprise"] = df["eps_surprise"].clip(-1, 1)
        df = df.drop(columns=["call_dt_s"])
    for tcol in [c for c in ["car_5d", "car_drift", "car_react", "ret_5d", "gap_ar", "car_open5"]
                 if c in df.columns and df[c].notna().any()]:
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


def _ols(d: pd.DataFrame, target: str, controls: list[str], sent_vars: list[str],
         time_fe=True, firm_fe=False, two_way=False):
    """OLS on z-scored regressors; firm-clustered (or firm x quarter two-way) SEs."""
    import statsmodels.formula.api as smf
    d = d.copy()
    for v in controls + sent_vars:
        d[v + "_z"] = _z(d[v])
    rhs = " + ".join([c + "_z" for c in controls + sent_vars]) or "1"
    rhs += (" + C(yq)" if time_fe else "") + (" + C(ticker)" if firm_fe else "")
    g1 = d["ticker"].astype("category").cat.codes.values
    groups = np.column_stack([g1, d["yq"].astype("category").cat.codes.values]) if two_way else g1
    return smf.ols(f"{target} ~ {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": groups})


DEFAULT_SPECS = {
    "tone (all)": ["all_tone"],
    "tone change vs prev call": ["d_tone"],
    "tone vs firm history": ["tone_vs_hist"],
    "prepared + Q&A": ["prep_tone", "qa_tone"],
    "net polar share": ["all_net"],
}
SPEAKER_SPECS = {
    "management, prepared": ["prep_tone"],
    "management, Q&A answers": ["mgmtqa_tone"],
    "analyst questions": ["analyst_tone"],
    "CEO": ["ceo_tone"],
    "CFO": ["cfo_tone"],
    "management + analysts jointly": ["mgmt_tone", "analyst_tone"],
}


def insample_tests(df: pd.DataFrame, target: str, controls: list[str], cfg: Config,
                   sent_specs: Optional[dict] = None, firm_fe: bool = False,
                   two_way: bool = False) -> pd.DataFrame:
    """
    Nested OLS, each spec on its own complete-case sample:
        M0:   target ~ controls (+ year-quarter FE)
        M_k:  M0 + sentiment spec k
    Sentiment variables are z-scored, so coefficients = return per 1 SD of sentiment.
    Specs whose columns are missing/empty are skipped.
    """
    sent_specs = sent_specs or DEFAULT_SPECS
    kw = dict(time_fe=cfg.time_fe, firm_fe=firm_fe, two_way=two_way)
    d0 = df.dropna(subset=[target] + controls)
    m0 = _ols(d0, target, controls, [], **kw)
    rows = [{"spec": "baseline (controls only)", "n": int(m0.nobs), "adj_r2": m0.rsquared_adj,
             "r2": m0.rsquared}]
    for name, vs in sent_specs.items():
        if any(v not in df.columns for v in vs):
            continue
        d = df.dropna(subset=[target] + controls + vs)
        if len(d) < 50 or any(d[v].std() == 0 for v in vs):
            continue
        b0 = _ols(d, target, controls, [], **kw)
        m1 = _ols(d, target, controls, vs, **kw)
        wald = m1.wald_test(" , ".join(f"{v}_z = 0" for v in vs), scalar=True)
        row = {"spec": name, "n": int(m1.nobs), "adj_r2": m1.rsquared_adj, "r2": m1.rsquared,
               "delta_r2": m1.rsquared - b0.rsquared, "joint_p": float(np.squeeze(wald.pvalue))}
        for v in vs:
            row[f"{v}: coef(%/1SD)"] = 100 * m1.params[v + "_z"]
            row[f"{v}: t"] = m1.tvalues[v + "_z"]
            row[f"{v}: p"] = m1.pvalues[v + "_z"]
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_table(df: pd.DataFrame, target: str, controls: list[str], sent_col: str,
                     cfg: Config, extra_control: Optional[str] = "eps_surprise") -> pd.DataFrame:
    """Coefficient on one sentiment variable under increasingly strict specifications."""
    has_x = extra_control and extra_control in df.columns and df[extra_control].notna().mean() > 0.6
    specs = [
        ("baseline: quarter FE, firm-clustered", controls, dict(firm_fe=False, two_way=False)),
        ("+ firm fixed effects", controls, dict(firm_fe=True, two_way=False)),
        ("two-way clustered (firm x quarter)", controls, dict(firm_fe=False, two_way=True)),
    ]
    if has_x:
        specs += [(f"+ {extra_control}", controls + [extra_control], dict(firm_fe=False, two_way=False)),
                  (f"+ {extra_control} + firm FE + two-way", controls + [extra_control],
                   dict(firm_fe=True, two_way=True))]
    rows = []
    for name, ctr, kw in specs:
        d = df.dropna(subset=[target, sent_col] + ctr)
        m = _ols(d, target, ctr, [sent_col], time_fe=cfg.time_fe, **kw)
        rows.append({"specification": name, "n": int(m.nobs),
                     "coef (%/1SD)": 100 * m.params[sent_col + "_z"],
                     "t": m.tvalues[sent_col + "_z"], "p": m.pvalues[sent_col + "_z"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Walk-forward out-of-sample
# ---------------------------------------------------------------------------
def _wf_predictions(df, target, base_feats, sent_feats, first_test_year, sent_override=None):
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    years = sorted(df["year"].unique())
    preds = []
    X_sent = df[sent_feats].values if sent_override is None else sent_override
    Xb_all = df[base_feats].values if base_feats else np.zeros((len(df), 0))
    Xs_all = np.hstack([Xb_all, X_sent])
    Xo_all = np.asarray(X_sent, dtype=float)
    y_all = df[target].values
    yr = df["year"].values
    for Y in [y for y in years if y >= first_test_year]:
        tr, te = yr < Y, yr == Y
        if tr.sum() < 100 or te.sum() == 0:
            continue
        ytr = y_all[tr]
        p = {"idx": np.where(te)[0], "mean": np.full(te.sum(), ytr.mean()),
             "const_prob": np.full(te.sum(), (ytr > 0).mean())}
        for tag, X in (("base", Xb_all), ("sent", Xs_all), ("sonly", Xo_all)):
            if X.shape[1] == 0:
                p[f"{tag}_reg"] = np.full(te.sum(), ytr.mean())
                p[f"{tag}_prob"] = np.full(te.sum(), (ytr > 0).mean())
                continue
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(X[tr], ytr)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(X[tr], ytr > 0)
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
    r = {"const_acc": ((P["const_prob"].values > 0.5) == up).mean()}
    for tag in ("base", "sent", "sonly"):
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
    Models (Ridge for returns, L2-logistic for direction):
        const = historical mean / majority class
        base  = price controls
        sent  = controls + sentiment          (the test: sent vs base)
        sonly = sentiment alone               (diagnostic)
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
def summarize(panel, insample, oos, perm, spreads, cfg: Config, target_main="car_5d",
              robust: Optional[pd.DataFrame] = None, model_name: str = "FinBERT",
              write: bool = True) -> str:
    o, pm = oos[target_main], perm.get(target_main, {})
    ins = insample[target_main].set_index("spec").loc["tone (all)"]
    sig_in = ins["joint_p"] < 0.05
    sig_oos = pm.get("perm_p_lift_acc", 1) < 0.05     # primary, pre-specified OOS test
    n_calls, n_firms = len(panel), panel["ticker"].nunique()
    yrs = f"{panel.year.min()}-{panel.year.max()}"
    lines = [
        f"# Results summary ({model_name})", "",
        f"Sample: {n_calls} earnings calls, {n_firms} firms, {yrs}. Benchmark {cfg.benchmark}.", "",
        f"## Target: {target_main}",
        f"In-sample: 1 SD higher tone -> {ins['all_tone: coef(%/1SD)']:+.2f}% 5-day CAR "
        f"(t={ins['all_tone: t']:.2f}, p={ins['all_tone: p']:.3f}); "
        f"incremental R^2 = {100 * ins['delta_r2']:.2f} pp over controls.",
    ]
    if robust is not None and len(robust):
        r = robust.iloc[-1]
        lines.append(f"Strictest specification ({r['specification']}): {r['coef (%/1SD)']:+.2f}% "
                     f"(t={r['t']:.2f}, p={r['p']:.3f}, n={int(r['n'])}).")
    lines.append(
        f"Out-of-sample ({o['test_years']}, n={o['n_oos']}): direction accuracy const {100 * o['const_acc']:.1f}% | "
        f"controls {100 * o['base_acc']:.1f}% | controls+sentiment {100 * o['sent_acc']:.1f}% "
        f"(lift {100 * o['lift_acc']:+.1f} pp, 95% CI [{100 * o['lift_acc_ci95'][0]:+.1f}, {100 * o['lift_acc_ci95'][1]:+.1f}], "
        f"permutation p={pm.get('perm_p_lift_acc', float('nan')):.3f}); "
        f"IC {o['base_ic']:+.3f} -> {o['sent_ic']:+.3f} (permutation p={pm.get('perm_p_lift_ic', float('nan')):.3f}); "
        f"R2_oos {100 * o['base_r2_oos']:.2f}% -> {100 * o['sent_r2_oos']:.2f}% (Clark-West p={o['cw_p']:.3f}).")
    for tgt, label in (("car_open5", "Open-to-close after the press-release gap (car_open5)"),
                       ("car_drift", "Post-reaction drift (car_drift, days +1..+5)")):
        if tgt in oos and tgt in insample:
            od, pd_ = oos[tgt], perm.get(tgt, {})
            it = insample[tgt].set_index("spec")
            if "tone (all)" in it.index:
                ii = it.loc["tone (all)"]
                lines += ["", f"## {label}",
                          f"In-sample {ii['all_tone: coef(%/1SD)']:+.2f}%/1SD (t={ii['all_tone: t']:.2f}); "
                          f"OOS accuracy lift {100 * od['lift_acc']:+.1f} pp (perm p={pd_.get('perm_p_lift_acc', float('nan')):.3f}); "
                          f"High-minus-Low spread {spreads.get(tgt, {}).get('hml_mean_pct', float('nan')):+.2f}% "
                          f"(t={spreads.get(tgt, {}).get('t', float('nan')):.2f})."]
    lines += ["", "## Resume sentence (numbers filled in; pick and edit)"]
    if sig_oos:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls; adding {model_name} sentiment to price-based controls lifted out-of-sample directional accuracy "
            f"from {100 * o['base_acc']:.0f}% to {100 * o['sent_acc']:.0f}% (permutation p={pm.get('perm_p_lift_acc', float('nan')):.2f}).")
    elif sig_in:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls; a 1-SD rise in {model_name} tone added {ins['all_tone: coef(%/1SD)']:+.1f}% CAR "
            f"(t={ins['all_tone: t']:.1f}) beyond price momentum and EPS surprise, but walk-forward and permutation tests "
            f"showed no out-of-sample directional edge.")
    else:
        lines.append(
            f"Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across "
            f"{n_calls:,} calls with walk-forward and permutation tests; found no significant lift over price-based "
            f"controls, suggesting call tone is largely priced in.")
    txt = "\n".join(lines)
    if write:
        fn = "summary.md" if model_name == "FinBERT" else f"summary_{re.sub(r'[^A-Za-z0-9]+', '_', model_name)}.md"
        with open(os.path.join(cfg.out_dir, fn), "w") as f:
            f.write(txt)
    return txt


# ---------------------------------------------------------------------------
# 12. One-call test battery (used to compare sentiment models on identical tests)
# ---------------------------------------------------------------------------
def test_battery(events: pd.DataFrame, sent: pd.DataFrame, cfg: Config, controls: list[str],
                 surprise: Optional[pd.DataFrame] = None, label: str = "FinBERT",
                 targets: Sequence[str] = ("car_5d", "car_open5", "car_drift"),
                 sent_feats: Sequence[str] = ("all_tone",), n_permutations: Optional[int] = None,
                 verbose: bool = True) -> dict:
    """Panel -> in-sample, robustness, speaker split, walk-forward, permutation, sorts, summary row."""
    n_perm0 = cfg.n_permutations
    if n_permutations is not None:
        cfg.n_permutations = n_permutations
    try:
        panel = make_panel(events, sent, cfg, surprise)
        sent_feats = list(sent_feats)
        targets = [t for t in targets if t in panel.columns and panel[t].notna().sum() > 200]
        R = {"label": label, "panel": panel, "insample": {}, "oos": {}, "perm": {}}
        for t in targets:
            R["insample"][t] = insample_tests(panel, t, controls, cfg)
            R["oos"][t], _ = walk_forward(panel, t, controls, sent_feats, cfg)
            R["perm"][t] = permutation_test(panel, t, controls, sent_feats, cfg, R["oos"][t])
        R["robust"] = robustness_table(panel, "car_5d", controls, "all_tone", cfg)
        R["speaker"] = insample_tests(panel, "car_5d", controls, cfg, sent_specs=SPEAKER_SPECS)
        R["sort_table"], R["spreads"], R["sorted"] = portfolio_sort(panel, "all_tone", targets, 3)
        R["summary"] = summarize(panel, R["insample"], R["oos"], R["perm"], R["spreads"], cfg,
                                 robust=R["robust"], model_name=label)
        ins = R["insample"]["car_5d"].set_index("spec").loc["tone (all)"]
        o, pm, rb = R["oos"]["car_5d"], R["perm"]["car_5d"], R["robust"].iloc[-1]
        row = {"model": label, "n_calls": len(panel),
               "coef_car5d": ins["all_tone: coef(%/1SD)"], "t_car5d": ins["all_tone: t"],
               "coef_strict": rb["coef (%/1SD)"], "t_strict": rb["t"],
               "oos_acc_base": o["base_acc"], "oos_acc_sent": o["sent_acc"],
               "perm_p_acc": pm["perm_p_lift_acc"], "ic_lift": o["lift_ic"], "perm_p_ic": pm["perm_p_lift_ic"]}
        for t in ("car_open5", "car_drift"):
            if t in R["insample"]:
                it = R["insample"][t].set_index("spec")
                if "tone (all)" in it.index:
                    row[f"coef_{t}"] = it.loc["tone (all)", "all_tone: coef(%/1SD)"]
                    row[f"t_{t}"] = it.loc["tone (all)", "all_tone: t"]
        R["row"] = row
        if verbose:
            print(R["summary"])
        return R
    finally:
        cfg.n_permutations = n_perm0
