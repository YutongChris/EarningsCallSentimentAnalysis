# Earnings-Call Sentiment and Short-Horizon Stock Returns

**Question.** Does the tone of a quarterly earnings call carry information about the stock's
5-day abnormal return *beyond* price momentum, volatility, market moves and the EPS surprise,
and can it be used to predict returns out of sample?

The project compares three generations of sentiment models on exactly the same tests:

| Generation | Model | Scoring |
|---|---|---|
| Finance-specific transformer | FinBERT (`ProsusAI/finbert`) | sentence by sentence |
| Own model | frozen Qwen3-Embedding + from-scratch Multi-Head Attention classifier | 8-sentence windows |
| Open LLM, zero-shot | Qwen3 (1.7B by default) | next-token probabilities of *positive / negative / neutral* on 8-sentence chunks |

## Pipeline

```
transcripts (S&P 500 earnings calls, HuggingFace kurry/sp500_earnings_transcripts, with call times)
  -> split by speaker: management prepared remarks / management answers / analyst questions / CEO / CFO
  -> sentence-level sentiment (FinBERT | MHA | LLM), aggregated per call and per speaker group
  -> event alignment: reaction day = same day (pre-market call) or next day (after-hours call)
  -> market-model abnormal returns vs QQQ (beta from [-130, -10] days)
  -> targets:  car_5d     reaction day + 4 days (incl. the announcement jump)
               car_open5  open of reaction day -> close of day +4 (what the call adds after the
                          press-release gap; tradable at the open)
               car_drift  days +1..+5 (post-call drift)
  -> controls known before the call: 20-day momentum, 60-day volatility, 20-day market return,
     EPS surprise
  -> tests
```

**Tests**
* In-sample OLS, sentiment z-scored (coefficient = % return per 1 SD of tone), firm-clustered SEs,
  year-quarter fixed effects; robustness: firm fixed effects, firm x quarter two-way clustering, EPS surprise.
* Out-of-sample expanding-window walk-forward (train on all earlier years, predict the next year):
  constant vs price controls vs controls + sentiment; Ridge for returns, L2-logistic for direction;
  accuracy, AUC, IC, R²_oos.
* Significance: within-year permutation test (primary, pre-specified), Clark-West, McNemar,
  quarter-clustered bootstrap CIs.
* Tercile sorts and CAR paths from day -5 to +10.

No look-ahead: controls use data up to the close before the reaction day; models are trained only on earlier years.

## Own sentiment model (`mha_sentiment.py`)

Article -> sentences -> frozen Qwen3-Embedding -> MLP projection -> self-attention (multi-head
attention written from scratch, padding-masked) -> attention pooling with a learned query
(+ mean-pooling skip) -> positive / negative. Trained on a labelled financial-news dataset
(Kaggle `aravsood7/sentiment-analysis-labelled-financial-news-data`) and evaluated on held-out
test sets over 5 random splits against a BiLSTM, a mean-embedding logistic regression and
zero-shot FinBERT, with an ablation of each architectural choice. The attention weights show
which sentences drive each prediction.

## Return-supervised attention model (`return_model.py`)

A second attention model is trained directly on the market outcome instead of on sentiment labels:
call sentences (frozen Qwen3-Embedding) + a learned **speaker-role embedding** (analyst / CEO / CFO /
management answer / prepared remarks) -> self-attention -> attention pooling -> + pre-call controls ->
P(5-day abnormal return > 0). It is trained from scratch and also initialised from the sentiment model
(transfer learning), with a strict walk-forward (train on years <= Y-2, early-stop on Y-1, test on Y),
and compared on the same out-of-sample calls with linear baselines (controls, + FinBERT tone,
+ sentiment-MHA tone, mean-embedding PCA). A label-shuffle placebo checks for leakage, and the
pooling attention is aggregated by speaker role to show which speakers the model relies on.

## Out-of-sample replication on new firms (`return_model_large.ipynb`)

The original 16 internet firms were used to develop the method. To guard against overfitting the
research design to them, ~90 additional S&P 500 firms (random draw, at least 40 calls each) are added
as an independent sample: all in-sample tests are re-estimated on the new firms alone (benchmark SPY),
and the return model is trained on all firms with the same time-based walk-forward but evaluated
separately on the new firms. Each call's sentences are encoded once and shared by the return model,
the sentiment-MHA scorer and FinBERT.

## Files

| File | What it does |
|---|---|
| `marginal_sentiment_test.ipynb` | Main study with FinBERT: data, events, all tests, speaker split, robustness, summary |
| `mha_sentiment_training.ipynb` | Trains and evaluates the MHA model (+ baselines, ablation), saves `models/mha_*.pt` |
| `model_comparison.ipynb` | Scores the calls with FinBERT, MHA and the LLM; runs the same test battery for each |
| `return_model.ipynb` | Return-supervised attention model: walk-forward vs baselines, placebo, attention by speaker |
| `mha_pretraining.ipynb` | Two-stage training of the sentiment MHA (labelled sentences -> articles), same test splits; re-scores calls; dev/holdout comparison |
| `return_model_large.ipynb` | ~100 firms / ~5,000 calls: replication on never-seen firms + return model at scale (Colab-ready) |
| `ec_pipeline.py` | Data loading, speaker segmentation, scoring, event study, all statistical tests |
| `mha_sentiment.py` | Embeddings, MHA / BiLSTM models, training, evaluation, call scorer |
| `llm_sentiment.py` | Zero-shot LLM scorer |
| `pretrain_sentiment.py` | Sentence corpora (PhraseBank, Twitter Financial News, FiQA), stage-1 pre-training, two-stage evaluation |
| `return_model.py` | Call embeddings cache, return-supervised attention model, walk-forward, placebo, interpretability |
| `smoke_test.py` | End-to-end test on synthetic data with a planted effect (no internet needed) |
| `archive/` | Earlier exploratory notebooks |

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py                          # ~30 s, should print SMOKE TEST PASSED
```
Then run, in order: `marginal_sentiment_test.ipynb` -> `mha_sentiment_training.ipynb` -> `model_comparison.ipynb`
-> `return_model.ipynb` -> `return_model_large.ipynb` (GPU recommended).
All intermediate results are cached in `cache/`; results are written to `outputs/`
(`summary*.md`, `model_comparison.csv`, `robustness_car_5d.csv`, `speaker_*.csv`, figures).
A GPU (e.g. Colab T4) makes the FinBERT and LLM scoring much faster; larger embedding / LLM
models (Qwen3-Embedding-4B/8B, Qwen3-4B/8B) are a one-line change.

## Results

See `outputs/summary.md` (FinBERT), `outputs/model_comparison.csv` and `outputs/mha_summary_*.md`.

## Limitations

* Universe: S&P 500 internet/software names available in the transcript dataset (delisted firms
  such as TWTR and LNKD drop out); results may not generalise to small caps.
* EPS surprise comes from yfinance and its coverage varies.
* Speaker roles are identified heuristically from operator introductions and the IR opening remarks.
* The MHA model is trained on news articles, not on earnings calls (domain shift).
