# Earnings-Call Sentiment and Short-Horizon Stock Returns

**Question.** Does the tone of a quarterly earnings call carry information about the stock's
5-day abnormal return *beyond* price momentum, volatility, market moves and the EPS surprise,
and can it be used to predict returns out of sample?

## Key findings

1. **Tone is informative, and the result replicates on firms never used to build the method.**
   On 90 held-out S&P 500 firms, a 1-SD more positive call tone goes with **+1.07% 5-day abnormal
   return** after controlling for momentum, volatility, market return and EPS surprise, with firm
   fixed effects and firm x quarter clustered errors (**t = 7.25**, 4,356 calls).
2. **The call-over-call change in tone is the strongest signal** (t = 8.89 on the new firms), and it is
   the only measure that still predicts the open-to-close return *after* the press-release gap
   (t = 3.12). Among speakers, **analyst questions** carry more information than management's
   prepared remarks or answers.
3. **Out-of-sample gains are consistent but modest.** Adding tone to price controls raises walk-forward
   directional accuracy by about 2 pp (2014-2023) and 4 pp on an untouched 2024-25 holdout; the
   95% intervals just include zero.
4. **More model complexity did not add information.** FinBERT and the own attention model give similar
   evidence on the large sample; an end-to-end return-supervised attention model, and pre-training the
   sentiment model on 15x more labelled sentences, did not beat the simple two-stage approach. The
   bottleneck is the signal, not the classifier.

## Data

| Data | Source |
|---|---|
| Earnings-call transcripts with call time and speaker turns | HuggingFace `kurry/sp500_earnings_transcripts` |
| Daily adjusted close and open prices, benchmark ETF | yfinance (QQQ for the internet sample, SPY for the large sample) |
| EPS surprise | yfinance earnings dates |
| Labelled financial news, 400 full articles, positive / negative | Nath et al., *On Quantifying Sentiments of Financial News* (Kaggle `aravsood7/sentiment-analysis-labelled-financial-news-data`) |
| Labelled financial sentences (pre-training experiment) | Financial PhraseBank (`DATA/labelled-news/`), Twitter Financial News Sentiment |

Two samples:
* **Development sample**: 16 internet firms from `DATA/Data Collection/internet_companies.csv` that are in the
  transcript dataset (778 calls, 2010-2025).
* **Large sample**: the same firms plus 90 randomly drawn S&P 500 firms with at least 40 calls each
  (96 firms after price filters, 5,343 calls). The 90 new firms are an independent replication sample.

## Pipeline

```
transcripts
  -> split by speaker: management prepared remarks / management answers / analyst questions / CEO / CFO
  -> sentence-level sentiment (FinBERT | own MHA model), aggregated per call and per speaker group
  -> event alignment: reaction day = same day (pre-market call) or next day (after-hours call)
  -> market-model abnormal returns (beta from days [-130, -10])
  -> targets:  car_5d     reaction day + 4 days (incl. the announcement jump)
               car_open5  open of reaction day -> close of day +4 (after the press-release gap; tradable at the open)
               car_drift  days +1..+5 (post-call drift)
  -> controls known before the call: 20-day momentum, 60-day volatility, 20-day market return, EPS surprise
  -> tests
```

**Tests**
* In-sample OLS with z-scored sentiment (coefficient = % return per 1 SD of tone), firm-clustered SEs,
  year-quarter fixed effects; robustness: firm fixed effects, firm x quarter two-way clustering, EPS surprise.
* Out-of-sample expanding-window walk-forward (train on earlier years only): constant vs price controls vs
  controls + sentiment; Ridge for returns, L2-logistic for direction; accuracy, AUC, rank IC, R²_oos.
* Significance: within-year permutation test, Clark-West, McNemar, quarter-clustered bootstrap CIs.
* Label-shuffle placebo for the neural models; a 2024-25 holdout opened once, after all model choices.

No look-ahead: the base price is the close before the call, controls use only earlier data, and every
out-of-sample model is trained on earlier years only.

## Models

**Own sentiment model (`mha_sentiment.py`).** Article -> sentences -> frozen Qwen3-Embedding-0.6B ->
MLP projection -> self-attention (multi-head attention written from scratch, padding-masked) ->
attention pooling with a learned query (+ mean-pooling skip) -> positive / negative. Calls are scored
in 8-sentence windows; the attention weights show which sentences drive a prediction.

**Return-supervised attention model (`return_model.py`).** Same encoder plus a learned speaker-role
embedding and the pre-call controls, trained directly on the sign of the 5-day abnormal return, from
scratch or initialised from the sentiment model; strict walk-forward (train on years <= Y-2,
early-stop on Y-1, test on Y).

## Results

### 1. Sentiment classifier on labelled news (Nath et al. dataset, full articles)

Test accuracy, mean ± SD over 5 random 60/20/20 splits:

| Model | Test accuracy |
|---|---|
| Paper: SENTInews (custom tokenizer + Keras embeddings + BiLSTM) | 55% (single trial) |
| Paper: best full-text model (TF-IDF + Bagging) | 73% |
| FinBERT, zero-shot | 76.5% |
| **Own MHA on Qwen3 embeddings** | **78.0% ± 2.9%** |
| Logistic regression on mean Qwen3 embedding | 79.0% |
| BiLSTM on the same Qwen3 embeddings | 81.8% |

The gain over the paper comes mainly from the LLM sentence embeddings: classifiers on top of the same
embeddings perform within sampling noise of each other (about 80 test articles per split).

### 2. Development sample: 16 internet firms, 778 calls (benchmark QQQ)

| | FinBERT | Own MHA |
|---|---|---|
| In-sample, `car_5d`, % per 1 SD of tone | +1.17 (t = 3.01) | **+2.12 (t = 6.07)** |
| Strictest spec (+ EPS surprise, firm FE, two-way clustered) | +1.80 (t = 4.51) | **+2.37 (t = 4.90)** |
| Walk-forward accuracy, controls 47.8% -> controls + tone | 50.7% (perm. p = 0.04) | **52.6% (perm. p = 0.006)** |
| Out-of-sample rank IC, controls -0.065 -> controls + tone | +0.016 | **+0.146** |
| `car_open5` / `car_drift`, in-sample t | 0.83 / 0.19 | 1.55 / 0.59 |

### 3. Replication on 90 held-out firms (large sample, benchmark SPY)

In-sample t-statistics on the **new firms only**:

| Sentiment measure | `car_5d` | `car_open5` | `car_drift` |
|---|---|---|---|
| Own MHA tone | 5.49 | 1.12 | 0.24 |
| FinBERT tone | 5.55 | 0.91 | 0.10 |
| **Change in MHA tone vs previous call** | **8.89** | **3.12** | 2.04 |
| Analyst questions (MHA) | 6.74 | 0.76 | -0.02 |
| Management answers (MHA) | 4.72 | 0.23 | 0.55 |
| Management prepared remarks (MHA) | 4.20 | 1.08 | 0.31 |

Robustness of the MHA tone coefficient on the new firms (`car_5d`, % per 1 SD):

| Specification | n | Coefficient | t |
|---|---|---|---|
| Quarter FE, firm-clustered | 4,565 | +0.68 | 5.50 |
| + firm fixed effects | 4,565 | +1.17 | 8.12 |
| Two-way clustered (firm x quarter) | 4,565 | +0.68 | 5.41 |
| + EPS surprise | 4,356 | +0.64 | 5.49 |
| **+ EPS surprise + firm FE + two-way clustered** | 4,356 | **+1.07** | **7.25** |

The larger coefficient with firm fixed effects means what matters is a firm sounding more positive
than it usually does. Effects are smaller per SD than in the internet sample, consistent with lower
volatility outside tech.

### 4. Out-of-sample prediction and the final holdout (new firms)

Walk-forward directional accuracy for `car_5d`; the model was fixed before the holdout was opened.

| Sample | Controls | Controls + MHA tone | Gain, 95% CI |
|---|---|---|---|
| Development, 2014-2023 (3,083 calls) | 53.3% | 55.0% | [-0.2, +3.4] pp |
| **Holdout, 2024-25 (428 calls)** | 52.3% | 56.5% | [-0.7, +7.9] pp |
| Holdout, 2024-25, all firms (516 calls) | 53.7% | 56.0% | [-1.1, +5.7] pp |

The gain has the same sign in every period but is not significant at 5% on its own. Since `car_5d`
includes the reaction to the call, this measures information content rather than a tradable strategy.

### 5. Experiments that did not improve on the two-stage approach

| Experiment | Result |
|---|---|
| End-to-end return-supervised attention model (5,343 calls, best of scratch / sentiment-initialised) | New firms: 55.2% accuracy, IC 0.149 vs 55.2%, IC 0.189 for controls + MHA tone (difference CI [-1.9, +1.9] pp). Label-shuffle placebo: 49.0%. Pooling attention on analyst questions: 1.08x their sentence share. |
| Pre-training the sentiment MHA on 6,094 labelled sentences, then fine-tuning on the articles | News accuracy 78.8% ± 5.7% vs 78.0% ± 2.7% (same splits); on calls (new firms, <= 2023) in-sample t 5.87 vs 5.77, OOS accuracy 55.0% vs 55.0%. It scored higher on the 2024-25 holdout (57.9%), but it was not the pre-selected model, so this is treated as exploratory. |

## Files

| File | What it does |
|---|---|
| `marginal_sentiment_test.ipynb` | Development-sample study with FinBERT: data, events, all tests, speaker split, robustness |
| `mha_sentiment_training.ipynb` | Trains and evaluates the MHA model (+ baselines, ablation), saves `models/mha_*.pt` |
| `model_comparison.ipynb` | Scores the calls with FinBERT and MHA (optionally an LLM) and runs the same test battery |
| `return_model_large.ipynb` | Large sample: replication on new firms, return-supervised model, attention by speaker (GPU recommended) |
| `mha_pretraining.ipynb` | Two-stage training (sentences -> articles), re-scores calls, development / holdout comparison |
| `return_model.ipynb` | Return-supervised model on the 16-firm sample (superseded by the large-sample version) |
| `ec_pipeline.py` | Data loading, speaker segmentation, scoring, event study, all statistical tests |
| `mha_sentiment.py` | Embeddings, MHA / BiLSTM models, training, evaluation, call scorer |
| `return_model.py` | Call-embedding cache, return-supervised model, GPU-resident training, walk-forward, placebo |
| `pretrain_sentiment.py` | Sentence corpora, stage-1 pre-training, two-stage evaluation |
| `llm_sentiment.py` | Zero-shot LLM scorer (next-token probabilities); implemented, not part of the reported results |
| `smoke_test.py` | End-to-end test on synthetic data with a planted effect (no internet needed) |
| `outputs/`, `outputs_large/` | Result tables (csv), summaries (md) and figures |
| `archive/` | Earlier exploratory notebooks |

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py                          # ~30 s, should print SMOKE TEST PASSED
```
Then run, in order: `marginal_sentiment_test.ipynb` -> `mha_sentiment_training.ipynb` -> `model_comparison.ipynb`
-> `return_model_large.ipynb` -> `mha_pretraining.ipynb`. Intermediate results are cached in `cache/` and
`cache_large/`, so interrupted runs resume. Encoding ~5,000 calls is much faster on a GPU (e.g. Colab T4).

## Limitations

* S&P 500 constituents in the transcript dataset only; delisted firms (e.g. TWTR, LNKD) drop out, so
  results may not generalise to small caps.
* EPS surprise comes from yfinance and its coverage varies.
* Speaker roles are identified heuristically from operator introductions and the IR opening remarks.
* The sentiment model is trained on news articles, not earnings calls (domain shift).
* Several sentiment measures, targets and samples were tested; the change-in-tone result for
  open-to-close returns was found during the analysis rather than specified in advance.
