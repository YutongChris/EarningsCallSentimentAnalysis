"""
Smoke test: runs the whole pipeline on SYNTHETIC data (no internet, no GPU).
A known sentiment effect is planted in the returns, so the tests should detect it.
    python smoke_test.py
"""
import os, shutil, tempfile
import numpy as np, pandas as pd
import ec_pipeline as ep

rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()
cfg = ep.Config(out_dir=os.path.join(tmp, "out"), cache_dir=os.path.join(tmp, "cache"),
                transcripts_path=os.path.join(tmp, "tr.parquet"), n_permutations=50,
                n_bootstrap=200, start_year=2012, end_year=2024, min_transcript_chars=200)

tickers = [f"T{i:02d}" for i in range(25)]
days = pd.bdate_range("2011-01-03", "2025-03-31")
POS = "Revenue grew strongly and margins expanded to record levels this quarter."
NEG = "Demand weakened considerably and we lowered our full year guidance."
NEU = "We operate data centers in several regions across the country today."

calls, tone_true = [], {}
for t in tickers:
    for q in pd.date_range("2012-01-25", "2024-12-31", freq="QS-JAN") + pd.Timedelta(days=24):
        q = q + pd.Timedelta(days=int(rng.integers(0, 10)))
        tone = rng.normal()
        n_pos = int(np.clip(20 + 8 * tone, 1, 40)); n_neg = int(np.clip(20 - 8 * tone, 1, 40))
        prep = " ".join(rng.permutation([POS] * n_pos + [NEG] * n_neg + [NEU] * 20))
        qa = " ".join(rng.permutation([POS] * n_pos + [NEG] * n_neg))
        text = ("Good afternoon. These statements are forward-looking statements and involve risks today. "
                + prep + " Operator: We will now begin the question-and-answer session. " + qa)
        hour = rng.choice([7, 16, 17, 0])
        dt = q + pd.Timedelta(hours=int(hour), minutes=30 if hour else 0)
        half = len(prep) // 2
        turns = [
            {"speaker": "Operator", "text": "Welcome. A question-and-answer session will follow the prepared remarks."},
            {"speaker": "Ann Lee", "text": "Thanks. With me today are Bob Stone, our Chief Executive Officer, and Carl Wu, our Chief Financial Officer."},
            {"speaker": "Bob Stone", "text": prep[:half]},
            {"speaker": "Carl Wu", "text": prep[half:]},
            {"speaker": "Operator", "text": "Thank you. Our first question comes from the line of Dana Fox with Goldman Sachs."},
            {"speaker": "Dana Fox", "text": "Can you talk about demand? " + " ".join([NEG] * 3)},
            {"speaker": "Bob Stone", "text": qa},
        ]
        calls.append({"ticker": t, "date": dt, "text": text, "structured_content": turns})
        tone_true[(t, dt.normalize())] = tone
pd.DataFrame(calls).to_parquet(cfg.transcripts_path)

# prices: market + beta*market + noise + sentiment jump on reaction day
mkt = rng.normal(0.0004, 0.012, len(days))
px = {"QQQ": 100 * np.exp(np.cumsum(mkt))}
for t in tickers:
    beta = rng.uniform(0.8, 1.5)
    r = beta * mkt + rng.normal(0, 0.02, len(days))
    for (tt, d), tone in tone_true.items():
        if tt != t: continue
        i = np.searchsorted(days.values, np.datetime64(d), side="right")
        if i < len(days): r[i] += 0.012 * tone + rng.normal(0, 0.04)   # planted effect
    px[t] = 100 * np.exp(np.cumsum(r))
px = pd.DataFrame(px, index=days)
# opens: overnight gap carries half of the daily move
opens = px.shift(1) * np.exp(0.5 * np.log(px / px.shift(1)))
opens.iloc[0] = px.iloc[0]

def fake_scorer(sents):  # keyword stand-in for FinBERT
    out = np.zeros((len(sents), 3))
    for i, s in enumerate(sents):
        out[i] = [0.9, 0.05, 0.05] if "grew" in s else [0.05, 0.9, 0.05] if "weakened" in s else [0.1, 0.1, 0.8]
    return out

tr = ep.load_transcripts(cfg); print("calls:", len(tr), tr.timing.value_counts().to_dict())
p, q = ep.split_sections(tr.text[0]); assert len(q) > 0 and "question" in q[:80].lower()
seg = ep.call_segments(tr.text[0], tr.turns[0])
tags = {k for _, tg in seg for k in tg}
print("segment tags:", sorted(tags))
assert {"prep", "analyst", "mgmt_qa", "ceo", "cfo"} <= tags, tags
assert any("analyst" in tg and "Dana" not in txt and "demand" in txt for txt, tg in seg)
assert not any("forward-looking" in s for s in ep.to_sentences(tr.text[0]))
sent = ep.score_calls(tr, cfg, scorer=fake_scorer)
sent2 = ep.score_calls(tr, cfg, scorer=fake_scorer)  # cache path
assert len(sent2) == len(sent) == len(tr)
ev = ep.build_events(tr, px, cfg, opens=opens)
assert ev["car_open5"].notna().sum() > 0.5 * len(ev)
panel = ep.make_panel(ev, sent, cfg)
controls = ["mom_20", "vol_60", "mkt_20"]
ins, oos, perm, spreads = {}, {}, {}, {}
for tgt in ["car_5d", "car_drift"]:
    ins[tgt] = ep.insample_tests(panel, tgt, controls, cfg)
    oos[tgt], P = ep.walk_forward(panel, tgt, controls, ["all_tone"], cfg)
    perm[tgt] = ep.permutation_test(panel, tgt, controls, ["all_tone"], cfg, oos[tgt])
table, spreads, dg = ep.portfolio_sort(panel, "all_tone", ["car_5d", "car_drift"])
ep.plot_car_paths(dg, 3, os.path.join(cfg.out_dir, "car_paths.png"), "test")
print(ins["car_5d"].round(4).T)
spk = ep.insample_tests(panel, "car_5d", controls, cfg, sent_specs=ep.SPEAKER_SPECS)
print(spk[["spec", "n", "joint_p"]])
rob = ep.robustness_table(panel, "car_5d", controls, "all_tone", cfg); print(rob)
assert (rob["p"] < 0.05).all()
print(table.round(3)); print(spreads)
print(ep.summarize(panel, ins, oos, perm, spreads, cfg, robust=rob))
# planted effect must be found on car_5d, and NOT on car_drift (no drift planted)
assert ins["car_5d"].set_index("spec").loc["tone (all)", "joint_p"] < 0.01
assert oos["car_5d"]["lift_acc"] > 0 and perm["car_5d"]["perm_p_lift_acc"] < 0.1
R = ep.test_battery(ev, sent, cfg, controls, label="FinBERT", n_permutations=20, verbose=False)
print(pd.Series(R["row"])); assert "coef_car_open5" in R["row"]
print("\nSMOKE TEST PASSED; drift perm p =", perm["car_drift"]["perm_p_lift_acc"])
shutil.copy(os.path.join(cfg.out_dir, "car_paths.png"), "smoke_car_paths.png")
