# Results summary (FinBERT)

Sample: 778 earnings calls, 16 firms, 2010-2025. Benchmark QQQ.

## Target: car_5d
In-sample: 1 SD higher tone -> +1.17% 5-day CAR (t=3.01, p=0.003); incremental R^2 = 1.41 pp over controls.
Strictest specification (+ eps_surprise + firm FE + two-way): +1.80% (t=4.51, p=0.000, n=772).
Out-of-sample (2013-2025, n=673): direction accuracy const 48.1% | controls 47.8% | controls+sentiment 50.7% (lift +2.8 pp, 95% CI [-1.2, +7.0], permutation p=0.040); IC -0.065 -> +0.016 (permutation p=0.002); R2_oos -0.01% -> -0.02% (Clark-West p=0.148).

## Open-to-close after the press-release gap (car_open5)
In-sample +0.12%/1SD (t=0.83); OOS accuracy lift -0.3 pp (perm p=0.399); High-minus-Low spread +0.27% (t=0.70).

## Post-reaction drift (car_drift, days +1..+5)
In-sample +0.02%/1SD (t=0.19); OOS accuracy lift -1.0 pp (perm p=0.900); High-minus-Low spread -0.06% (t=-0.18).

## Resume sentence (numbers filled in; pick and edit)
Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across 778 calls; adding FinBERT sentiment to price-based controls lifted out-of-sample directional accuracy from 48% to 51% (permutation p=0.04).