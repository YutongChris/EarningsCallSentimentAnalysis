# Results summary (MHA (ours))

Sample: 778 earnings calls, 16 firms, 2010-2025. Benchmark QQQ.

## Target: car_5d
In-sample: 1 SD higher tone -> +2.12% 5-day CAR (t=6.07, p=0.000); incremental R^2 = 4.59 pp over controls.
Strictest specification (+ eps_surprise + firm FE + two-way): +2.37% (t=4.90, p=0.000, n=772).
Out-of-sample (2013-2025, n=673): direction accuracy const 48.1% | controls 47.8% | controls+sentiment 52.6% (lift +4.8 pp, 95% CI [+0.3, +9.2], permutation p=0.006); IC -0.065 -> +0.146 (permutation p=0.002); R2_oos -0.01% -> 1.94% (Clark-West p=0.001).

## Open-to-close after the press-release gap (car_open5)
In-sample +0.26%/1SD (t=1.55); OOS accuracy lift -1.7 pp (perm p=0.946); High-minus-Low spread +0.14% (t=0.36).

## Post-reaction drift (car_drift, days +1..+5)
In-sample +0.09%/1SD (t=0.59); OOS accuracy lift -0.3 pp (perm p=0.499); High-minus-Low spread -0.06% (t=-0.19).

## Resume sentence (numbers filled in; pick and edit)
Tested the marginal predictive power of earnings-call sentiment on 5-day abnormal returns across 778 calls; adding MHA (ours) sentiment to price-based controls lifted out-of-sample directional accuracy from 48% to 53% (permutation p=0.01).