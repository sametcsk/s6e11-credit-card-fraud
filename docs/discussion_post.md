**Title:** Honest stack of 300+ public OOFs: CV 0.9527 / LB 0.9531, no LB probing

Hi all,

I'm sharing a notebook that brings most of the public OOF banks in this competition together into one fold-safe stack:

👉 https://www.kaggle.com/code/sametsssx/s6e11-honest-stack-312-oofs-zero-fraud-zones

**What it does**
- Loads about 385 OOF/test pairs from 20 public banks plus 58 of our own models (published as a dataset: https://www.kaggle.com/datasets/sametsssx/s6e11-own-oof-members).
- Most banks use the same `StratifiedKFold(5, shuffle=True, random_state=42)` split, so their OOFs can be stacked without leakage. Stacks or blends that aren't documented as nested are left out.
- Applies a probit-rank transform, removes near-duplicates (corr ≥ 0.9995) and fits one L2 logistic regression (C=0.03). The stacker is validated on a different split (seed 7).
- Applies zero-fraud zones on top (idea from @monya1): 39,149 train rows with 0 fraud get pushed to the bottom.

**Results**
| | OOF AUC | Public LB |
|---|---|---|
| 18-member hand-picked LR | 0.95242 | 0.95283 |
| 300+ member LR + zones | 0.95272 | 0.95311 |

Over our submissions, CV and LB moved together: a +0.00030 gap in CV showed up as +0.00028 on LB.

Feedback welcome, especially if you spot a fold-safety issue in any of the inputs.
