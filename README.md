# Kaggle S6E11: Predicting Credit Card Fraud

[Türkçe](README.tr.md) | English

This is my code and notes from [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11), a credit card fraud competition scored with ROC AUC. I finished 359th out of 3,769 on the private leaderboard with an AUC of 0.94927. First place got 0.95019.

On the public leaderboard I was 722nd, so I moved up about 360 places when the private scores came out. I think that happened because I didn't chase the public score, with a few small exceptions that I describe further down.

I'm treating this repo partly as a post-mortem, so the mistakes are in here too.

## What I contributed

A big part of the final score comes from stacking other people's public predictions, and I credit them in [CREDITS.md](CREDITS.md). The parts that are mine:

- Noticing that the synthetic data looks like the output of a GPT-2 style generator, and building 27 token-part target-encoding features from that (`src/features_token27.py`). It was my biggest single gain, +0.0016 on public, and it held on private.
- Checking every public member against the fold split with a per-fold AUC fingerprint before stacking it (`src/35_build_pool_v4.py`), and dropping the ones I couldn't verify.
- Auditing my own pipeline for leaks and measuring them with ablations, instead of just saying "no leak" (`src/50_v8_distill_ablation.py`, `src/51_v8_leak_checks.py`).

## Start here

There are 63 scripts, numbered roughly in the order I wrote them. If you only open a few:

| File | What it does |
|---|---|
| `src/00_make_folds.py` | Creates the fixed 5-fold split used everywhere |
| `src/features_token27.py` | The 27 GPT-2 number-token features |
| `src/08_fe_round4_token_parts.py` | The experiment where they first helped |
| `src/35_build_pool_v4.py` | Builds the member pool and checks each member's fold fingerprint |
| `src/32_stack_final.py` | The 312-member logistic regression stack with zero-fraud zones |
| `src/43_clean_nested_distill.py` | Distillation done inside the folds |
| `src/51_v8_leak_checks.py` | The leak check by ablation |

Most comments and docstrings in the scripts are in Turkish.

## The task and the result

The training set has 700k card transactions, 1.67% of them fraud. The test set has 300k rows. Kaggle scores 20% of the test set live (public) and keeps the other 80% hidden until the end (private).

| Stage | CV (OOF AUC) | Public | Private |
|---|---|---|---|
| Shallow LightGBM, depth 2 | 0.94775 | 0.94806 | 0.94460 |
| + nested target encoding of exact values | 0.94886 | 0.94955 | 0.94640 |
| + GPT-2 number-token features | 0.95036 | 0.95111 | 0.94794 |
| + 10-fold distillation and zero-fraud zones | 0.95096 | 0.95166 | 0.94830 |
| Stack of public and own OOF predictions (312 members) | 0.95272 | 0.95311 | 0.94929 |
| Most tuned stack (v8a, 412 members) | 0.95282 | 0.95339 | 0.94917 |
| Simplest, most regularised stack (v5 lowvar) | 0.95278 (mean fold) | 0.95301 | 0.94936 |

All 30 scored submissions are in [`results/submissions_scores.csv`](results/submissions_scores.csv). Across all 30, public and private scores correlate at 0.95. Among the 12 submissions from the stacking phase the correlation is only 0.14. In other words, the last small public gains (0.0001 to 0.0003) told me nothing about the private score.

## What worked

Shallow trees came first. Depth-2 trees beat deeper ones by 0.0018 CV, because deeper trees were memorising noise.

The biggest gain came from looking at how the data was made. The training set is synthetic. Almost every number in it is copied from a 20k-row original dataset, and the rows look like the output of a GPT-2 based tabular generator (GReaT style). GPT-2 writes numbers in pieces, so I split each number the same way (integer part, fraction, tens, hundreds, nearest original value) and target-encoded every piece. That gave 27 features and +0.0016 on public. The gain held on private.

The second big jump came on 27 November, when I started using other people's public OOF predictions. Many of them used the same fold split I did, `StratifiedKFold(5, shuffle=True, random_state=42)`, which means they can be stacked without leaking. I checked every member's per-fold AUC pattern against that split, dropped the ones I couldn't verify, and fit a logistic regression on 300 to 400 of them. CV went from 0.9511 to 0.9527. The members with the largest weights were GPT-2 language models, which makes sense given how the data was generated.

I also used the zero-fraud zones idea from monya1. Some regions of the training set contain no fraud at all (39,149 rows), so I push test rows that fall in those regions to the bottom of the ranking. It adds about 0.00008 CV and showed up on both public and private.

Everything was validated on one fixed fold split. I measured the seed noise (0.00022 AUC) and ignored any gain smaller than that.

## What didn't work

The full list is in [`docs/closed_ideas.md`](docs/closed_ideas.md) and [`docs/progress.md`](docs/progress.md). The ones that cost me the most time:

- Hand-built domain features (ratios, risk sums) lowered CV by 0.0009.
- Adding the original 20k rows to training lowered it by 0.0003.
- I pruned features by looking at OOF scores. CV went up and the public score went down, a plain case of selection bias.
- LightGBM as the stacker was 0.0008 worse than a logistic regression.
- More public OOF datasets added 0.00003, which is noise.
- On the last day I tested 11 new public members. All of them hurt (-0.00006 to -0.00016).

## What I got wrong

**A leak in an early script.** `src/16_pseudo_label_distill.py` trains the pseudo-label teacher on all folds. Its test-set soft labels therefore carry information about the validation rows. The members built from it (`pseudo_distill_v1`) are in my 312-member stack and in the public Kaggle notebook. I removed them in v8. The fold-safe version is `src/43_clean_nested_distill.py`. A smaller channel of the same kind remains in v8's distilled students. I measured it by removing all five distilled members: the OOF AUC drops by 0.000022, so that is the most it can have inflated.

**Things CV can't check in v8.** The test predictions of about 50 members come from models refit on all the data, while the OOF predictions come from 80% of it. Some blend weights were set by hand, partly after seeing earlier public scores. The zero-fraud zone thresholds were chosen on all of train.

**The most tuned submission did worse.** v8a had the best public score and the second-lowest private score of the 12 stacking submissions. Its lead was inside the noise.

**The code is a record, not a pipeline.** The scripts in `src/` are numbered roughly in the order I wrote them. Some have `<LOCAL_PATH>` placeholders where I removed machine-specific paths, and the Colab notebooks expect a Google Drive layout. `docs/progress.md` says which script produced which result.

## If I did it again

I would pick one plain, heavily regularised submission as one of my two finals, because the best-looking public score turned out to be a poor guide. I would stop tuning once the gains fell below the noise band, which for me was right after the 312-member stack. I would also spend the last two days on a different kind of model, such as the GPT-2 language model I started and dropped, and not on 0.0001 blend tweaks.

## Repository layout

```
README.md, README.tr.md   this file in English and Turkish
requirements.txt          Python packages
CREDITS.md                the people whose public work I used
docs/
  S6E11_HERKES_ICIN.md      the whole project explained for non-specialists (Turkish)
  progress.md               raw experiment log, 89 rows (Turkish, unedited)
  discoveries.md            findings about the data and models
  closed_ideas.md           ideas I tried and dropped
  playbook.md               my working rules
  discussion_post.md        my Kaggle discussion post (EN and TR)
  cv_vs_lb.png              CV against public score
src/                  scripts 00 to 51, features_token27.py, notebook sources
notebooks/colab/      Colab notebooks (RealMLP, TabM, 10-fold distillation, GPT-2 attempts)
notebooks/kaggle/     the public Kaggle notebook (reproduces the 312-member stack)
metadata/             Kaggle dataset and notebook metadata, member manifests
folds/                folds.npy (5 folds) and folds_10.npy, the splits I validated on
results/              public and private scores of all 30 submissions
```

The competition data, my OOF and test prediction arrays, and the submission files are not in the repo. They are large, and the competition rules don't allow redistributing the data. I did include the fold files so you can validate on the same split.

## Reproducing

1. Download the data from the [competition page](https://www.kaggle.com/competitions/playground-series-s6e11) into `data/`.
2. Install the packages in `requirements.txt` (torch and optuna are only needed for the neural-net and tuning scripts).
3. Run the scripts you care about from the repo root. `src/utils.py` expects `data/`, `folds/`, `oof/`, `preds/` and `submissions/` next to `src/`.
4. For the stacking phase, download the public OOF datasets listed in [CREDITS.md](CREDITS.md).

## Links

- Notebook: <https://www.kaggle.com/code/sametsssx/s6e11-honest-stack-312-oofs-zero-fraud-zones>
- My 58 OOF/test members as a dataset: <https://www.kaggle.com/datasets/sametsssx/s6e11-own-oof-members>
- Discussion thread: <https://www.kaggle.com/competitions/playground-series-s6e11/discussion/762591>

## License

The code is MIT, see [LICENSE](LICENSE). The competition data and other people's predictions are not included and keep their own terms.
