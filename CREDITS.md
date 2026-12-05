# Credits

This project builds on public work shared by other Kaggle participants during the competition. Nothing from these datasets is redistributed here; they are listed so you can download them from Kaggle and so the people behind them get the credit.

## Ideas

- **monya1**: the zero-fraud zones idea and the 34-model language-model stack notebook.
- **goodpjw2008**: the nested wide LM stack (`gpa_wide_lm_stack_nested`) blended into the v6–v8 submissions, and several OOF datasets.

## Public OOF / prediction datasets used as stack members

| Owner | Dataset (Kaggle slug) |
|---|---|
| goodpjw2008 | `s6e11-oof-bank`, `s6e11-fraud-series-artifacts`, `s6e11-target-first-gpt2-seed-2026`, `s6e11-compact-lm-seed7` |
| alexchilton | `s6e11-oof-predictions` |
| sk20220623 | `s6e11-oof-predictions` |
| busyaprime | `s6e11-33-own-members` |
| dariushafshar | `s6e11-golem-oof-library`, `s6e11-gpu-oof-members` |
| mathsonchain | `s6e11-fraud-oof-test-17-single-models` |
| wenimohamed | `s6e11-diverse-bpe-realmlp-tabm-oof-pack` |
| masayakawamata | `s6e11-gpt2-target-first-oof` |
| bizziberri | `s6e11-digit-te-shallow-trees-oof` |
| next2060 | `s6e11-next2060-oof` |
| xiffly | `s6e11-eleven-models-oof-0-951227` |
| dimitriostsiakoulias | `s6e11-fraud-stack-oof-test-predictions` |
| sometimessubodh | `ps6e11-dataset` |
| sadamtorres | `ps-s6e11-tabpfn-gbdt-oof-test-pairs` |
| wguesdon | `s6e11-tree-ensemble-predictions` |
| nilanjansaha123 | notebook `96-key-digit-trie-gpt-2-full-refit-hybrid` |
| kiza123123 | exp05 / 06a / 07 / 09 outputs (tested on the last day, not used in a final submission) |

Thanks also to the people who questioned the validation details in our discussion thread (Soumit Ghosh, Japan OpenData Lab); it led to the leak audit described in the README.

## Libraries

LightGBM, XGBoost, CatBoost, scikit-learn, PyTorch, Optuna, RealMLP and TabM (via their public implementations).
