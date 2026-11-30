# Predictions fixed before the runs

This file copies, word for word, every prediction we wrote down before the corresponding runs produced output. The
originals live in the private project history; the commit that added each one is given so that the history can be
checked against this file if it is shared. Outcomes are in the paper (Appendix, "Pre-specified predictions").

| Predictions | Commit | Committed (PKT, 2026) |
|---|---|---|
| Kill test (plan section 5) | def09e8 | 17 Nov 01:47, before any model was run (result commit 374e959, 17 Nov 07:47) |
| P1-P5 (replication, English importance matrix, BF16 reference) | 402652c | 25 Nov 18:25 |
| P6-P9 (six added languages, full-vocabulary KL, script-matched importance matrix) | db9f072 | 28 Nov 12:47 |
| P10 (full-vocabulary KL for Qwen3.5 and Gemma-4) | 72f0ed0 | 1 Dec 01:59, before any push |
| P11 (within-model segmentation) | 07c5247 | 1 Dec 02:31, before any push |

The kill test was later run with KL instead of relative bits as the primary metric, a deviation decided after seeing
the data and explained in the paper; the outcome was the same under both.

---

## 5. Week-1 kill test (pre-registered before running)

**Data:**
- 200 Belebele passages (question 1 each, seed 0; `data/evalsets/killtest_v1_selection.json`) × 15 variants;
- 200 FLORES-200 devtest sentences × 14 variants.

**Models:** Llama-3.1-8B-Instruct, Gemma-3-12B-it (opposite fertility orderings).

**Configs:** Q8_0 (reference), Q4_K_M, Q3_K_M, Q2_K (no imatrix), Q8_0 + KV q8_0, Q8_0 + KV q4_0. Flash attention is on in all configs.

**Metrics:**
- `r` = relative increase in passage bits vs reference, per item.
- Script gap `G` = mean over passages of (r_native − r_romanized), with a 95% bootstrap CI.

**Sanity gates.** Fix the harness, not the hypothesis, if any gate fails:
- reference eng_Latn accuracy ≥ 70% and urd_Arab ≥ 40% for both models;
- no skipped items in Belebele;
- smoke test reproduces identical NLL for a repeated config.

**Decision rules:**
- **GO (script/fertility framing):** at least one model, at Q3_K_M or Q2_K, has ≥ 3 of the 6 Belebele pairs (urd, hin, ben, npi, sin, arb) with the CI of G excluding 0 **and** |G| ≥ 0.25 × that pair's mean r.
- **GO-REPOSITION ("it is the language"):** no pair passes, **but** across the 14 non-English Belebele variants at Q3_K_M, the largest mean r is ≥ 1.5× the smallest, or Belebele accuracy drops differ by ≥ 5 points.
- **KILL:** neither of the above (compression damage is uniform, so there is nothing to decompose).
- **KV arm:** kept as a headline only if KV q4_0 gives mean r ≥ 0.5% or a flip rate ≥ 2% in ≥ 3 variants for some model. Otherwise KV quantization becomes one "harmless at 8-12B" paragraph and the KV arm moves to eviction.
- **Early read, not a kill criterion:** the sign of G for urd/hin/ben/npi in Llama vs Gemma (the crossover).

---

## Predictions and analysis plan, fixed before any result (committed 25 Nov 18:25 PKT, commit 402652c)
No output from experiments 1-5 existed when this section was committed (the kernels had only just started). The
new models are analysed as a **replication set**, separately from the four original models, and then pooled.
Same metrics and code as the paper (rho, language-cluster bootstrap, Sinhala excluded unless stated).

- **P1 (H-fert, new models):** pooled over Qwen3-8B, Mistral-Nemo-12B and Gemma-3-4B (Belebele + Dakshina points),
  the slope of the log KL ratio on the log token ratio has a 95% CI that includes 1 at Q4_K_M, Q3_K_M and KV q4_0.
- **P2 (Latin per-token penalty, new models):** pooled mean rho (excluding Sinhala) is negative at Q4_K_M and with
  KV q4_0. (We do not predict significance; the original four models gave CIs that exclude zero at these two.)
- **P3 (answer flips, new models):** at Q3_K_M, among items the reference answers correctly in both scripts,
  romanized answers flip more often than native ones for each new model.
- **P4 (English imatrix):** imatrix quants have lower KL than plain quants of the same type for every script; the
  per-token Latin penalty does not disappear (pooled mean rho, Sinhala excluded, stays negative at Q4_K_M).
  Direction we expect but do not commit to: an English imatrix lowers Latin-script KL more than native-script KL,
  so rho moves toward zero.
- **P5 (BF16 reference):** KL(BF16 -> Q8_0) is below 10% of KL(BF16 -> Q4_K_M) for every variant, and per-pair rho of
  Q4_K_M / Q3_K_M with a BF16 reference is within 0.05 of rho with the Q8_0 reference (Kaggle runs, same passages).

Any prediction that fails is reported as failed in the paper.

---

## Predictions and analysis plan for runs 6-8, fixed before any result
No output from runs 6-8 existed when this section was committed (no kernel had been pushed). Same metrics and code
as the paper: per-cell sums for rho, language-cluster bootstrap (B = 10000), Sinhala excluded for rho unless stated.
Language clusters merge datasets (e.g. Belebele Urdu and Dakshina Urdu are one cluster); with run 6 there are
14 languages, 13 without Sinhala.

- **P6 (token count, new languages):** pooled over all 7 models, the slope of the log KL ratio on the log token
  ratio for the 42 new Dakshina points (6 languages x 7 models) has a 95% CI that includes 1 at Q4_K_M, Q3_K_M and
  KV q4_0; and so does the slope over all points of the 7 models (Belebele + Dakshina, 14 languages).
- **P7 (per-token penalty, new languages):** mean rho over the 42 new points is negative at Q4_K_M and with KV q4_0
  (sign only, as in P2; we do not predict significance). We report the all-languages pooled rho with its CI
  (13 clusters) for Q4_K_M, Q3_K_M and KV q4_0 whatever it shows, and say plainly in the paper whether the CI
  excludes zero.
- **P8 (full-vocabulary KL):** (a) for every variant and config of both models, the top-32 + rest KL is at least
  80% of the full-vocabulary KL (sums over passages); (b) per-pair rho (7 Belebele pairs incl. Chinese) computed
  with full-vocabulary KL is within 0.05 of rho with top-32 KL for every pair, model and config, and the mean rho
  excluding Sinhala keeps its sign. Direction we expect but do not commit to: if rho moves, it becomes more negative
  (romanized text has more reference mass outside the top 32, so the lower bound misses more of its divergence).
  Sanity check, not a prediction: full KL >= top-32 KL on every item (merging tokens cannot raise KL); the top-32
  KL computed here must match the week-2 Q4_K_M / Q3_K_M values for the same items.
- **P9 (script-matched imatrix):** (a) KL is lower than with the plain quant in every model x variant x config cell
  (Belebele 15 variants + Dakshina 12, 2 models, 2 configs: 108 cells); (b) relative to the English imatrix it
  lowers KL further for the non-English scripts: for each model and config, the mean over the native and romanized
  variants (English and Chinese excluded) of KL(script-matched) / KL(English imatrix) is below 1; (c) the per-token
  Latin penalty does not disappear: pooled mean rho over the 2 models (Sinhala excluded) stays negative at Q4_K_M.
  Direction we expect but do not commit to: rho moves toward zero, because the calibration now contains romanized text.

Any prediction that fails is reported as failed in the paper.

---

## Predictions for run 9 (full-vocabulary KL for Qwen3.5-9B and Gemma-4-12B), fixed before any push (1 Dec 2026)
Same kernel and data as run 7: 200 kill-test Belebele passages x 15 variants, Q4_K_M and Q3_K_M against the Q8_0
reference, KL over the full vocabulary next to the top-32 + rest KL. Purpose: the review-3 analysis found no robust
per-token script effect with top-32 KL, while run 7 showed that full KL makes the penalty larger in Llama-3.1 and
Gemma-3 (Sinhala kept: -0.30 -> -0.49 at Q4_K_M). Run 9 checks whether that holds for the other two original models.
- **P10a:** for each new model, the mean rho over the six digraphic pairs (Sinhala kept) is more negative with full KL
  than with top-32 KL at Q4_K_M.
- **P10b:** for each new model, top-32 KL captures a smaller share of full KL on the romanized variants than on the
  native ones (mean over the six pairs of top-32/full, romanized < native) at Q4_K_M.
- **P10c:** pooled over the four original models (24 pair points), the full-KL mean rho with Sinhala kept is negative
  at Q4_K_M and its language-cluster bootstrap CI (6 languages, B = 10000) excludes zero.
- Check (not a prediction): the recomputed top-32 KL must equal the week-2 values for the same items.
Any prediction that fails is reported as failed in the paper.

---

## Predictions for run 10 (within-model segmentation), fixed before any push (1 Dec 2026)
Same model, same text, two segmentations: canonical, and split (each token of two or more characters split with
probability 0.5, seed 0, into two canonically tokenized pieces that decode to the same bytes). Reference Q8_0 and
quants Q4_K_M, Q3_K_M see the same segmentation. Llama-3.1-8B and Gemma-3-12B; first 100 kill-test Belebele passages x
12 digraphic variants; top-32 + rest KL summed over the passage tokens. Purpose: test whether divergence follows token
count when the model does not change (the review's main identification concern).
- **P11a:** for each model and config, summed passage KL is larger with the split segmentation than with the canonical
  one in at least 75% of items, and the ratio of sums (split / canonical) is above 1.
- **P11b:** for each model and config, the elasticity ln(sum KL split / sum KL canonical) / ln(sum tokens split /
  sum tokens canonical) lies between 0.5 and 1.5.
- Reported whatever it shows, not predicted: the elasticity separately for native and romanized variants, and the
  change in reference NLL (non-canonical input may itself make the reference less certain).
Any prediction that fails is reported as failed in the paper.
