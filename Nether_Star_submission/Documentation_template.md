# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** Nether Star  
**Team Members:** Jatin D (team leader), Nityasri A, Praneeth VP  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
We clean each record heavily first: Indian scripts are transliterated to Latin, website-style names are split into words, and addresses are parsed into house number, street, unit, city and state. We then use a three-stage blocking funnel (TF-IDF + key blocking, then a cheap ranker, then a full model) that brings about 106 candidates per Source 1 business down to 4.46, keeping more than 99% of the true links that reach that stage. The final matcher is a LightGBM + XGBoost blend over 144 features, and it adds "context" features: how a candidate compares with the other candidates of the same business, and whether it fits another business better. On a held-out split of the training data it scores **F0.5 = 0.9807**. Our final submission is an **ensemble**: it keeps every v9 match and adds only the matches that at least two of three other pipelines (v3, v8, v10) agree on. That raises the held-out score to **0.9813** and gave our best public leaderboard score, **0.970** (v9 alone: 0.968). No external data is used.

---

## 2. Methodology

### 2.1 Problem Analysis
Findings from our EDA on the training data (US and India):
- **Names:** Source 2 names are often in Indian scripts (Devanagari, Bengali, Tamil, Telugu, etc.) or written as web domains ("colonialcertifiedtire.com"). Other noise includes typos, dropped or added legal forms (Llc, Pvt Ltd, Inc), abbreviations and initials.
- **Addresses:** abbreviations (Rd/Road, St/Street), missing PIN/ZIP or state, landmark references ("Near SBI ATM"), reordered parts, and states written as codes ("TG") or in local script ("தமிழ்நாடு"). Many Source 2/3 records have an **empty address**.
- **Structure:** on average 3.5 true matches per Source 1 business, and only 5.6% of businesses have no match. Each Source 2/3 record belongs to at most one Source 1 business.
- **Planted look-alikes:** the hardest false candidates share the name and differ only in the house number (4221 vs 4222) or the legal form. There are also chains, where many Source 1 businesses share one name.
- **France** appears only in the test set (about 15% of it), so nothing in the pipeline hard-codes the country list. Country is used only as a blocking bucket.

### 2.2 Solution Strategy
**Approach Type:** Hybrid: cleaning + multi-stage blocking + gradient-boosted pair classifier + per-business decision rules, combined with three other pipelines in a final agreement ensemble.  
**Core Innovation:** A funnel of three learned stages. A cheap ranker (stage 0) and a full model (stage 1) shrink the candidate set. A context model (stage 2) then judges each candidate relative to the other candidates of the same business, and relative to other businesses that could own the same record. This handles chains and planted look-alikes, which pairwise similarity alone cannot separate.

### 2.3 Final Ensemble
- **Main model (v9):** the pipeline described in sections 3 and 4.
- **Supporting models:**
  - **v3:** v1-style TF-IDF blocking + LightGBM, with candidates re-scored by a fine-tuned multilingual MiniLM cross-encoder (`paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0, 118M parameters), then blended.
  - **v8:** v1 blocking + 70 features (phonetic codes, IDF-weighted overlaps, rank/gap features), with a LightGBM + XGBoost + CatBoost blend.
  - **v10:** v8 features + exact-key and look-alike checks, word-by-word name checks, cleaning fixes and a stage-2 context model.
- **Rule:**
  - Keep every v9 match.
  - Add a pair only when at least 2 of v3/v8/v10 predicted it. For France, which has no training labels, all 3 must agree.
  - Add it only if v9 did not already give that Source 2/3 record to another business. Each record goes to at most one business.
- **Why "anchored" and not plain majority voting:** a plain vote throws away correct matches that only the strongest model finds. Anchoring on v9 means the other models can only add matches they independently agree on.
- **Effect:**
  - Adds about 60,000 matches to v9's 5.78 million.
  - Held-out F0.5 goes from 0.9805 to 0.9813, measured with the v9 and v10 held-out scores. Other rules tested: intersection only 0.9774, probability averaging 0.9805.
  - The candidate set is v9's candidate set plus the added pairs: 4.47 per business.

---

## 3. Candidate Generation (Blocking)

- **Blocking keys used:**
  - TF-IDF cosine on character 3-grams of a cleaned "name skeleton" plus address words, computed within country/state buckets with a sparse top-k product (`sparse_dot_topn`).
  - Extra keys from parsed address parts: house number + street, locality, PIN/ZIP.
  - Exact "keys" (short strings such as house number + street word + one name word, the full name word set, or name + number): records sharing a rare key are added even if TF-IDF missed them.
  - A separate name-only reverse search for Source 2/3 records with an empty address.
- **Funnel:**
  1. Wide shortlist: about **106 candidates per Source 1 business**.
  2. **Stage 0** (cheap LightGBM on fast features) keeps the best 10 per source, which is 20 per business. It keeps **99.74%** of the true pairs in the wide shortlist.
  3. **Stage 1** (full-feature model, out-of-fold scores) keeps candidates with probability ≥ 0.01, at most 20 per business.
- **Candidate pairs generated:** the final candidate set, written to `candidate_pairs.tsv`, averages **4.46 per Source 1 business** on the test set (about 7.7M pairs for 1,732,544 businesses). On validation it is 3.84 per business, and a perfect model on this set would score F0.5 0.9936.
- **How we ensured true matches were not lost:**
  - Several independent keys, so a record missed by TF-IDF (for example from heavy typos) can still come in through an exact or address-part key.
  - Cleaning before blocking, which raised shortlist recall from 97.9% to 98.6% with fewer pairs.
  - Every pruning step was measured on held-out training businesses for the share of true pairs kept.
  - Every final match is guaranteed to be in the candidate file.

---

## 4. Matching Model

**Features used (144 in total):**
- **Name features:** Jaro-Winkler, token-sort / partial ratios (rapidfuzz), Jaccard, containment and cosine on words and character 3-grams, IDF-weighted word overlap, rarest missing word, metaphone codes (jellyfish), word-by-word checks (a word with no close partner, one changed word, initials), and a legal-form match/mismatch.
- **Address features:** similarity per parsed part (house number exact/near/extra digits, street, unit, locality, state, PIN/ZIP), address token overlap and cosine, number containment, and missing-part flags.
- **Other features:**
  - Field lengths and non-Latin script flags.
  - How common a name is (how many Source 1 businesses share it).
  - Rank, gap and z-score of the pair within its Source 1 business.
  - **Stage 2 context features:** the pair's stage-1 probability relative to the business's best, second-best and sum; support from the other source; and a "fits another business better" comparison (`cmp_*`) over all Source 1 records.

**Model type:**
- LightGBM + XGBoost, averaged (CatBoost was also trained and scored the same, so it was dropped for speed).
- Stage-1 probabilities come from 3-fold GroupKFold by Source 1 business, so stage 2 learns from honest out-of-fold scores.
- A separate small LightGBM handles empty-address candidates by name only.
- All models are trained from scratch on the provided training data. No pretrained or external models are used. LightGBM is MIT, XGBoost and CatBoost are Apache-2.0, and all are far below 8B parameters.

**Threshold selection method:** F0.5 is optimised directly on the held-out 20% of training businesses (30,000 businesses, never used for training):
- Main cut-off 0.675.
- Empty-address cut-off 0.8.
- **Top-1 rescue:** a business with nothing above the cut-off keeps its single best candidate if its probability is ≥ 0.4.
- **One-owner rule:** each Source 2/3 record goes only to its best-scoring Source 1 business.

---

## 5. Results & Error Analysis

- **F0.5 Score (macro):**
  - Held-out validation: **0.9807**. For reference, predicting all-empty scores 0.0573, and a perfect model on our candidates would score 0.9936.
  - Public leaderboard: **0.970** for the final ensemble (v9 alone 0.968).
  - Our first baseline (TF-IDF blocking + LightGBM) scored 0.9529 on validation and 0.9405 on the public leaderboard.

| Our versions (same validation split) | Val F0.5 |
|---|---|
| v1: TF-IDF blocking + LightGBM on string features (baseline) | 0.9529 |
| v1 + richer features (phonetic, IDF-weighted overlaps, rank/gap) and a model blend | 0.9677 |
| v1 + cleaning (transliteration, address parsing, state names) | 0.9709 |
| v1 + richer features + exact keys/look-alike checks + stage 2 context + cleaning fixes | 0.9779 |
| v9: all of the above on the cleaned base + stage 0 funnel, empty-address matcher, top-1 rescue | 0.9807 |
| **Final: v9 + agreement ensemble with v3, v8, v10** | **0.9813** |

- **Common false positives (wrong merges):**
  - Planted look-alikes with the same name and a house number off by one, or a different legal form.
  - Chains: an empty-address record with a common name, given to the wrong branch.
  - A different company at the same address.
- **Common false negatives (missed matches):**
  - True copies with an empty address that score just below the cut-off (the largest group).
  - Heavy typos combined with shortened addresses that never reach the shortlist (mostly India).
  - Names written in Indian scripts that transliterate poorly.
- **Unseen country:** the public score is about 0.013 below validation, and the gap is the same for our baseline. We believe most of it comes from France, which has no training labels. Features such as the number of candidates per business shift with the country, which makes the model less calibrated there.

---

## 6. Conclusion
Careful cleaning (transliteration, address parsing) and a learned three-stage funnel gave most of our gains. The funnel keeps the candidate set small (4.46 per business) without losing recall. Context features, which compare a candidate with its rivals, fixed the chain and look-alike mistakes that pairwise similarity misses. The main lesson is the unseen-country gap: validating on a held-out *country* would have caught it earlier, and it is the next thing we would work on.

---

## Appendix

### A. Code Artefacts
Code is in `code/business_entity_resolution/`: all source in `src/` (folders `v9/`, `v3/`, `v8/`, `v10/`, `common/`, `ensemble/`), plus `README.md` (run steps) and `requirements.txt`. Run the four pipelines (one notebook each), then `src/ensemble/ensemble_v9plus.py` to produce the final output files.
- **Entry point:** `cd src/v9 && ROOT=<data folder> WORK=<work folder> python3 run_local.py train predict`. This writes `WORK/output/matching_results.tsv` and `WORK/output/candidate_pairs.tsv`.
- **Same pipeline as one Kaggle notebook:** `src/v9/entity_resolution_v9_kaggle.ipynb`.
- **Modules:**
  - `lib_v5_core.py`: loading, cleaning, blocking, features.
  - `lib_v7_keys.py`: exact keys, look-alike checks.
  - `lib_v8_code.py`: extra features.
  - `v9_code.py`: stages 0 and 2, empty-address matcher, decision rules.
  - `v9_train.py` / `v9_predict.py`: training and test scoring.
- **Run time on 4 CPU:** training about 75 minutes, test prediction about 2.7 hours.

### B. Additional Results
- **Final validation settings:** 150,000 training Source 1 businesses (seed 0), 20% held out (30,000; rng 42), 576,549 training pairs after the funnel.
- **Model comparison (val F0.5):** LightGBM A 0.9804, LightGBM B 0.9805, XGBoost 0.9805, CatBoost 0.9805. Blend of all four 0.9807. Blend of LightGBM B + XGBoost 0.9807 (used).
- **Most important features by gain:** stage-1 probability, its value relative to the business's best candidate, and the "fits another business better" comparison. Support from the other source and address-part agreement come next.
- **Test output:**
  - 1,732,544 businesses.
  - 5.7% predicted with no match.
  - 3.34 matches per business on average.
  - 4.46 candidates per business in `candidate_pairs.tsv`.
