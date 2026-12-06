# Business Entity Resolution: how to reproduce (final ensemble)

The final answer is an **ensemble** of four of our pipelines:
**v9** (main model) plus **v3**, **v8** and **v10**, which can only add matches they agree on.
Everything uses only the challenge training and test data. There is no external data and no web lookup. The one
pretrained model (v3) is Apache-2.0 with 118M parameters.

## 1. Environment
- Python 3.11. `pip install -r requirements.txt`
- v9, v8, v10: CPU, 4 cores, about 30 GB RAM (a Kaggle CPU notebook). v3: GPU (Kaggle T4 x2), Internet On only to download the Apache-2.0 model.

## 2. Data
Put the challenge files in one folder (sub-folders are fine; loaders search recursively):
`train_source1.tsv`, `train_source2.tsv`, `train_source3*.tsv`, `train_ground_truth.tsv`,
`test_source1.tsv`, `test_source2*.tsv`, `test_source3*.tsv` (`*_part_N.tsv` pieces are joined automatically).

## 3. Run end to end
Each pipeline trains on the training data, predicts the test set and writes `matching_results.tsv` and
`candidate_pairs.tsv` to its own work folder. Easiest: run each Kaggle notebook (add the data as an input dataset, then Save & Run All).

| Step | Folder | Notebook (or script) | Hardware / time |
|---|---|---|---|
| 1 | `src/v9/` | `entity_resolution_v9_kaggle.ipynb`, or `ROOT=<data> WORK=<w9> python3 run_local.py train predict` | CPU, ~75 min train + ~2.7 h predict |
| 2 | `src/v3/` | `entity_resolution_v3_kaggle.ipynb` (uses `src/common/erpipe.py`) | GPU T4 x2, ~8 h |
| 3 | `src/v8/` | `entity_resolution_v8_kaggle.ipynb` (uses `erpipe.py` in the same folder) | CPU, ~6 h |
| 4 | `src/v10/` | `entity_resolution_v10_kaggle.ipynb` | CPU, ~7-9 h |
| 5 | `src/ensemble/` | `python3 ensemble_v9plus.py <data>/test_source1.tsv <w9> <w3> <w8> <w10> <out>` | CPU, a few minutes |

The notebooks embed the same `.py` files listed in each folder, in this order:
- v9: `lib_v5_core.py`, `lib_v7_keys.py`, `lib_v8_code.py`, `v9_code.py`, `v9_settings.py`, `v9_train.py`, `v9_predict.py`
- v3: `common/erpipe.py`, `v3_settings.py`, `v3_code.py`, `v3_train.py`, `v3_predict.py`
- v8: `erpipe.py`, `v8_code.py`, `v8_settings.py`, `v8_train.py`, `v8_predict.py`
- v10: `v10_base.py`, `v10_clean.py`, `v10_code.py`, `v10_settings.py`, `v10_build.py`, `v10_train.py`, `v10_predict.py`

Step 5 writes the final `output/matching_results.tsv` and `output/candidate_pairs.tsv`:
- **Matches** = all v9 matches, plus pairs that at least 2 of v3/v8/v10 agree on (France: all 3), when v9 did not
  already give that record to another business.
- **Candidates** = v9's candidate set plus those added pairs (4.47 per Source 1 business), so every match is a candidate.

## 4. Check the output
```bash
python3 utils/validate_submission.py -m <out>/matching_results.tsv -t <data>
```
