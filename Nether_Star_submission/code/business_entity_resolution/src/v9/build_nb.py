# Builds the Kaggle notebook from the v9 pieces:  python3 build_nb.py
import json, os
H = os.path.dirname(os.path.abspath(__file__))
r = lambda f: open(os.path.join(H, f)).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
settings = r("v9_settings.py").replace('int(os.environ.get("SMOKE", 0))', '0')
cells = [
md("""# Business Entity Resolution: Version 9 (the best parts of v2, v5, v7 and v8 in one model)

**How to run:** click **Save Version** (top right), choose **Save & Run All (Commit)**, then **Save**.
Settings: CPU (no accelerator), Internet On. It runs on Kaggle's servers even if you close the tab. Expect about 2.5 hours of training and 4 hours of prediction.

What v9 combines (each part already helped on its own):
0. **v5 (best single version, 0.9709):** better cleaning. Indian scripts turned into English letters, website names split into words, addresses split into house number / street / city / state, plus extra shortlist keys.
1. **v8:** rare words count more, sound-alike name codes, "how does this candidate rank among the business's other candidates", and a team of boosting models (LightGBM x2, XGBoost, CatBoost).
2. **v7:** exact "keys" (e.g. same name + same house number) add missed candidates, and **look-alike checks**: the data has planted fakes with the same name and street but a different house number or legal form (LLP vs Pvt Ltd).
3. **New in v9, idea from v2: "does this record fit ANOTHER business better?"** Each Source 2/3 record belongs to at most one business. v9 checks the record against *all* Source 1 businesses, and tells the model when another business shares stronger keys with it.
4. **v2's stage 2:** a quick first model scores every candidate; then each candidate is compared with the business's other strong candidates (one business appears about 3 times across Source 2/3 and the copies look alike).
5. **v2's name-only matcher** for Source 2/3 records with an empty address: they are searched against every business of their country by name, and a separate model picks the single best owner.
6. **Small candidate list** (organizers' update): a cheap first model keeps the best 10 per business and source, and after stage 1 at most 20 (about 4 on average) reach `candidate_pairs.tsv`.
7. **Smarter final decision:** a business with nothing above the cut-off may keep its single best candidate if it clears a lower cut-off (an empty answer scores 0 when the business really has matches).

Cells: 1 install, 2 v5 cleaning + shortlist + features, 3 v7 keys, 4 v8 features and models, 5 v9 additions, 6 settings,
7 **train** (prints `BEST val F0.5` for every model and blend, then `FINAL choice`; our run: **0.9807**),
8 **predict** test and write `output/matching_results.tsv`, 9 official format check.

No external data or APIs are used, only the competition files. Licenses: LightGBM MIT, XGBoost Apache-2.0, CatBoost Apache-2.0, jellyfish MIT."""),
code("!pip install -q rapidfuzz sparse_dot_topn unidecode polars lightgbm xgboost catboost jellyfish"),
code(r("lib_v5_core.py")), code(r("lib_v7_keys.py")), code(r("lib_v8_code.py")), code(r("v9_code.py")),
code(settings), code(r("v9_train.py")), code(r("v9_predict.py")),
code("""# the candidate file is skipped here: checking it needs a lot of memory (the file is still written)
validator = glob.glob(f'{ROOT}/**/validate_submission.py', recursive=True)[0]
test_dir = os.path.dirname(find_file(ROOT, 'test_source1')[0])
!python3 {validator} --matching {WORK}/output/matching_results.tsv --test-dir {test_dir} --candidate none.tsv"""),
md("**Done.** Open this version's **Output** tab, go into `output/`, and download **`matching_results.tsv`**. Keep `candidate_pairs.tsv` for the final zip. Also keep `v9_val_pred.parquet` (held-out predictions, used by Version 14)."),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(H, "entity_resolution_v9_kaggle.ipynb"), "w"), indent=1)
print("ok")
