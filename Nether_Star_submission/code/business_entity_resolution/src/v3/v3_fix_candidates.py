# Rewrites candidate_pairs.tsv from a finished v3 run, keeping only the re-check set
# (v1 chance >= 1% and among the business's 12 best), which is what the final models decide on.
# Needs the finished v3 notebook's output added as an input (it contains parts_v3/ and output/).
import os, re, glob, time, shutil
import numpy as np, pandas as pd, polars as pl
CE_MINP, CE_TOPK = 0.01, 12
ROOT = os.environ.get("ROOT", "/kaggle/input"); WORK = os.environ.get("WORK", "/kaggle/working")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def find_file(root, name):
    hits = sorted(glob.glob(f"{root}/**/{name}.tsv", recursive=True))
    if hits: return [hits[0]]
    parts = glob.glob(f"{root}/**/{name}_part_*.tsv", recursive=True)
    return sorted(parts, key=lambda p: int(re.findall(r"_part_(\d+)", p)[-1]))

sel_files = sorted(glob.glob(f"{ROOT}/**/parts_v3/sel_*.parquet", recursive=True))
old_match = glob.glob(f"{ROOT}/**/output/matching_results.tsv", recursive=True)
assert sel_files and old_match, "add the finished v3 notebook's output as an input first"
log(len(sel_files), "batch files from", os.path.dirname(sel_files[0]))
# Source 1 ids in the same order the v3 run used (file order)
f1 = find_file(ROOT, "test_source1")[0]
s1_ids = pl.read_csv(f1, separator="\t", quote_char=None, infer_schema_length=0, columns=["entity_id"])["entity_id"].to_numpy()
S = pl.concat([pl.read_parquet(f, columns=["s1_row", "cand_id", "p1"]) for f in sel_files])
S = (S.filter(pl.col("p1") >= CE_MINP).sort(["s1_row", "p1"], descending=[False, True])
      .with_columns(pl.col("p1").cum_count().over("s1_row").alias("r")).filter(pl.col("r") <= CE_TOPK))
g = S.group_by("s1_row").agg(pl.col("cand_id"))
cline = np.full(len(s1_ids), "", dtype=object)
for r, c in zip(g["s1_row"].to_list(), g["cand_id"].to_list()): cline[r] = ",".join(c)
os.makedirs(f"{WORK}/output", exist_ok=True)
with open(f"{WORK}/output/candidate_pairs.tsv", "w", encoding="utf-8") as fc:
    fc.write("source1_entity_id\tcandidate_entity_ids\n")
    for s, c in zip(s1_ids, cline): fc.write(s + "\t" + c + "\n")
shutil.copy(old_match[0], f"{WORK}/output/matching_results.tsv")
log("candidate file:", S.height, "pairs,", round(S.height / len(s1_ids), 2), "per Source 1 record, at most",
    S.group_by("s1_row").len()["len"].max())
# every final match must be one of the candidates
m = pd.read_csv(f"{WORK}/output/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
assert (m.source1_entity_id.to_numpy() == s1_ids).all(), "row order differs"
miss = sum(len(set(x.split(",")) - set(c.split(","))) for x, c in zip(m.matched_entity_ids, cline) if x)
log("matches missing from the candidate file:", miss, "(should be 0)")
