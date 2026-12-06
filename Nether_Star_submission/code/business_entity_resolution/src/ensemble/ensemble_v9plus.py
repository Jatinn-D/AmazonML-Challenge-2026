# Final ensemble ("v9 plus agreement").
# Keeps every match of the main model (v9). Adds a match only when at least 2 of the
# other three models (v3, v8, v10) agree on it (France, which has no training labels: all 3),
# and only if v9 did not already give that Source 2/3 record to another business.
# Checked on the 30k held-out training businesses: v9 0.9805 -> ensemble 0.9813.
#
# Usage:
#   python3 ensemble_v9plus.py <test_source1.tsv> <v9_out_dir> <v3_out_dir> <v8_out_dir> <v10_out_dir> <output_dir>
# Each *_out_dir holds that model's matching_results.tsv; v9_out_dir also holds its candidate_pairs.tsv.
import os, sys
import polars as pl

S1, D9, D3, D8, D10, OUT = sys.argv[1:7]


def read_tsv(path, **kw):
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0, **kw).fill_null("")


def pairs(folder, name, col="matched_entity_ids", fname="matching_results.tsv"):
    """Read an answer file and return (all S1 ids, one row per (S1, matched record))."""
    df = read_tsv(f"{folder}/{fname}")
    long = (df.filter(pl.col(col) != "")
              .with_columns(pl.col(col).str.split(","))
              .explode(col).rename({col: "cand_id"})
              .filter(pl.col("cand_id") != "")
              .with_columns(pl.lit(name).alias("v")))
    return df["source1_entity_id"], long


ids, p9 = pairs(D9, "v9")
others = pl.concat([pairs(d, n)[1] for d, n in ((D3, "v3"), (D8, "v8"), (D10, "v10"))])
country = read_tsv(S1, columns=["entity_id", "country"]).rename({"entity_id": "source1_entity_id"})

# votes from the three other models; France needs all 3, other countries 2
agree = others.group_by(["source1_entity_id", "cand_id"]).len().join(country, on="source1_entity_id")
agree = agree.filter(pl.col("len") >= pl.when(pl.col("country") == "France").then(3).otherwise(2))
new = agree.join(p9, on=["source1_entity_id", "cand_id"], how="anti")      # not already a v9 match
new = new.join(p9.select("cand_id"), on="cand_id", how="anti")             # record not used by v9 elsewhere
new = new.sort("len", descending=True).unique("cand_id", keep="first")     # each record goes to one business
print("v9 matches", p9.height, "| added", new.height)

# final matches = v9 + added
allp = pl.concat([p9.select("source1_entity_id", "cand_id"), new.select("source1_entity_id", "cand_id")])
m = allp.group_by("source1_entity_id").agg(pl.col("cand_id").sort().str.join(",").alias("matched_entity_ids"))
res = pl.DataFrame({"source1_entity_id": ids}).join(m, on="source1_entity_id", how="left").fill_null("")

# candidate set = v9's candidate set + the added pairs (so every final match is a candidate)
_, c9 = pairs(D9, "v9", col="candidate_entity_ids", fname="candidate_pairs.tsv")
allc = pl.concat([c9.select("source1_entity_id", "cand_id"), new.select("source1_entity_id", "cand_id")]).unique()
mc = allc.group_by("source1_entity_id").agg(pl.col("cand_id").str.join(",").alias("candidate_entity_ids"))
cand = pl.DataFrame({"source1_entity_id": ids}).join(mc, on="source1_entity_id", how="left").fill_null("")

os.makedirs(OUT, exist_ok=True)
res.write_csv(f"{OUT}/matching_results.tsv", separator="\t", quote_style="never")
cand.write_csv(f"{OUT}/candidate_pairs.tsv", separator="\t", quote_style="never")
print("rows", res.height, "| empty", int((res["matched_entity_ids"] == "").sum()))
