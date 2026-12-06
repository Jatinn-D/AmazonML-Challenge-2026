# ---------------------------------------------------------------------
# PREDICT: every test business, in batches saved to disk (safe to resume), then write both TSVs.
# ---------------------------------------------------------------------
T0 = time.time()
meta = json.load(open(f"{WORK}/v8_meta.json"))
MODELS = [(n, k, load_model(k, f"{WORK}/v8_{n}.{MODEL_EXT[k]}")) for n, k in meta["models"]]
log("models:", [n for n, _, _ in MODELS], "| cut-off", meta["threshold"])
PARTS = f"{WORK}/parts_v8"; os.makedirs(PARTS, exist_ok=True)
log("loading test Source 1"); A_full = load(ROOT, "test_source1")
s1_ids = A_full.entity_id.to_numpy()
A = A_full.groupby("country").head(1500).reset_index(drop=True) if SMOKE else A_full
del A_full; gc.collect()
A = prepare_extra(prepare(A)); log("prepared", A.shape)
print(A.country.value_counts().to_string())
row_of = {s: i for i, s in enumerate(s1_ids)}
A_rowid = np.array([row_of[s] for s in A.entity_id], np.int32)
for src, is_s3 in (("test_source2", 0), ("test_source3", 1)):
    todo = [(c, i) for c in A.country.unique() for i in range(0, int((A.country == c).sum()), BATCH)
            if not os.path.exists(f"{PARTS}/{src}_{c}_{i}.parquet")]
    if not todo:
        log(src, "already done"); continue
    log("loading", src); B = load(ROOT, src)
    if SMOKE: B = B.sample(300_000, random_state=0).reset_index(drop=True)
    B = prepare_extra(prepare(B)); log("prepared", src, B.shape)
    for country in A.country.unique():                 # any label works, France included
        a_rows = np.flatnonzero(A.country.to_numpy() == country)
        Bc = B[B.country == country].reset_index(drop=True)
        if len(Bc) == 0 or not any(c == country for c, _ in todo): continue
        idx = Index(Bc); R = Rarity(Bc); bids = Bc.entity_id.to_numpy()
        nb = -(-len(a_rows) // BATCH)
        for i in range(0, len(a_rows), BATCH):
            out = f"{PARTS}/{src}_{country}_{i}.parquet"
            if os.path.exists(out): continue
            rows = a_rows[i:i + BATCH]; Ac = A.iloc[rows].reset_index(drop=True)
            P = idx.query(Ac)
            if len(P):
                F = features_v8(P, Ac, Bc, is_s3, R)[meta["features"]].to_numpy(np.float32)
                p = np.mean([predict_model(k, m, F) for _, k, m in MODELS], axis=0).astype(np.float32)
                del F
            else:
                p = np.zeros(0, np.float32)
            pd.DataFrame({"s1_row": A_rowid[rows[P.a.to_numpy()]], "cand_id": bids[P.b.to_numpy()], "p": p}) \
                .to_parquet(out)
            log(src, country, f"batch {i // BATCH + 1}/{nb}", "pairs", len(P),
                "| elapsed min", round((time.time() - T0) / 60, 1))
            del P, p; gc.collect()
        del idx, R, Bc; gc.collect()
    del B; gc.collect()

log("combining batches (low-memory)")
del A; gc.collect()
K = meta.get("k_cand", K_CAND)
# 1) per batch: join Source 2 + Source 3 candidates of the same businesses and keep each business's top K
kept = []
for key in sorted({os.path.basename(f).split("_", 2)[2] for f in glob.glob(f"{PARTS}/*.parquet")}):
    g = pl.concat([pl.read_parquet(f) for f in glob.glob(f"{PARTS}/test_source[23]_{key}")])
    g = g.filter(pl.col("p").rank("ordinal", descending=True).over("s1_row") <= K)
    kept.append(g); del g
kept = pl.concat(kept); gc.collect()
log("final candidate list:", kept.height, "pairs,", round(kept.height / len(s1_ids), 1), "per business (top", K, ")")
# 2) final matches: above the cut-off, and each S2/S3 record goes to its best S1 only
best = (kept.filter(pl.col("p") >= meta["threshold"]).sort("p", descending=True)
        .unique(subset="cand_id", keep="first", maintain_order=True))
match = best.group_by("s1_row").agg(pl.col("cand_id").sort())
mline = np.full(len(s1_ids), "", dtype=object)
for r, c in zip(match["s1_row"].to_list(), match["cand_id"].to_list()):
    mline[r] = ",".join(c)
n = int((mline != "").sum()); n_links = best.height; del best, match; gc.collect()
os.makedirs(f"{WORK}/output", exist_ok=True)
with open(f"{WORK}/output/matching_results.tsv", "w", encoding="utf-8") as fh:
    fh.write("source1_entity_id\tmatched_entity_ids\n")
    for s, m in zip(s1_ids, mline):
        fh.write(s + "\t" + m + "\n")
log("done:", len(s1_ids), "rows,", n, "with matches,", len(s1_ids) - n, "empty; avg matches",
    round(n_links / len(s1_ids), 2), "| predict minutes", round((time.time() - T0) / 60, 1))
del mline; gc.collect()
# 3) candidate file: each business's kept candidates, most likely first
cand = kept.sort("p", descending=True).group_by("s1_row", maintain_order=True).agg(pl.col("cand_id"))
cline = np.full(len(s1_ids), "", dtype=object)
for r, c in zip(cand["s1_row"].to_list(), cand["cand_id"].to_list()):
    cline[r] = ",".join(c)
del cand, kept; gc.collect()
with open(f"{WORK}/output/candidate_pairs.tsv", "w", encoding="utf-8") as fh:
    fh.write("source1_entity_id\tcandidate_entity_ids\n")
    for s, c in zip(s1_ids, cline):
        fh.write(s + "\t" + c + "\n")
del cline; gc.collect()
log("candidate file written")
