# ---------------------------------------------------------------------
# PREDICT (v9): every test business, in batches saved to disk (safe to resume), then write both TSVs.
# ---------------------------------------------------------------------
T0 = time.time()
meta = json.load(open(f"{WORK}/v9_meta.json"))
MODELS = [(n, k, load_model(k, f"{WORK}/v9_{n}.{MODEL_EXT[k]}")) for n, k in meta["models"]]
log("models:", [n for n, _, _ in MODELS], "| cut-off", meta["threshold"], "| top-1 rescue", meta["top_threshold"])
PARTS = f"{WORK}/parts_v9"; os.makedirs(PARTS, exist_ok=True)
PARTS1 = f"{WORK}/parts_v9_stage1"; os.makedirs(PARTS1, exist_ok=True)   # stage-1 kept pairs + features
S2ON = bool(meta.get("stage2"))
if S2ON: stage1 = lgb.Booster(model_file=f"{WORK}/v9_stage1.txt")
stage0 = lgb.Booster(model_file=f"{WORK}/v9_stage0.txt") if os.path.exists(f"{WORK}/v9_stage0.txt") else None
EPARTS = f"{WORK}/parts_v9_empty"; os.makedirs(EPARTS, exist_ok=True)   # empty-address records + their matches
d_ = json.load(open(f"{WORK}/v9_dicts.json"))            # v5 word lists learned during training
VOCAB.update(d_["vocab"]); NAME_DICT.update(d_["name_dict"]); SEG_STATE.update(d_["seg_state"]); del d_
log("loading test Source 1"); A_full = load(ROOT, "test_source1")
S1CNT = s1_name_counts(A_full)                           # counted over the whole test Source 1 file
s1_ids = A_full.entity_id.to_numpy()
A = A_full.groupby("country").head(1500).reset_index(drop=True) if SMOKE else A_full
del A_full; gc.collect()
row_of = {s: i for i, s in enumerate(s1_ids)}
A_rowid = np.array([row_of[s] for s in A.entity_id], np.int32); del row_of
A = prep_all(A, S1CNT); log("prepared", A.shape)
print(A.country.value_counts().to_string())
KA = None
for src, is_s3 in (("test_source2", 0), ("test_source3", 1)):
    todo = [(c, i) for c in A.country.unique() for i in range(0, int((A.country == c).sum()), BATCH)
            if not os.path.exists(f"{PARTS1 if S2ON else PARTS}/{src}_{c}_{i}.parquet")]
    todo += [(c, -1) for c in A.country.unique() if not os.path.exists(f"{EPARTS}/E_{src}_{c}.parquet")]
    if not todo:
        log(src, "already done"); continue
    if KA is None:
        KA = make_keys(A); log("S1 keys", KA.height)       # keys of ALL test businesses (competition signals)
    log("loading", src); B = load(ROOT, src)
    if SMOKE: B = B.sample(300_000, random_state=0).reset_index(drop=True)
    for country in A.country.unique():                     # any label works, France included
        a_rows = np.flatnonzero(A.country.to_numpy() == country)
        if not any(c == country for c, _ in todo): continue
        Bc = B[B.country == country].reset_index(drop=True)
        if len(Bc) == 0: continue
        Bc = prep_all(Bc, S1CNT); log("prepared", src, country, Bc.shape)
        Aall = A.iloc[a_rows].reset_index(drop=True); add_freq(Aall, Bc)   # v5: name rarity in this pool
        Bc[Bc.addr_n == ""].reset_index(drop=True).to_parquet(f"{EPARTS}/E_{src}_{country}.parquet")
        noaddr = (Bc.addr_n.to_numpy() == "")
        KB = make_keys(Bc); idx = Index(Bc); R = Rarity(Bc); bids = Bc.entity_id.to_numpy()
        nb = -(-len(a_rows) // BATCH)
        for i in range(0, len(a_rows), BATCH):
            out = f"{PARTS1 if S2ON else PARTS}/{src}_{country}_{i}.parquet"
            if os.path.exists(out): continue
            rows = a_rows[i:i + BATCH]; Ac = Aall.iloc[i:i + BATCH].reset_index(drop=True)
            P = shortlist_v9(idx, Ac, KA, KB, rows)
            n_wide = len(P)
            if stage0 is not None and len(P):        # stage 0: keep the best K0 per business before the slow features
                P = P[top_k(P.a.to_numpy(), stage0.predict(cheap9(P, Ac, Bc), num_threads=N_CPU), K0)].reset_index(drop=True)
            if S2ON:     # stage 1: quick model, keep pairs with p1 >= KEEP_P together with their features
                F = features_v9(P, Ac, Bc, is_s3, R, KA, KB, rows)[meta["features1"]].astype(np.float32) \
                    if len(P) else pd.DataFrame({c: np.zeros(0, np.float32) for c in meta["features1"]})
                p1 = stage1.predict(F.to_numpy(np.float32), num_threads=N_CPU).astype(np.float32) if len(P) \
                    else np.zeros(0, np.float32)
                k = p1 >= KEEP_P; b_ = P.b.to_numpy()[k]
                F = F[k].reset_index(drop=True)
                F["p1_"] = p1[k]; F["s1_row"] = A_rowid[rows[P.a.to_numpy()[k]]]; F["cand_id"] = bids[b_]
                F["noaddr"] = noaddr[b_]; F["cname"] = Bc.name_sk.to_numpy()[b_]; F["caddr"] = Bc.addr_sk.to_numpy()[b_]
                F["s3"] = np.int8(is_s3)
                F.to_parquet(out)
                log(src, country, f"batch {i // BATCH + 1}/{nb}", "pairs", n_wide, "->", len(P), "->", int(k.sum()),
                    "| elapsed min", round((time.time() - T0) / 60, 1))
                del P, F, p1, Ac; free_mem(); continue
            if len(P):
                F = features_v9(P, Ac, Bc, is_s3, R, KA, KB, rows)[meta["features"]].to_numpy(np.float32)
                p = np.mean([predict_model(k, m, F) for _, k, m in MODELS], axis=0).astype(np.float32)
                del F
            else:
                p = np.zeros(0, np.float32)
            pd.DataFrame({"s1_row": A_rowid[rows[P.a.to_numpy()]], "cand_id": bids[P.b.to_numpy()], "p": p,
                          "noaddr": noaddr[P.b.to_numpy()]}).to_parquet(out)
            log(src, country, f"batch {i // BATCH + 1}/{nb}", "pairs", len(P),
                "| elapsed min", round((time.time() - T0) / 60, 1))
            del P, p, Ac; free_mem()
        del idx, R, KB, Bc, Aall; free_mem()
    del B; free_mem()

del KA; free_mem()
if S2ON:   # stage 2: per batch of businesses, both sources together
    for f2 in sorted(glob.glob(f"{PARTS1}/*.parquet")):
        tag = os.path.basename(f2).split("_", 2)[2]           # "<country>_<i>.parquet"
        out = f"{PARTS}/s2_{tag}"
        if os.path.exists(out) or "test_source3_" in f2 and os.path.exists(f2.replace("test_source3_", "test_source2_")):
            continue
        files = [x for x in (f"{PARTS1}/test_source2_{tag}", f"{PARTS1}/test_source3_{tag}") if os.path.exists(x)]
        D = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
        D = D[cap_mask(D.s1_row.to_numpy(), D.p1_.to_numpy())].reset_index(drop=True)   # small final candidate set
        if len(D):
            S = stage2_in_chunks(D.s1_row.to_numpy().astype(np.int64), D.p1_.to_numpy(), D.cname.to_numpy(),
                                 D.caddr.to_numpy(), D.s3.to_numpy())
            X = np.hstack([D[meta["features1"]].to_numpy(np.float32), S.to_numpy(np.float32)])
            p = np.mean([predict_model(k, m, X) for _, k, m in MODELS], axis=0).astype(np.float32); del X, S
        else:
            p = np.zeros(0, np.float32)
        pd.DataFrame({"s1_row": D.s1_row.to_numpy(), "cand_id": D.cand_id.to_numpy(), "p": p,
                      "noaddr": D.noaddr.to_numpy()}).to_parquet(out)
        log("stage 2", tag, "pairs", len(D), "| elapsed min", round((time.time() - T0) / 60, 1)); del D, p; gc.collect()
# empty-address records: searched against ALL test businesses of their country by name, own model (v2 idea)
if not os.path.exists(f"{EPARTS}/emod_pairs.parquet"):
    FEATE = json.load(open(f"{WORK}/v9_emod_feats.json")); ebooster = lgb.Booster(model_file=f"{WORK}/v9_emod.txt")
    Es = []
    for src, is_s3 in (("test_source2", 0), ("test_source3", 1)):
        fs = sorted(glob.glob(f"{EPARTS}/E_{src}_*.parquet"))
        if fs:
            Es.append(emod_pairs(A, pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True), is_s3))
    Es = [e for e in Es if e is not None]
    if Es:
        FE_ = emod_context(pd.concat(Es, ignore_index=True), name_freq(A)); del Es
        pe = ebooster.predict(FE_[FEATE].to_numpy(np.float32), num_threads=N_CPU).astype(np.float32)
        ep = pd.DataFrame({"s1_row": A_rowid[FE_.s1_row.to_numpy()], "cand_id": FE_.cand_id.to_numpy(), "p": pe})
        del FE_
    else:
        ep = pd.DataFrame({"s1_row": np.zeros(0, np.int32), "cand_id": np.zeros(0, object), "p": np.zeros(0, np.float32)})
    ep.to_parquet(f"{EPARTS}/emod_pairs.parquet"); log("empty-address pairs", len(ep)); del ep; gc.collect()

# scores of every test pair with p >= 0.05, for Version 14's blend (s1_id, cand_id, p)
_sc = pl.scan_parquet(f"{PARTS}/*.parquet")
if meta.get("emod_threshold") is not None:
    _sc = _sc.filter(~pl.col("noaddr"))
_sc = pl.concat([_sc.select(["s1_row", "cand_id", "p"]).filter(pl.col("p") >= 0.05).collect(),
                 pl.read_parquet(f"{EPARTS}/emod_pairs.parquet").select(["s1_row", "cand_id", "p"])
                   .filter(pl.col("p") >= 0.05).cast({"s1_row": pl.Int32, "p": pl.Float32})], how="vertical_relaxed")
_sc.with_columns(pl.Series("s1_id", s1_ids[_sc["s1_row"].to_numpy()])).select(
    ["s1_id", "cand_id", pl.col("p").cast(pl.Float32)]).write_parquet(f"{WORK}/test_scores.parquet")
log("test_scores.parquet written:", _sc.height, "pairs"); del _sc; gc.collect()

log("combining batches (low-memory)")
del A; free_mem()
# 1) final matches: each S2/S3 record goes to its best business only; top-1 rescue for businesses left empty
te = meta.get("emod_threshold")
main = pl.scan_parquet(f"{PARTS}/*.parquet")
if te is not None:
    main = main.filter(~pl.col("noaddr"))              # empty-address records are decided by their own model
best = decide_polars(main.select(["s1_row", "cand_id", "p"]), meta["threshold"], meta["top_threshold"])
if te is not None:
    eb = (pl.read_parquet(f"{EPARTS}/emod_pairs.parquet").sort("p", descending=True)
          .unique(subset="cand_id", keep="first").filter(pl.col("p") >= te))
    eb = eb.filter(~pl.col("cand_id").is_in(best["cand_id"].implode()))
    best = pl.concat([best, eb.select(best.columns).cast(best.schema)])
    log("empty-address matches added", eb.height)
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
# 2) candidate list (the shortlist), one batch at a time
cline = np.full(len(s1_ids), "", dtype=object)
for f in sorted(glob.glob(f"{PARTS}/*.parquet")) + [f"{EPARTS}/emod_pairs.parquet"]:
    g = pl.read_parquet(f, columns=["s1_row", "cand_id", "p"])
    if f.endswith("emod_pairs.parquet"):       # empty-address records: only the few likely ones per business
        g = g.filter(pl.col("p") >= KEEP_P).sort("p", descending=True).with_columns(
            pl.int_range(pl.len()).over("s1_row").alias("r_"))
        g = g.filter((pl.col("r_") < MAX_CAND_E) | (pl.col("p") >= (te if te is not None else 2.0)))  # matches stay in
    g = g.select(["s1_row", "cand_id"]).group_by("s1_row").agg(pl.col("cand_id").unique(maintain_order=True))
    for r, c in zip(g["s1_row"].to_list(), g["cand_id"].to_list()):
        cline[r] = (cline[r] + "," if cline[r] else "") + ",".join(c)
    del g; gc.collect()
cline = np.array([",".join(dict.fromkeys(c.split(","))) if c else c for c in cline], dtype=object)  # no repeats
with open(f"{WORK}/output/candidate_pairs.tsv", "w", encoding="utf-8") as fh:
    fh.write("source1_entity_id\tcandidate_entity_ids\n")
    for s, c in zip(s1_ids, cline):
        fh.write(s + "\t" + c + "\n")
log("candidate file written | candidates per S1", round(sum(c.count(",") + 1 for c in cline if c) / len(s1_ids), 2))
del cline; gc.collect()
