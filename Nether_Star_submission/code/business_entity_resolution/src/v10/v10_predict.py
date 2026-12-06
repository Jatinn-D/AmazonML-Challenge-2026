# =====================================================================
# Version 10, step 3: predict the test set, in batches saved to disk (safe to resume), then write both TSVs.
#  Pass 1 (per source, per batch): shortlist + key pairs, features, stage-1 chance. Only candidates with
#          chance >= KEEP_P (top KTOP per business and source) are saved, with the few columns stage 2 needs.
#  Pass 2 (per batch, both sources together): stage-2 chance, then the decision.
# =====================================================================
T0 = time.time()
meta = json.load(open(f"{WORK}/v10_meta.json"))
B1 = lgb.Booster(model_file=f"{WORK}/v10_stage1.txt"); B2 = lgb.Booster(model_file=f"{WORK}/v10_stage2.txt")
F1, F2N = meta["stage1_features"], meta["stage2_features"]
log("stage-1 features", len(F1), "| stage-2 features", len(F2N), "| cut-off", meta["threshold"])
PP = f"{WORK}/parts_v10"; os.makedirs(PP, exist_ok=True)
log("loading test Source 1"); A_full = load(ROOT, "test_source1")
s1_ids = A_full.entity_id.to_numpy()
A = A_full.groupby("country").head(1500).reset_index(drop=True) if SMOKE else A_full
del A_full; gc.collect()
A = add_extra(prepare_extra(prepare(A))); log("prepared", A.shape)
print(A.country.value_counts().to_string())
KA = make_keys(A); log("test S1 keys", KA.height)       # keys of ALL test businesses, so 'how many share a key' is right
row_of = {s: i for i, s in enumerate(s1_ids)}
A_rowid = np.array([row_of[s] for s in A.entity_id], np.int32)
countries = list(A.country.unique())
jobs = {c: list(range(0, int((A.country == c).sum()), BATCH)) for c in countries}

for src, is_s3 in (("test_source2", 0), ("test_source3", 1)):
    todo = [(c, i) for c in countries for i in jobs[c] if not os.path.exists(f"{PP}/{src}_{c}_{i}.parquet")]
    if not todo:
        log(src, "already done"); continue
    log("loading", src); B = load(ROOT, src)
    if SMOKE: B = B.sample(300_000, random_state=0).reset_index(drop=True)
    B = add_extra(prepare_extra(prepare(B))); log("prepared", src, B.shape)
    for country in countries:                 # any country label works, France included
        if not any(c == country for c, _ in todo): continue
        a_rows = np.flatnonzero(A.country.to_numpy() == country)
        Bc = B[B.country == country].reset_index(drop=True)
        idx = Index(Bc, k_unk=K_UNK) if len(Bc) else None
        R = Rarity(Bc) if len(Bc) else None
        KB = make_keys(Bc) if len(Bc) else None
        bids = Bc.entity_id.to_numpy()
        for i in jobs[country]:
            out = f"{PP}/{src}_{country}_{i}.parquet"
            if os.path.exists(out): continue
            rows = a_rows[i:i + BATCH]; Ac = A.iloc[rows].reset_index(drop=True)
            P = idx.query(Ac) if idx is not None else pd.DataFrame({"a": [], "b": []})
            if len(P):
                P = merge_key_pairs(P, key_pairs(KA, KB, rows))
                F = features_v8(P, Ac, Bc, is_s3, R)
                for c in KEY_FEATS + ["from_tfidf"]: F[c] = P[c].to_numpy()
                E = exact_features(P, Ac, Bc)
                for c in EXACT_FEATS: F[c] = E[c].to_numpy()
                del E
                F = features_v10(P, Ac, Bc, F)
                p1 = B1.predict(F[F1].to_numpy(np.float32), num_threads=N_CPU).astype(np.float32)
                D = pd.DataFrame({"s1_row": A_rowid[rows[P.a.to_numpy()]], "cand_id": bids[P.b.to_numpy()], "p1": p1,
                                  "src": np.int8(is_s3), "cname": Bc.name_sk.to_numpy()[P.b.to_numpy()],
                                  "caddr": Bc.addr_sk.to_numpy()[P.b.to_numpy()]})
                for c in S2_KEEP: D[c] = F[c].to_numpy(np.float32)
                n_all = len(D); del F
                D = D[D.p1 >= KEEP_P]
                D = D[D.groupby("s1_row").p1.rank(ascending=False, method="first") <= KTOP]
            else:
                D = pd.DataFrame(columns=["s1_row", "cand_id", "p1", "src", "cname", "caddr"] + S2_KEEP); n_all = 0
            D.reset_index(drop=True).to_parquet(out)
            log(src, country, f"batch {i // BATCH + 1}/{len(jobs[country])}", "shortlist", n_all, "kept", len(D),
                "| elapsed min", round((time.time() - T0) / 60, 1))
            del P, D; gc.collect()
        del idx, R, KB, Bc; free_mem()
    del B; free_mem()
del KA; free_mem()

# ---- pass 2: stage 2 per batch (both sources together), then the decision ----
log("stage 2")
scored = []
for c in countries:
    for i in jobs[c]:
        out = f"{PP}/s2_{c}_{i}.parquet"
        if not os.path.exists(out):
            D = pd.concat([pd.read_parquet(f"{PP}/{s}_{c}_{i}.parquet") for s in ("test_source2", "test_source3")],
                          ignore_index=True)
            if len(D):
                G = stage2_features(D.s1_row.to_numpy(), D.p1.to_numpy(np.float32), D.cname.to_numpy(),
                                    D.caddr.to_numpy(), D.src.to_numpy())
                X2 = pd.concat([G, D[S2_KEEP].reset_index(drop=True)], axis=1)[F2N].to_numpy(np.float32)
                D["p"] = B2.predict(X2, num_threads=N_CPU).astype(np.float32); del G, X2
            else:
                D["p"] = np.zeros(0, np.float32)
            D[["s1_row", "cand_id", "p"]].to_parquet(out); del D; gc.collect()
        scored.append(out)
log("stage 2 done | elapsed min", round((time.time() - T0) / 60, 1))
S = pl.concat([pl.read_parquet(f) for f in scored]).with_columns(pl.col("s1_row").cast(pl.Int32))
ids = pl.DataFrame({"s1_row": np.arange(len(s1_ids), dtype=np.int32), "s1_id": s1_ids.astype(str)})
S.filter(pl.col("p") >= 0.05).join(ids, on="s1_row").select(["s1_id", "cand_id", "p"]) \
    .write_parquet(f"{WORK}/test_scores.parquet")                                        # for the final blend (v14)
del ids
# each Source 2/3 record goes to its single best business, and only if its chance passes the cut-off
best = S.filter(pl.col("p") >= meta["threshold"]).sort("p", descending=True).unique(subset="cand_id", keep="first",
                                                                                       maintain_order=True)
match = best.group_by("s1_row").agg(pl.col("cand_id").sort())
mline = np.full(len(s1_ids), "", dtype=object)
for r, c in zip(match["s1_row"].to_list(), match["cand_id"].to_list()):
    mline[r] = ",".join(c)
cand = S.group_by("s1_row").agg(pl.col("cand_id").unique(maintain_order=True))
cline = np.full(len(s1_ids), "", dtype=object)
for r, c in zip(cand["s1_row"].to_list(), cand["cand_id"].to_list()):
    cline[r] = ",".join(c)
n = int((mline != "").sum()); os.makedirs(f"{WORK}/output", exist_ok=True)
with open(f"{WORK}/output/matching_results.tsv", "w", encoding="utf-8") as fh:
    fh.write("source1_entity_id\tmatched_entity_ids\n")
    for s, m in zip(s1_ids, mline): fh.write(s + "\t" + m + "\n")
with open(f"{WORK}/output/candidate_pairs.tsv", "w", encoding="utf-8") as fh:
    fh.write("source1_entity_id\tcandidate_entity_ids\n")
    for s, c in zip(s1_ids, cline): fh.write(s + "\t" + c + "\n")
log("done:", len(s1_ids), "rows,", n, "with matches,", len(s1_ids) - n, "empty; avg matches",
    round(best.height / len(s1_ids), 2), "| candidates per business", round(S.height / len(s1_ids), 2),
    "| predict minutes", round((time.time() - T0) / 60, 1))
del S, best, match, cand, mline, cline; gc.collect()
