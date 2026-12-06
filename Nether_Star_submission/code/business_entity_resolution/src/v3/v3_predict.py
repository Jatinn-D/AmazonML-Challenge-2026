# ---------- 1. v1 model on every test business, one batch at a time, saved to disk (safe to resume) ----------
PARTS = f"{WORK}/parts_v3"; os.makedirs(PARTS, exist_ok=True)
meta = json.load(open(f"{WORK}/model_v3_meta.json"))
boosters = [lgb.Booster(model_file=f"{WORK}/stage1_{k}.txt") for k in (0, 1)]
blender = lgb.Booster(model_file=f"{WORK}/blender.txt")
for src in ("test_source2", "test_source3"):            # clean both sources first (saved to disk)
    log("cleaning", src); B = load_src(src); log("cleaned", src, B.shape); del B; gc.collect()
log("loading test Source 1"); T = load(ROOT, "test_source1")
if SMOKE: T = T.groupby("country").head(2000).reset_index(drop=True)
t_text = np.array(rec_text(T.business_name, T.business_address), dtype=object)
A = prepare(T); log("prepared", A.shape); del T
print(A.country.value_counts().to_string())
s1_ids = A.entity_id.to_numpy()
for src, is_s3 in (("test_source2", 0), ("test_source3", 1)):
    todo = [(c, i) for c in A.country.unique() for i in range(0, int((A.country == c).sum()), BATCH)
            if not os.path.exists(f"{PARTS}/sel_{src}_{c}_{i}.parquet")]
    if not todo:
        log(src, "already done"); continue
    B = load_src(src).drop(columns=["rn", "ra"])
    if SMOKE: B = B[np.random.default_rng(1).random(len(B)) < 0.25].reset_index(drop=True)
    for country in A.country.unique():                 # any label works, France included
        a_rows = np.flatnonzero(A.country.to_numpy() == country)
        Bc = B[B.country == country].reset_index(drop=True)
        if len(Bc) == 0 or not any(c == country for c, _ in todo): continue
        idx = Index(Bc); bids = Bc.entity_id.to_numpy()
        for i in range(0, len(a_rows), BATCH):
            out = f"{PARTS}/sel_{src}_{country}_{i}.parquet"
            if os.path.exists(out): continue
            rows = a_rows[i:i + BATCH]; Ac = A.iloc[rows].reset_index(drop=True)
            P = idx.query(Ac)
            F = features(P, Ac, Bc, is_s3)[meta["v1_features"]] if len(P) else None
            p = p1_of(boosters, F) if len(P) else np.zeros(0, np.float32)
            s1r = rows[P.a.to_numpy()].astype(np.int32); cid = bids[P.b.to_numpy()]
            k = p >= CE_MINP                            # the rest can never be chosen: not kept
            sel = F[k].reset_index(drop=True) if len(P) else pd.DataFrame(columns=meta["v1_features"])
            sel["s1_row"], sel["cand_id"], sel["p1"], sel["src"] = s1r[k], cid[k], p[k], src
            sel.to_parquet(out)
            log(src, country, f"batch {i // BATCH + 1}/{-(-len(a_rows) // BATCH)}", "pairs", len(P), "kept", int(k.sum()))
            del P, F, p, sel; gc.collect()
        del idx, Bc; gc.collect()
    del B; gc.collect()

# ---------- 2. language model re-checks the best candidates of every business ----------
S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{PARTS}/sel_*.parquet"))], ignore_index=True)
S = S[select_for_ce(S, "s1_row")].reset_index(drop=True)
log("re-check set:", len(S), "pairs,", round(len(S) / len(A), 1), "per business")
tok, cem = ce_load(f"{WORK}/ce_model")
texts = {src: pl.read_parquet(f"{WORK}/clean_{src}.parquet", columns=["entity_id", "rn", "ra"])
         for src in ("test_source2", "test_source3")}
CH = 1_000_000; t0 = time.time()
for i in range(0, len(S), CH):
    out = f"{PARTS}/ce_{i}.npy"
    if os.path.exists(out): continue
    C = S.iloc[i:i + CH]; tb = np.empty(len(C), object)
    for src, tt in texts.items():
        m = (C.src == src).to_numpy()
        if m.any():
            q = C.cand_id.to_numpy()[m]
            t = pl.DataFrame({"entity_id": q, "_i": np.arange(len(q))}).join(tt, on="entity_id", how="left")
            t = t.sort("_i").to_pandas()
            tb[m] = rec_text(t.rn.fillna(""), t.ra.fillna(""))
    np.save(out, ce_score(tok, cem, t_text[C.s1_row.to_numpy()], tb))
    log(f"language model: {min(i + CH, len(S))}/{len(S)} pairs ({(time.time() - t0) / 60:.1f} min)")
del texts; gc.collect()
S["ce"] = np.concatenate([np.load(f"{PARTS}/ce_{i}.npy") for i in range(0, len(S), CH)])

# ---------- 3. final decision and output files ----------
S = add_ctx(S, "s1_row")
S["p"] = (blender.predict(S[meta["blend_features"]].to_numpy(np.float32), num_threads=N_CPU)
          if meta["use_blend"] else S.p1)
match = decide(S[["s1_row", "cand_id", "p"]].rename(columns={"s1_row": "s1_id"}), meta["threshold"])
os.makedirs(f"{WORK}/output", exist_ok=True)
with open(f"{WORK}/output/matching_results.tsv", "w", encoding="utf-8") as fm:
    fm.write("source1_entity_id\tmatched_entity_ids\n")
    for r, s in enumerate(s1_ids):
        fm.write(s + "\t" + ",".join(sorted(match.get(r, ()))) + "\n")
# candidate list = the re-check set (at most CE_TOPK per business): the only pairs the final models decide on
write_candidates(S, s1_ids, f"{WORK}/output/candidate_pairs.tsv")
n = sum(1 for r in range(len(s1_ids)) if match.get(r))
log("done:", len(s1_ids), "rows,", n, "with matches,", len(s1_ids) - n, "empty; avg matches",
    round(sum(len(v) for v in match.values()) / len(s1_ids), 2))
