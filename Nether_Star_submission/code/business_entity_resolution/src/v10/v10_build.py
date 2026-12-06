# =====================================================================
# Version 10, step 1: build the training table.
# Shortlist = v1 TF-IDF shortlist + v7 key pairs. Features = v1 + v8 (rarity, sound codes, ranks)
# + v7 (key hits, house-number and legal-form checks) + v10 fixes (added in features_v10).
# Every block is saved to disk (WORK/v10_parts) so memory stays low and a re-run skips finished blocks.
# Also saves the raw text of the held-out businesses and their candidates, for the error analysis.
# =====================================================================
PARTS = f"{WORK}/v10_parts"; os.makedirs(PARTS, exist_ok=True)
T0 = time.time()
log("loading train Source 1 + ground truth")
s1 = load(ROOT, "train_source1"); gt = load(ROOT, "train_ground_truth")
truth = {r.source1_entity_id: set(x for x in r.matched_entity_ids.split(",") if x) for r in gt.itertuples()}
# v10 cleaning: learn the Indian-script word list and the address-part -> state list from the training pairs
DICTS = f"{WORK}/v10_dicts.json"
if not os.path.exists(DICTS):
    parts = []
    for src in ("train_source2", "train_source3"):
        B = load(ROOT, src)
        keep = B.business_name.str.contains(_INDIC.pattern, regex=True).to_numpy() | \
               np.concatenate(_pool_map(_no_state, B.business_address.tolist()))
        parts.append(B[keep].reset_index(drop=True)); del B; gc.collect()
    nd, sd = learn_dicts(s1, gt, parts); del parts; gc.collect()
    json.dump({"name_dict": nd, "seg_state": sd}, open(DICTS, "w"), ensure_ascii=False)
D = json.load(open(DICTS)); NAME_DICT.update(D["name_dict"]); SEG_STATE.update(D["seg_state"])
log("learned words:", len(NAME_DICT), "| learned address parts -> state:", len(SEG_STATE))
del gt; gc.collect()
if SMOKE: s1 = s1.sample(60_000, random_state=5).reset_index(drop=True)
samp = s1.sample(min(4000 if SMOKE else N_TRAIN_S1, len(s1)), random_state=0).index.to_numpy()   # same 150k as v1/v7/v8
RAW1 = s1.iloc[samp][["entity_id", "business_name", "business_address", "country"]].reset_index(drop=True)
S1 = add_extra(prepare_extra(prepare(s1))); del s1; gc.collect(); log("prepared all train S1", S1.shape)
KA = make_keys(S1).filter(pl.col("row").is_in(samp)); log("S1 keys", KA.height)
A = S1.iloc[samp].reset_index(drop=True); del S1; free_mem()
rng = np.random.default_rng(42)
val_ids = set(rng.choice(A.entity_id.to_numpy(), int(0.2 * len(A)), replace=False))              # same 30k as v1
json.dump({"vt": {s: sorted(truth[s]) for s in val_ids}, "n_s1": len(A),
           "all_true": sum(len(truth[s]) for s in A.entity_id)}, open(f"{PARTS}/val.json", "w"))
A.assign(business_name=RAW1.business_name.to_numpy(), business_address=RAW1.business_address.to_numpy()) \
    .to_parquet(f"{PARTS}/text_s1.parquet")                                        # cleaned + raw text, for analysis
want_val = set().union(*(truth[s] for s in val_ids))

for src, is_s3 in (("train_source2", 0), ("train_source3", 1)):
    if os.path.exists(f"{PARTS}/{src}.done"):
        log(src, "already done"); continue
    log("loading", src); B = load(ROOT, src)
    if SMOKE:
        want = set().union(*(truth[s] for s in A.entity_id))
        B = pd.concat([B[B.entity_id.isin(want)], B.sample(200_000, random_state=0)]).drop_duplicates("entity_id")
        B = B.reset_index(drop=True)
    RAWB = B[["entity_id", "business_name", "business_address", "country"]].copy()
    B = add_extra(prepare_extra(prepare(B))); log("prepared", src, B.shape)
    keep_rows = set()
    for country in A.country.unique():
        sel = (A.country == country).to_numpy()
        Ac = A[sel].reset_index(drop=True); Bc = B[B.country == country].reset_index(drop=True)
        if len(Ac) == 0 or len(Bc) == 0: continue
        P = Index(Bc, k_unk=K_UNK).query(Ac)
        KB = make_keys(Bc)
        P = merge_key_pairs(P, key_pairs(KA, KB, samp[sel])); del KB
        R = Rarity(Bc); F = features_v8(P, Ac, Bc, is_s3, R); del R
        for c in KEY_FEATS + ["from_tfidf"]:
            F[c] = P[c].to_numpy()
        E = exact_features(P, Ac, Bc)
        for c in EXACT_FEATS:
            F[c] = E[c].to_numpy()
        del E
        F = features_v10(P, Ac, Bc, F)
        m = pd.DataFrame({"s1_id": Ac.entity_id.to_numpy()[P.a], "cand_id": Bc.entity_id.to_numpy()[P.b]})
        m["label"] = np.array([c in truth.get(s, ()) for s, c in zip(m.s1_id, m.cand_id)], np.int8)
        m["src"] = np.int8(is_s3); m["country"] = country
        keep_rows |= set(m.cand_id)
        F.astype(np.float32).to_parquet(f"{PARTS}/X_{src}_{country}.parquet")
        m.to_parquet(f"{PARTS}/M_{src}_{country}.parquet")
        log(src, country, "pairs", len(m), "true", int(m.label.sum()), "| features", F.shape[1],
            "| minutes", round((time.time() - T0) / 60, 1))
        del Ac, Bc, P, F, m; free_mem()
    keep_rows |= want_val
    k = B.entity_id.isin(keep_rows).to_numpy()
    B[k].assign(business_name=RAWB.business_name.to_numpy()[k], business_address=RAWB.business_address.to_numpy()[k]) \
        .to_parquet(f"{PARTS}/text_{src}.parquet")                                  # text of every candidate, for analysis
    open(f"{PARTS}/{src}.done", "w").close()
    del B, RAWB; free_mem()
del KA, A; free_mem()
log("training table built | minutes", round((time.time() - T0) / 60, 1))
