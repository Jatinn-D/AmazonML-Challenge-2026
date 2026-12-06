# ---------------------------------------------------------------------
# TRAIN: build pairs + features for 150k training businesses, train 3 boosting models,
# measure each one and their blend on 20% held-out businesses (the same ones v1 used).
# ---------------------------------------------------------------------
T0 = time.time()
if not os.path.exists(f"{WORK}/v8_cache.json"):      # features are cached on disk; a re-run skips this part
    log("loading train Source 1 + ground truth")
    s1 = load(ROOT, "train_source1"); gt = load(ROOT, "train_ground_truth")
    s1 = s1.sample(4000 if SMOKE else N_TRAIN_S1, random_state=0).reset_index(drop=True)
    truth = {r.source1_entity_id: set(x for x in r.matched_entity_ids.split(",") if x) for r in gt.itertuples()}
    del gt; gc.collect()
    A = prepare_extra(prepare(s1)); log("prepared S1 sample", A.shape)
    feats, metas = [], []
    for src, is_s3 in (("train_source2", 0), ("train_source3", 1)):
        log("loading", src); B = load(ROOT, src)
        if SMOKE:   # keep the true matches of the sample + 200k random records, so the shortlist still has look-alikes
            want = set().union(*(truth[s] for s in A.entity_id))
            B = pd.concat([B[B.entity_id.isin(want)], B.sample(200_000, random_state=0)]).drop_duplicates("entity_id")
            B = B.reset_index(drop=True)
        B = prepare_extra(prepare(B)); log("prepared", src, B.shape)
        for country in A.country.unique():
            Ac = A[A.country == country].reset_index(drop=True); Bc = B[B.country == country].reset_index(drop=True)
            if len(Ac) == 0 or len(Bc) == 0: continue
            P = Index(Bc).query(Ac); R = Rarity(Bc); log(src, country, "pairs", len(P))
            F = features_v8(P, Ac, Bc, is_s3, R); del R
            m = pd.DataFrame({"s1_id": Ac.entity_id.to_numpy()[P.a], "cand_id": Bc.entity_id.to_numpy()[P.b]})
            m["label"] = [c in truth.get(s, ()) for s, c in zip(m.s1_id, m.cand_id)]
            fp = f"{WORK}/v8_feat_{len(feats)}.parquet"; F.to_parquet(fp)   # parked on disk to keep memory free
            feats.append((fp, len(F))); metas.append(m); log(src, country, "features done", F.shape)
            del Ac, Bc, P, F, m; gc.collect()          # Bc still points at B's text; free it before the next source
        del B; gc.collect()
    M = pd.concat(metas, ignore_index=True); del metas; gc.collect()
    FEATS = list(pd.read_parquet(feats[0][0]).columns)
    y_all = M.label.to_numpy().astype(np.int8)
    all_true = sum(len(truth[s]) for s in A.entity_id)
    log("pairs", len(M), "per S1", round(len(M) / len(A), 1), "| shortlist recall", round(y_all.sum() / all_true, 4),
        "| features", len(FEATS))

    # held-out businesses: same random choice as v1 (seed 42, 20%)
    rng = np.random.default_rng(42)
    val_ids = set(rng.choice(A.entity_id.to_numpy(), int(0.2 * len(A)), replace=False))
    iv = M.s1_id.isin(val_ids).to_numpy()
    perm = np.r_[np.flatnonzero(~iv), np.flatnonzero(iv)]; n_tr = int((~iv).sum())
    dest = np.empty(len(perm), np.int64); dest[perm] = np.arange(len(perm))
    Xn = np.lib.format.open_memmap(f"{WORK}/v8_X.npy", "w+", np.float32, (len(perm), len(FEATS)))  # on disk, training rows first
    o = 0
    while feats:                                                   # move piece by piece, so memory is not doubled
        fp, n = feats.pop(0); F = pd.read_parquet(fp)
        Xn[dest[o:o + n]] = F[FEATS].to_numpy(np.float32); o += n; del F; os.remove(fp); gc.collect()
    del dest; Xn.flush(); del Xn; gc.collect()
    np.save(f"{WORK}/v8_y.npy", y_all[perm])
    M.iloc[perm[n_tr:]][["s1_id", "cand_id"]].reset_index(drop=True).to_parquet(f"{WORK}/v8_Mv.parquet")
    json.dump({"FEATS": FEATS, "n_tr": n_tr, "vt": {s: sorted(truth[s]) for s in val_ids}}, open(f"{WORK}/v8_cache.json", "w"))
    del M, truth, A; gc.collect()

C = json.load(open(f"{WORK}/v8_cache.json")); FEATS, n_tr = C["FEATS"], C["n_tr"]
vt = {s: set(v) for s, v in C["vt"].items()}; vl = list(vt); del C
Xn = np.load(f"{WORK}/v8_X.npy", mmap_mode="r")        # read from disk on demand, so it does not fill the memory
y = np.load(f"{WORK}/v8_y.npy"); Mv = pd.read_parquet(f"{WORK}/v8_Mv.parquet")
log("features ready:", Xn.shape, "| minutes so far", round((time.time() - T0) / 60, 1))
Xtr, ytr, Xva, yva = Xn[:n_tr], y[:n_tr], Xn[n_tr:], y[n_tr:]
log("baseline all-empty", round(macro_f05({}, vt, vl), 4))
log("ceiling (perfect model on this shortlist)",
    round(macro_f05(Mv[yva == 1].groupby("s1_id").cand_id.apply(set).to_dict(), vt, vl), 4))
GRID = np.round(np.arange(0.30, 0.901, 0.025), 3)

def best_cut(p, label):
    pv = Mv.assign(p=p)
    res = [(t, macro_f05(decide(pv, t), vt, vl)) for t in GRID]
    t, s = max(res, key=lambda r: r[1])
    log(f"BEST val F0.5 [{label}] = {s:.4f} at cut-off {t}")
    return float(t), float(s)

PV, RESULTS, ROUNDS = {}, {}, {}
for name, kind, params in MODEL_SPECS:
    t1 = time.time(); log("training", name)
    m, n = fit_model(kind, params, Xtr, ytr, Xva, yva, MAX_ROUNDS)
    PV[name] = predict_model(kind, m, Xva); ROUNDS[name] = n
    log(name, "trees", n, "| minutes", round((time.time() - t1) / 60, 1))
    RESULTS[name] = best_cut(PV[name], name)
    if not REFIT:
        save_model(kind, m, f"{WORK}/v8_{name}.{MODEL_EXT[kind]}")
    del m; gc.collect()

# blends: the average of all models, and the average of the 2 best (in case one model drags the others down)
order = sorted(PV, key=lambda k: -RESULTS[k][1])
cands = {"blend_all": list(PV), "blend_top2": order[:2], "best_single": order[:1]}
for lab, members in cands.items():
    RESULTS[lab] = best_cut(np.mean([PV[k] for k in members], axis=0), f"{lab}: {'+'.join(members)}")
choice = max(cands, key=lambda k: RESULTS[k][1])
USE, CUT = cands[choice], RESULTS[choice][0]
log(f"FINAL choice: {choice} = {'+'.join(USE)}, cut-off {CUT}, val F0.5 {RESULTS[choice][1]:.4f} (v1 was 0.9529)")

# Smaller candidate list (organisers rank a smaller candidate set per business higher):
# keep only each business's top-K candidates by the blended chance, across Source 2 and 3 together.
pb = np.mean([PV[k] for k in USE], axis=0); np.save(f"{WORK}/v8_val_p.npy", pb)
del PV; gc.collect()
top_k_report(Mv, pb, yva, vt, vl, CUT)

if REFIT:   # retrain the chosen models on all 150k businesses with the tree counts found above
    for name, kind, params in MODEL_SPECS:
        if name not in USE: continue
        t1 = time.time(); log("refit on all training businesses:", name, ROUNDS[name], "trees")
        m, _ = fit_model(kind, params, Xn, y, None, None, MAX_ROUNDS, n_rounds=ROUNDS[name])
        save_model(kind, m, f"{WORK}/v8_{name}.{MODEL_EXT[kind]}"); del m; gc.collect()
        log("refit done", name, "| minutes", round((time.time() - t1) / 60, 1))
json.dump({"k_cand": K_CAND, "features": FEATS, "models": [(n, k) for n, k, _ in MODEL_SPECS if n in USE], "threshold": CUT,
           "choice": choice, "results": RESULTS, "rounds": ROUNDS},
          open(f"{WORK}/v8_meta.json", "w"), indent=1)
del Xn, Xtr, Xva, y; gc.collect()
log("training finished | total minutes", round((time.time() - T0) / 60, 1))
