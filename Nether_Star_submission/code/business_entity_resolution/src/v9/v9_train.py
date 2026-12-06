# ---------------------------------------------------------------------
# TRAIN (v9). Same 150k training businesses and the same 30k held-out check businesses as v1/v8,
# so "BEST val F0.5" compares directly (v1 0.9529, v7 0.9647, v8 0.9673).
# Step A builds shortlist + features block by block and parks every block on disk (resumable).
# Step B trains the boosting models, measures each one and their blends, picks the best decision rule.
# ---------------------------------------------------------------------
T0 = time.time()
TRAIN_PARTS = f"{WORK}/train_parts_v9"; os.makedirs(TRAIN_PARTS, exist_ok=True)
if not os.path.exists(f"{WORK}/v9_cache.json"):
    log("loading train Source 1 + ground truth + test Source 1 names")
    s1 = load(ROOT, "train_source1"); gt = load(ROOT, "train_ground_truth")
    # v5 word lists, learned from the provided files only: website-name splitting, Indian-script words and states
    VOCAB.update(learn_vocab([s1.business_name, load(ROOT, "test_source1").business_name]))
    indic = []
    for src in ("train_source2", "train_source3"):
        raw = load(ROOT, src)
        m_ = raw.business_name.str.contains(r"[ऀ-ൿ]", regex=True) | \
             raw.business_address.str.contains(r"[ऀ-ൿ]", regex=True)
        indic.append(raw[m_].copy()); del raw, m_; gc.collect()
    nd, sd = learn_dicts(s1, gt, indic); del indic
    NAME_DICT.update(nd); SEG_STATE.update(sd)
    json.dump({"vocab": VOCAB, "name_dict": NAME_DICT, "seg_state": SEG_STATE}, open(f"{WORK}/v9_dicts.json", "w"))
    log("word lists:", len(VOCAB), "vocabulary,", len(NAME_DICT), "Indian-script words,", len(SEG_STATE), "state names")
    truth = {r.source1_entity_id: set(x for x in r.matched_entity_ids.split(",") if x) for r in gt.itertuples()}
    del gt; gc.collect()
    samp = s1.sample(4000 if SMOKE else min(N_TRAIN_S1, len(s1)), random_state=0).index.to_numpy()  # same sample as v1
    if SMOKE:        # smaller Source 1 table for the key counts (the code path is the same)
        keep = np.union1d(samp, s1.sample(100_000, random_state=1).index.to_numpy())
        s1 = s1.loc[keep]; samp = np.searchsorted(keep, samp); s1 = s1.reset_index(drop=True)
    S1CNT = s1_name_counts(s1)                             # how many train businesses carry each name (v5)
    S1 = prep_all(s1, S1CNT); del s1; gc.collect(); log("prepared all train S1", S1.shape)
    S1.to_parquet(f"{WORK}/v9_S1.parquet")                # kept for the empty-address matcher
    KA = make_keys(S1); log("S1 keys (all businesses, for key counts and competition)", KA.height)
    A = S1.iloc[samp].reset_index(drop=True); del S1; free_mem()
    A_s1row = samp.astype(np.int64)                      # row of each sampled business in the full S1 table
    log("prepared S1 sample", A.shape)
    want = set().union(*(truth[s] for s in A.entity_id)) if SMOKE else None
    for src, is_s3 in (("train_source2", 0), ("train_source3", 1)):
        if os.path.exists(f"{TRAIN_PARTS}/{src}.done"):
            log(src, "already done"); continue
        log("loading", src); B = load(ROOT, src)
        if SMOKE:   # keep the true matches of the sample + 200k random records, so the shortlist still has look-alikes
            B = pd.concat([B[B.entity_id.isin(want)], B.sample(200_000, random_state=0)]).drop_duplicates("entity_id")
            B = B.reset_index(drop=True)
        for country in A.country.unique():
            sel = (A.country == country).to_numpy()
            Ac = A[sel].reset_index(drop=True)
            if len(Ac) == 0 or not (B.country == country).any(): continue
            Bc = prep_all(B[B.country == country].reset_index(drop=True), S1CNT)
            add_freq(Ac, Bc)                                   # v5: name rarity in this candidate pool
            log("prepared", src, country, Bc.shape)
            Bc[Bc.addr_n == ""].reset_index(drop=True).to_parquet(f"{TRAIN_PARTS}/E_{src}_{country}.parquet")
            KB = make_keys(Bc)
            P = shortlist_v9(Index(Bc), Ac, KA, KB, A_s1row[sel]); free_mem()
            R = Rarity(Bc)
            F = features_v9(P, Ac, Bc, is_s3, R, KA, KB, A_s1row[sel]); del R
            m = pd.DataFrame({"s1_id": Ac.entity_id.to_numpy()[P.a], "cand_id": Bc.entity_id.to_numpy()[P.b]})
            m["label"] = [c in truth.get(s, ()) for s, c in zip(m.s1_id, m.cand_id)]
            m["cname"] = Bc.name_sk.to_numpy()[P.b]; m["caddr"] = Bc.addr_sk.to_numpy()[P.b]   # for stage 2
            log(src, country, "pairs", len(P), "| only from keys", int((P.from_tfidf == 0).sum()),
                "| true", int(m.label.sum()), "| features", F.shape[1])
            F.astype(np.float32).to_parquet(f"{TRAIN_PARTS}/X_{src}_{country}.parquet")
            m.to_parquet(f"{TRAIN_PARTS}/M_{src}_{country}.parquet")
            del Ac, Bc, KB, P, F, m; free_mem()
        open(f"{TRAIN_PARTS}/{src}.done", "w").close()
        del B; free_mem()
    del KA; free_mem()

    # ---- all blocks -> one on-disk matrix, training rows first, held-out rows last ----
    json.dump({"samp": samp.tolist()}, open(f"{WORK}/v9_samp.json", "w"))
    blocks = sorted(glob.glob(f"{TRAIN_PARTS}/X_*.parquet"))
    M = pd.concat([pd.read_parquet(f.replace("/X_", "/M_"), columns=["s1_id", "cand_id", "label"]) for f in blocks],
                  ignore_index=True)
    FEATS = list(pd.read_parquet(blocks[0]).columns)
    y_all = M.label.to_numpy().astype(np.int8)
    all_true = sum(len(truth[s]) for s in A.entity_id)
    log("pairs", len(M), "per S1", round(len(M) / len(A), 1), "| shortlist recall", round(y_all.sum() / all_true, 4),
        "| features", len(FEATS))
    rng = np.random.default_rng(42)
    val_ids = set(rng.choice(A.entity_id.to_numpy(), int(0.2 * len(A)), replace=False))   # same as v1
    iv = M.s1_id.isin(val_ids).to_numpy()
    perm = np.r_[np.flatnonzero(~iv), np.flatnonzero(iv)]; n_tr = int((~iv).sum())
    dest = np.empty(len(perm), np.int64); dest[perm] = np.arange(len(perm))
    Xn = np.lib.format.open_memmap(f"{WORK}/v9_X.npy", "w+", np.float32, (len(perm), len(FEATS)))
    o = 0
    for fp in blocks:                                      # piece by piece, so memory is not doubled
        F = pd.read_parquet(fp)[FEATS].to_numpy(np.float32); n = len(F)
        Xn[dest[o:o + n]] = F; o += n; del F; gc.collect()
    del dest; Xn.flush(); del Xn; gc.collect()
    np.save(f"{WORK}/v9_y.npy", y_all[perm])
    M.iloc[perm[n_tr:]][["s1_id", "cand_id"]].reset_index(drop=True).to_parquet(f"{WORK}/v9_Mv.parquet")
    json.dump({"FEATS": FEATS, "n_tr": n_tr, "vt": {s: sorted(truth[s]) for s in val_ids}},
              open(f"{WORK}/v9_cache.json", "w"))
    del M, truth, A; free_mem()
    log("features built | minutes", round((time.time() - T0) / 60, 1))

# ---- Step E: empty-address matcher (v2 idea): every such record vs ALL train businesses of its country ----
if not os.path.exists(f"{WORK}/v9_emod_oof.parquet"):
    t1 = time.time()
    S1 = pd.read_parquet(f"{WORK}/v9_S1.parquet"); NF = name_freq(S1)
    gt = load(ROOT, "train_ground_truth"); owner = {}
    for s_, m_ in zip(gt.source1_entity_id, gt.matched_entity_ids):
        for c_ in m_.split(","):
            if c_: owner[c_] = s_
    del gt; gc.collect()
    Es = []
    for src, is_s3 in (("train_source2", 0), ("train_source3", 1)):
        E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{TRAIN_PARTS}/E_{src}_*.parquet"))], ignore_index=True)
        Es.append(emod_pairs(S1, E, is_s3)); del E; gc.collect()
    FE_ = emod_context(pd.concat([e for e in Es if e is not None], ignore_index=True), NF); del Es
    s1id = S1.entity_id.to_numpy()[FE_.s1_row.to_numpy()]; del S1; free_mem()
    ye = np.fromiter((owner.get(c) == s for c, s in zip(FE_.cand_id, s1id)), bool, len(FE_)).astype(np.int8)
    n_owned = sum(1 for c in set(FE_.cand_id) if c in owner); del owner
    FEATE = [c for c in FE_.columns if c not in ("s1_row", "cand_id")]
    log("empty-address pairs", len(FE_), "| records", FE_.cand_id.nunique(), "| owned", n_owned,
        "| owner found in search", round(ye.sum() / max(n_owned, 1), 4))
    from sklearn.model_selection import GroupKFold
    pe = np.zeros(len(FE_), np.float32); XE = FE_[FEATE].to_numpy(np.float32)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=3).split(XE, ye, groups=FE_.s1_row.to_numpy())):
        m = lgb.LGBMClassifier(**E_PARAMS, n_jobs=N_CPU).fit(XE[tr], ye[tr])
        pe[te] = m.predict_proba(XE[te])[:, 1]; log("empty-address model fold", k)
    m = lgb.LGBMClassifier(**E_PARAMS, n_jobs=N_CPU).fit(XE, ye)      # final model on everything, for the test file
    m.booster_.save_model(f"{WORK}/v9_emod.txt")
    pd.DataFrame({"s1_id": s1id, "cand_id": FE_.cand_id.to_numpy(), "p": pe, "y": ye}).to_parquet(f"{WORK}/v9_emod_oof.parquet")
    json.dump(FEATE, open(f"{WORK}/v9_emod_feats.json", "w"))
    del FE_, XE, pe, ye, m, s1id; free_mem()
    log("empty-address matcher done | minutes", round((time.time() - t1) / 60, 1))

# ---- Step S: stage 1 (out-of-fold) + stage-2 support features (v2 idea) ----
if STAGE2 and not os.path.exists(f"{WORK}/v9_s2_cache.json"):
    t1 = time.time()
    from sklearn.model_selection import GroupKFold
    C = json.load(open(f"{WORK}/v9_cache.json")); FEATS1, n_tr = C["FEATS"], C["n_tr"]; val_ids = set(C["vt"]); del C
    blocks = sorted(glob.glob(f"{TRAIN_PARTS}/X_*.parquet"))
    T = pd.concat([pd.read_parquet(f.replace("/X_", "/M_"), columns=["s1_id", "cname", "caddr"])
                   .assign(s3=np.int8("train_source3" in f)) for f in blocks], ignore_index=True)
    iv = T.s1_id.isin(val_ids).to_numpy(); perm = np.r_[np.flatnonzero(~iv), np.flatnonzero(iv)]
    T = T.iloc[perm].reset_index(drop=True); del iv, perm
    key = pd.factorize(T.s1_id)[0].astype(np.int64)
    Xn = np.load(f"{WORK}/v9_X.npy", mmap_mode="r"); y = np.load(f"{WORK}/v9_y.npy")
    n_s1 = key.max() + 1
    # stage 0 (v5 idea): cheap model, keep the best K0 per business and source, recompute the context features
    ci = [FEATS1.index(c) for c in CHEAP9]
    tr = np.flatnonzero(np.random.default_rng(0).random(n_tr) < 0.3)
    Xc = np.vstack([Xn[i:i + 2_000_000][:, ci] for i in range(0, len(y), 2_000_000)])
    stage0 = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, num_threads=N_CPU, verbose=-1),
                       lgb.Dataset(Xc[tr], y[tr]), num_boost_round=300)
    stage0.save_model(f"{WORK}/v9_stage0.txt")
    q = stage0.predict(Xc, num_threads=N_CPU); del Xc, tr; gc.collect()
    grp = key * 2 + T.s3.to_numpy()
    keep0 = top_k(grp, q, K0); del q
    log("stage 0: wide shortlist", round(len(y) / n_s1, 1), "per S1 ->", round(keep0.sum() / n_s1, 1),
        "per S1 (best", K0, "per source) | true pairs kept", round(y[keep0].sum() / y.sum(), 4))
    k0 = np.flatnonzero(keep0)
    Xn = np.vstack([Xn[k0[i:i + 1_000_000]] for i in range(0, len(k0), 1_000_000)])     # now in memory
    Xn = recompute_context(Xn, FEATS1, grp[k0])
    y = y[k0]; key = key[k0]; T = T.iloc[k0].reset_index(drop=True)
    n_tr0 = n_tr; n_tr = int(keep0[:n_tr0].sum()); val_keep0 = keep0[n_tr0:]; del grp, k0; gc.collect()
    rng = np.random.default_rng(7)
    p1 = np.zeros(len(y), np.float32)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=3).split(np.zeros(len(y)), y, groups=key)):
        tr = np.sort(rng.choice(tr, len(tr) // 2, replace=False))          # half the rows: faster, less memory
        m = lgb.LGBMClassifier(**P1_PARAMS, n_jobs=N_CPU).fit(Xn[tr], y[tr])
        for i in range(0, len(te), 2_000_000):
            p1[te[i:i + 2_000_000]] = m.predict_proba(Xn[te[i:i + 2_000_000]])[:, 1]
        log("stage-1 fold", k + 1, "of 3"); del m, tr; gc.collect()
    tr = np.sort(rng.choice(len(y), len(y) // 2, replace=False))
    m = lgb.LGBMClassifier(**P1_PARAMS, n_jobs=N_CPU).fit(Xn[tr], y[tr]); m.booster_.save_model(f"{WORK}/v9_stage1.txt")
    del m, tr; gc.collect()
    keep = cap_mask(key, p1)
    log("stage 1 done |", round(len(keep) / n_s1, 1), "pairs per S1 -> final candidate set",
        round(keep.sum() / n_s1, 2), "per S1 (p1 >=", KEEP_P, ", at most", MAX_CAND, ") | true pairs kept",
        round(y[keep].sum() / y.sum(), 4), "of those after stage 0")
    S = stage2_in_chunks(key[keep], p1[keep], T.cname.to_numpy()[keep], T.caddr.to_numpy()[keep], T.s3.to_numpy()[keep])
    del T; gc.collect()
    FEATS2 = FEATS1 + S2_EXTRA; kidx = np.flatnonzero(keep)
    X2 = np.lib.format.open_memmap(f"{WORK}/v9_X2.npy", "w+", np.float32, (len(kidx), len(FEATS2)))
    X2[:, :len(FEATS1)] = Xn[kidx]
    X2[:, len(FEATS1):] = S.to_numpy(np.float32); X2.flush(); del X2, S, Xn; gc.collect()
    np.save(f"{WORK}/v9_y2.npy", y[keep])
    n_tr2 = int(keep[:n_tr].sum())
    pd.read_parquet(f"{WORK}/v9_Mv.parquet")[val_keep0].reset_index(drop=True)[keep[n_tr:]].reset_index(drop=True) \
        .to_parquet(f"{WORK}/v9_Mv2.parquet")
    json.dump({"FEATS": FEATS2, "FEATS1": FEATS1, "n_tr": n_tr2}, open(f"{WORK}/v9_s2_cache.json", "w"))
    del y, p1, keep, kidx, key; free_mem()
    log("stage-2 features built | minutes", round((time.time() - t1) / 60, 1))

# ---- Step B: models ----
C = json.load(open(f"{WORK}/v9_cache.json")); FEATS, n_tr = C["FEATS"], C["n_tr"]; FEATS1 = FEATS
vt = {s: set(v) for s, v in C["vt"].items()}; vl = list(vt); del C
SUF = ""
if STAGE2:                                              # stage-2 data: kept pairs + support features
    C = json.load(open(f"{WORK}/v9_s2_cache.json")); FEATS, FEATS1, n_tr = C["FEATS"], C["FEATS1"], C["n_tr"]; SUF = "2"
Xn = np.load(f"{WORK}/v9_X{SUF}.npy", mmap_mode="r")
y = np.load(f"{WORK}/v9_y{SUF}.npy"); Mv = pd.read_parquet(f"{WORK}/v9_Mv{SUF}.parquet")
log("features ready:", Xn.shape)
Xtr, ytr, Xva, yva = Xn[:n_tr], y[:n_tr], Xn[n_tr:], y[n_tr:]
noaddr_v = np.asarray(Xva[:, FEATS.index("cand_no_addr")]) == 1     # empty-address candidates (handled by step E)
EB = emod_best(pd.read_parquet(f"{WORK}/v9_emod_oof.parquet"))          # best owner of every empty-address record
EB = EB[EB.s1_id.isin(vt)]                                              # ... that belongs to a held-out business
TE_GRID = [None, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
log("baseline all-empty", round(macro_f05({}, vt, vl), 4))
log("ceiling (perfect model on this shortlist)",
    round(macro_f05(Mv[yva == 1].groupby("s1_id").cand_id.apply(set).to_dict(), vt, vl), 4))
GRID = np.round(np.arange(0.30, 0.901, 0.025), 3)
TOP_GRID = [None, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]

def decide_all(pv, t, tt, te):
    """Main model for records with an address (+ top-1 rescue); empty-address matcher for the others (te=None: off)."""
    if te is None:
        return decide_v9(pv, t, tt)
    d = decide_v9(pv[~noaddr_v], t, tt)
    for s_, c_ in zip(EB.s1_id[EB.p >= te], EB.cand_id[EB.p >= te]):
        d.setdefault(s_, set()).add(c_)
    return d

def best_cut(p, label):
    """Best cut-off; then the empty-address cut-off; then the 'top-1 rescue' cut-off for businesses left empty."""
    pv = Mv.assign(p=p)
    t, s0 = max(((t, macro_f05(decide_v9(pv, t), vt, vl)) for t in GRID), key=lambda r: r[1])
    te, s1_ = max(((u, macro_f05(decide_all(pv, t, None, u), vt, vl)) for u in TE_GRID), key=lambda r: r[1])
    t, s2 = max(((u, macro_f05(decide_all(pv, u, None, te), vt, vl)) for u in GRID), key=lambda r: r[1])  # re-tune
    tt, s3 = max(((u, macro_f05(decide_all(pv, t, u, te), vt, vl)) for u in TOP_GRID), key=lambda r: r[1])
    log(f"BEST val F0.5 [{label}] = {s3:.4f} | cut-off {t}, empty-address cut-off {te}, top-1 rescue {tt} "
        f"(main model alone {s0:.4f}, + empty-address matcher {s2:.4f})")
    return float(t), tt, te, float(s3)

PV_FILE = f"{WORK}/v9_val_pred{SUF}.parquet"            # held-out predictions of every model (kept for Version 14)
PV = dict(pd.read_parquet(PV_FILE).drop(columns=["s1_id", "cand_id", "label"]).items()) if os.path.exists(PV_FILE) else {}
RESULTS, ROUNDS = {}, {}
if os.path.exists(f"{WORK}/v9_rounds{SUF}.json"): ROUNDS = json.load(open(f"{WORK}/v9_rounds{SUF}.json"))
for name, kind, params in MODEL_SPECS:
    if name not in MODELS_USE: continue
    if name in PV and name in ROUNDS:
        log(name, "already trained"); RESULTS[name] = best_cut(PV[name].to_numpy(), name); continue
    t1 = time.time(); log("training", name)
    m, n = fit_model(kind, params, Xtr, ytr, Xva, yva, MAX_ROUNDS)
    PV[name] = pd.Series(predict_model(kind, m, Xva)); ROUNDS[name] = int(n)
    log(name, "trees", n, "| minutes", round((time.time() - t1) / 60, 1))
    if kind == "lgb":
        imp = pd.Series(m.booster_.feature_importance("gain"), FEATS).sort_values(ascending=False)
        log("top features by gain:\n" + (imp.head(25) / imp.sum()).round(4).to_string())
    RESULTS[name] = best_cut(PV[name].to_numpy(), name)
    if not REFIT: save_model(kind, m, f"{WORK}/v9_{name}.{MODEL_EXT[kind]}")
    del m; gc.collect()
    Mv.assign(label=yva, **{k: v.to_numpy() for k, v in PV.items()}).to_parquet(PV_FILE)
    json.dump(ROUNDS, open(f"{WORK}/v9_rounds{SUF}.json", "w"))

order = sorted(PV, key=lambda k: -RESULTS[k][3])
cands = {"blend_all": list(PV), "blend_top3": order[:3], "blend_top2": order[:2], "best_single": order[:1]}
cands = {k: v for k, v in cands.items() if len(v) >= 1}
for lab, members in cands.items():
    RESULTS[lab] = best_cut(np.mean([PV[k].to_numpy() for k in members], axis=0), f"{lab}: {'+'.join(members)}")
choice = max(cands, key=lambda k: RESULTS[k][3])
USE = cands[choice]; CUT, TOPCUT, ECUT, SCORE = RESULTS[choice]
log(f"FINAL choice: {choice} = {'+'.join(USE)}, cut-off {CUT}, top-1 rescue {TOPCUT}, empty-address cut-off {ECUT}, "
    f"BEST val F0.5 {SCORE:.4f} (v1 0.9529, v7 0.9647, v8 0.9673)")

# held-out scores for Version 14's blend: (s1_id, cand_id, p) with p >= 0.05, from the final decision's scores
_pf = np.mean([PV[k].to_numpy() for k in USE], axis=0).astype(np.float32)
_keep = (_pf >= 0.05) & ((~noaddr_v) if ECUT is not None else True)
_vs = Mv[_keep].assign(p=_pf[_keep])
if ECUT is not None:
    _e = pd.read_parquet(f"{WORK}/v9_emod_oof.parquet"); _e = _e[_e.s1_id.isin(vt) & (_e.p >= 0.05)]
    _vs = pd.concat([_vs, _e[["s1_id", "cand_id", "p"]]], ignore_index=True)
_vs.to_parquet(f"{WORK}/val_scores.parquet")
json.dump({"threshold": CUT, "top_threshold": TOPCUT, "emod_threshold": ECUT, "val_f05": SCORE,
           "note": "empty-address pairs: each record goes to its single best business if p >= emod_threshold; "
                   "other pairs: p >= threshold, each record to its best business"},
          open(f"{WORK}/val_scores_cutoff.json", "w"), indent=1)
del _pf, _keep, _vs

if REFIT:   # retrain the chosen models on all 150k businesses with the tree counts found above
    for name, kind, params in MODEL_SPECS:
        if name not in USE: continue
        path = f"{WORK}/v9_{name}.{MODEL_EXT[kind]}"
        if os.path.exists(path): log("refit already done", name); continue
        t1 = time.time(); log("refit on all training businesses:", name, ROUNDS[name], "trees")
        m, _ = fit_model(kind, params, Xn, y, None, None, MAX_ROUNDS, n_rounds=ROUNDS[name])
        save_model(kind, m, path); del m; gc.collect()
        log("refit done", name, "| minutes", round((time.time() - t1) / 60, 1))
json.dump({"features": FEATS, "features1": FEATS1, "stage2": STAGE2, "models": [(n, k) for n, k, _ in MODEL_SPECS if n in USE], "threshold": CUT,
           "top_threshold": TOPCUT, "emod_threshold": ECUT, "choice": choice, "results": RESULTS, "rounds": ROUNDS},
          open(f"{WORK}/v9_meta.json", "w"), indent=1)
del Xn, Xtr, Xva, y; gc.collect()
log("training finished | total minutes", round((time.time() - T0) / 60, 1))
