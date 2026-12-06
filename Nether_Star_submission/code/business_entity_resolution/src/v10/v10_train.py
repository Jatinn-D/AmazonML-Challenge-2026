# =====================================================================
# Version 10, step 2: train.
#  Stage 1: one LightGBM scores every pair on its own (v8's best single-model settings).
#           Its number of trees is picked on the 30k held-out businesses (same ones as v1/v7/v8).
#           Training businesses also get "out-of-fold" scores (2 halves: each half scored by a model that never saw it),
#           so stage 2 learns from honest scores, like the ones it will see on the test set.
#  Stage 2: v2's idea. Looks at all candidates of a business together ("does this record look like the
#           business's other strong copies?") and gives the final chance. Only pairs with stage-1 chance >= KEEP_P
#           (top KTOP per business) go on: this is also the small candidate list the organisers now ask for.
# =====================================================================
T0 = time.time()
V = json.load(open(f"{PARTS}/val.json")); vt = {s: set(v) for s, v in V["vt"].items()}; vl = list(vt)
blocks = sorted(glob.glob(f"{PARTS}/X_*.parquet"))
M = pd.concat([pd.read_parquet(f.replace("/X_", "/M_")) for f in blocks], ignore_index=True)
iv0 = M.s1_id.isin(vt).to_numpy(); perm = np.r_[np.flatnonzero(~iv0), np.flatnonzero(iv0)]; n_tr = int((~iv0).sum())
dest = np.empty(len(perm), np.int64); dest[perm] = np.arange(len(perm))
FEATS = list(pd.read_parquet(blocks[0]).columns)
X = np.lib.format.open_memmap(f"{WORK}/v10_X.npy", "w+", np.float32, (len(M), len(FEATS)))   # on disk: training rows first
o = 0
for f in blocks:
    F = pd.read_parquet(f); X[dest[o:o + len(F)]] = F[FEATS].to_numpy(np.float32); o += len(F); del F; gc.collect()
    os.remove(f)                                    # free disk space (the table now lives in v10_X.npy)
X.flush(); del X, dest; gc.collect()
X = np.load(f"{WORK}/v10_X.npy", mmap_mode="r")
M = M.iloc[perm].reset_index(drop=True); y = M.label.to_numpy(); del perm, iv0; gc.collect()
log("pairs", len(M), "| features", len(FEATS), "| shortlist recall", round(y.sum() / V["all_true"], 4))
log("baseline all-empty", round(macro_f05({}, vt, vl), 4), "| ceiling (perfect model on this shortlist)",
    round(macro_f05(M[n_tr:][y[n_tr:] == 1].groupby("s1_id").cand_id.apply(set).to_dict(), vt, vl), 4))
GRID = np.round(np.arange(0.30, 0.901, 0.025), 3)

def best_cut(pv, label):
    res = [(t, macro_f05(decide(pv, t), vt, vl)) for t in GRID]
    t, s = max(res, key=lambda r: r[1])
    log(f"BEST val F0.5 [{label}] = {s:.4f} at cut-off {t}")
    return float(t), float(s)

# ---- stage 1 ----
S1_PARAMS = dict(learning_rate=0.1, num_leaves=127, min_child_samples=50, subsample=0.7, subsample_freq=1,
                 colsample_bytree=0.5, reg_lambda=5.0, random_state=1, n_jobs=N_CPU, verbose=-1)
p1 = np.zeros(len(M), np.float32)
m1 = lgb.LGBMClassifier(n_estimators=S1_MAX_TREES, **S1_PARAMS)
m1.fit(X[:n_tr], y[:n_tr], eval_set=[(X[n_tr:], y[n_tr:])], callbacks=[lgb.early_stopping(100, verbose=False)])
NT = m1.best_iteration_; p1[n_tr:] = m1.predict_proba(X[n_tr:])[:, 1]
m1.booster_.save_model(f"{WORK}/v10_stage1.txt", num_iteration=NT)
log("stage 1 trees", NT, "| minutes", round((time.time() - T0) / 60, 1))
R1 = best_cut(M[n_tr:][["s1_id", "cand_id"]].assign(p=p1[n_tr:]), "stage 1 alone")
imp = pd.Series(m1.booster_.feature_importance("gain"), FEATS); del m1; gc.collect()
log("top stage-1 features:\n" + (imp / imp.sum()).sort_values(ascending=False).round(4).head(15).to_string())
fold = (pd.util.hash_pandas_object(M.s1_id[:n_tr], index=False).to_numpy() % 2).astype(np.int8)
for k in (0, 1):                    # out-of-fold scores for the training businesses
    tr = np.flatnonzero(fold == k); te = np.flatnonzero(fold != k)
    m = lgb.LGBMClassifier(n_estimators=NT, **S1_PARAMS); m.fit(X[tr], y[tr])
    p1[te] = m.predict_proba(X[te])[:, 1]; del m; gc.collect()
    log("out-of-fold half", k + 1, "of 2 done | minutes", round((time.time() - T0) / 60, 1))

# ---- the small candidate list: how many true matches does each size keep? ----
M["p1"] = p1; M["rk"] = M.groupby("s1_id").p1.rank(ascending=False, method="first").astype(np.float32)
isv = np.arange(len(M)) >= n_tr; n_true_val = sum(len(t) for t in vt.values())
for k in (5, 10, 15, 20):
    kp = (M.p1 >= KEEP_P) & (M.rk <= k) & isv
    log(f"candidate list p1>={KEEP_P}, top {k}: {kp.sum() / len(vl):.2f} per business, keeps "
        f"{M.label[kp].sum() / n_true_val:.4f} of all true matches (full shortlist {M.label[isv].sum() / n_true_val:.4f})")
keep = ((M.p1 >= KEEP_P) & (M.rk <= KTOP)).to_numpy()
S = M[keep].reset_index(drop=True)
F2 = pd.DataFrame(np.asarray(X[np.flatnonzero(keep)][:, [FEATS.index(c) for c in S2_KEEP]]), columns=S2_KEEP)
del X, M, p1; gc.collect(); os.remove(f"{WORK}/v10_X.npy")

# ---- stage 2 ----
T = pd.concat([pd.read_parquet(f"{PARTS}/text_train_source{k}.parquet", columns=["entity_id", "name_sk", "addr_sk"])
               for k in (2, 3)]).drop_duplicates("entity_id").set_index("entity_id").loc[S.cand_id]
G = stage2_features(S.s1_id.to_numpy(), S.p1.to_numpy(), T.name_sk.to_numpy(), T.addr_sk.to_numpy(), S.src.to_numpy())
del T; gc.collect()
X2 = pd.concat([G, F2], axis=1).astype(np.float32); y2 = S.label.to_numpy()
v = S.s1_id.isin(vt).to_numpy()
m2 = lgb.LGBMClassifier(n_estimators=3000, **S2_PARAMS)
m2.fit(X2[~v], y2[~v], eval_set=[(X2[v], y2[v])], callbacks=[lgb.early_stopping(100, verbose=False)])
p2 = m2.predict_proba(X2[v])[:, 1].astype(np.float32)
m2.booster_.save_model(f"{WORK}/v10_stage2.txt", num_iteration=m2.best_iteration_)
PV = S[v][["s1_id", "cand_id"]].assign(p=p2)
CUT, BEST = best_cut(PV, "stage 2 = FINAL")
PV[PV.p >= 0.05].reset_index(drop=True).to_parquet(f"{WORK}/val_scores.parquet")        # for the final blend (v14)
json.dump({"stage1_features": FEATS, "stage1_trees": NT, "stage2_features": list(X2.columns), "threshold": CUT,
           "val_f05": BEST, "val_f05_stage1": R1[1], "keep_p": KEEP_P, "ktop": KTOP},
          open(f"{WORK}/v10_meta.json", "w"), indent=1)
json.dump({"cut": CUT, "val_f05": BEST}, open(f"{WORK}/val_scores.json", "w"))
log(f"FINAL: val F0.5 {BEST:.4f} at cut-off {CUT} (v1 0.9529, v8 0.9673) | training minutes", round((time.time() - T0) / 60, 1))
del S, F2, G, X2, m2; gc.collect()
