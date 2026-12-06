# ---------- 1. shortlist + v1 features for the same 150k training businesses as v1 ----------
for src in ("train_source2", "train_source3"):          # clean both sources first (saved to disk)
    log("cleaning", src); B = load_src(src); log("cleaned", src, B.shape); del B; gc.collect()
log("loading train Source 1 + ground truth")
s1 = load(ROOT, "train_source1"); gt = load(ROOT, "train_ground_truth")
s1 = s1.sample(N_TRAIN_S1, random_state=0).reset_index(drop=True)
truth = {r.source1_entity_id: set(x for x in r.matched_entity_ids.split(",") if x) for r in gt.itertuples()}
del gt; gc.collect()
s1_text = pd.Series(rec_text(s1.business_name, s1.business_address), index=s1.entity_id.to_numpy())
A = prepare(s1); log("prepared S1 sample", A.shape)
rng = np.random.default_rng(42)                          # identical held-out businesses to v1 (0.9529)
val_ids = set(rng.choice(A.entity_id.to_numpy(), int(0.2 * len(A)), replace=False))
linked = set().union(*(truth[s] for s in A.entity_id))
feats, metas = [], []
for src, is_s3 in (("train_source2", 0), ("train_source3", 1)):
    B = load_src(src).drop(columns=["rn", "ra"])
    if SMOKE:                                            # quick test: a quarter of the pool plus the true matches
        B = B[B.entity_id.isin(linked) | (np.random.default_rng(1).random(len(B)) < 0.25)].reset_index(drop=True)
    for country in A.country.unique():
        Ac = A[A.country == country].reset_index(drop=True); Bc = B[B.country == country].reset_index(drop=True)
        if len(Ac) == 0 or len(Bc) == 0: continue
        P = Index(Bc).query(Ac); log(src, country, "pairs", len(P))
        F = features(P, Ac, Bc, is_s3)
        m = pd.DataFrame({"s1_id": Ac.entity_id.to_numpy()[P.a], "cand_id": Bc.entity_id.to_numpy()[P.b], "src": src})
        m["label"] = [c in truth.get(s, ()) for s, c in zip(m.s1_id, m.cand_id)]
        feats.append(F); metas.append(m); gc.collect()
    del B; gc.collect()
X = pd.concat(feats, ignore_index=True); M = pd.concat(metas, ignore_index=True); del feats, metas; gc.collect()
y = M.label.to_numpy().astype(int)
all_true = sum(len(truth[s]) for s in A.entity_id)
log("pairs", len(M), "per S1", round(len(M) / len(A), 1), "| shortlist recall", round(y.sum() / all_true, 4))

# ---------- 2. v1's model, trained on two halves so every training pair gets an honest (unseen) score ----------
iv = M.s1_id.isin(val_ids).to_numpy()
tr_ids = np.array(sorted(set(A.entity_id) - val_ids))
half = dict(zip(tr_ids, np.random.default_rng(7).integers(0, 2, len(tr_ids))))
fold = M.s1_id.map(half).fillna(-1).to_numpy().astype(int)
V1_PARAMS = dict(n_estimators=4000, learning_rate=0.05, num_leaves=255, min_child_samples=100, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.8, n_jobs=N_CPU, verbose=-1)
p1 = np.zeros(len(M), np.float32); boosters = []
for k in (0, 1):
    fit = fold == 1 - k
    stop = fit & tenth(M.s1_id)      # 10% of the half, for early stopping
    mdl = lgb.LGBMClassifier(**V1_PARAMS)
    mdl.fit(X[fit & ~stop], y[fit & ~stop], eval_set=[(X[stop], y[stop])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    boosters.append(mdl.booster_); mdl.booster_.save_model(f"{WORK}/stage1_{k}.txt")
    p1[fold == k] = mdl.predict_proba(X[fold == k])[:, 1]
    log(f"v1 model on half {k + 1}/2: {mdl.best_iteration_} trees")
p1[iv] = p1_of(boosters, X[iv]); M["p1"] = p1
vl = sorted(val_ids); vt = {s: truth[s] for s in vl}
log("baseline all-empty", round(macro_f05({}, vt, vl), 4))
log("ceiling (perfect model on this shortlist)",
    round(macro_f05(M[iv & (y == 1)].groupby("s1_id").cand_id.apply(set).to_dict(), vt, vl), 4))
pv = M[iv][["s1_id", "cand_id"]].assign(p=M.p1[iv])
res1 = [(round(t, 2), macro_f05(decide(pv, t), vt, vl)) for t in np.arange(0.40, 0.86, 0.05)]
log("v1-style model alone: BEST threshold %s val F0.5 %.4f" % max(res1, key=lambda r: r[1]))

# ---------- 3. candidates the language model re-checks ----------
sel = select_for_ce(M, "s1_id")
S = M[sel].reset_index(drop=True); XS = X[sel].reset_index(drop=True)
del X; gc.collect()
log("re-check set:", len(S), "pairs,", round(len(S) / len(A), 1), "per business | true matches kept",
    round(S.label.sum() / all_true, 4), "(shortlist had", round(y.sum() / all_true, 4), ")")
ta = s1_text.reindex(S.s1_id).to_numpy(); tb = np.empty(len(S), object)
for src in ("train_source2", "train_source3"):
    m = (S.src == src).to_numpy(); tb[m] = text_lookup(src, S.cand_id[m]).reindex(S.cand_id[m]).to_numpy()
for i in np.flatnonzero(S.label.to_numpy())[:3].tolist() + np.flatnonzero(~S.label.to_numpy())[:2].tolist():
    print("   example:", ta[i], "  <->  ", tb[i], "  match" if S.label[i] else "  not a match")

# ---------- 4. fine-tune the language model on training businesses (never on the held-out ones) ----------
trm = ~S.s1_id.isin(val_ids).to_numpy()
tr_rows = np.flatnonzero(trm)
if len(tr_rows) > CE_TRAIN_MAX_PAIRS:                    # keep whole businesses when sampling
    ids = S.s1_id.to_numpy()[tr_rows]; u = pd.unique(ids)
    keep = set(np.random.default_rng(3).choice(u, int(len(u) * CE_TRAIN_MAX_PAIRS / len(tr_rows)), replace=False))
    tr_rows = tr_rows[pd.Series(ids).isin(keep).to_numpy()]
log("loading language model", CE_MODEL)
tok, cem = ce_load(CE_MODEL)
cem = ce_train(tok, cem, ta[tr_rows], tb[tr_rows], S.label.to_numpy()[tr_rows])
cem.save_pretrained(f"{WORK}/ce_model"); tok.save_pretrained(f"{WORK}/ce_model")
vrows = np.flatnonzero(~trm)
S["ce"] = np.nan
t0 = time.time(); S.loc[vrows, "ce"] = ce_score(tok, cem, ta[vrows], tb[vrows])
log("scored", len(vrows), "held-out pairs in", round(time.time() - t0), "s")

# ---------- 5. final model (blender), cross-validated on the held-out businesses ----------
D = pd.concat([XS.iloc[vrows].reset_index(drop=True),
               S.iloc[vrows][["s1_id", "cand_id", "label", "p1", "ce"]].reset_index(drop=True)], axis=1)
D = add_ctx(D, "s1_id")
BLEND = list(XS.columns) + ["p1", "ce", "p1_rank", "p1_gap", "n_sel", "ce_npos", "ce_rank", "ce_max", "ce_gap"]
yd = D.label.to_numpy().astype(int); oof = np.zeros(len(D)); iters = []
for f, (a, b) in enumerate(GroupKFold(5).split(D, yd, D.s1_id)):
    stop = tenth(D.s1_id.iloc[a])
    mdl = lgb.LGBMClassifier(n_estimators=3000, **BLEND_PARAMS)
    mdl.fit(D[BLEND].iloc[a[~stop]], yd[a[~stop]], eval_set=[(D[BLEND].iloc[a[stop]], yd[a[stop]])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[b] = mdl.predict_proba(D[BLEND].iloc[b])[:, 1]; iters.append(mdl.best_iteration_)
log("blender trees per fold", iters)
grid = np.arange(0.30, 0.91, 0.025)
def best_of(p):
    r = [(round(t, 3), macro_f05(decide(D[["s1_id", "cand_id"]].assign(p=p), t), vt, vl)) for t in grid]
    return max(r, key=lambda z: z[1]), r
(b1, _), (b2, _) = best_of(D.p1.to_numpy()), best_of(1 / (1 + np.exp(-D.ce.to_numpy())))
log("v1 model on re-check set only: threshold %s val F0.5 %.4f" % b1)
log("language model alone:          threshold %s val F0.5 %.4f" % b2)
(best_t, best_s), res = best_of(oof)
for t, s in res[::2]: log("blend threshold", t, "val F0.5", round(s, 4))
log(f"BEST val F0.5 {best_s:.4f} at threshold {best_t} (v1 was 0.9529 on the same held-out businesses)")
final = lgb.LGBMClassifier(n_estimators=max(50, int(np.mean(iters))), **BLEND_PARAMS).fit(D[BLEND], yd)
final.booster_.save_model(f"{WORK}/blender.txt")
use_blend = best_s > b1[1]                                # safety net: never worse than v1 on the same pairs
if not use_blend: log("language model did not help here, the test step will use the v1 model's chance instead")
json.dump({"use_blend": bool(use_blend), "threshold": best_t if use_blend else b1[0], "val_f05": max(best_s, b1[1]), "v1_features": list(XS.columns), "blend_features": BLEND},
          open(f"{WORK}/model_v3_meta.json", "w"))
imp = pd.Series(final.feature_importances_, BLEND).sort_values(ascending=False)
log("blender top features:\n" + imp.head(10).to_string())
del M, S, XS, D, A, s1, s1_text, ta, tb; gc.collect()
if DEV == "cuda": torch.cuda.empty_cache()
