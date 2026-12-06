# =====================================================================
# Version 10 fixes: new pair features aimed at the mistake types found in the error analysis.
# (See v10/error_types.md for the table of mistake types and what each fix bought.)
# =====================================================================
from rapidfuzz.distance import Levenshtein as _Lev

def _initials(words):
    return "".join(w[0] for w in words if w and not w.isdigit())

def _tok_rows(args):
    """Word-by-word comparison of two names (legal words removed).
    Catches planted look-alikes where exactly ONE word was changed ('Chandrraj' -> 'Chandrreon'),
    and short/website names made of initials ('mc.com' for 'Marquez, Conway & ...')."""
    xs, ys = args
    out = np.zeros((len(xs), 8), np.float32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        a, b = x.split(), y.split()
        if not a or not b:
            out[i] = (-1, -1, -1, -1, -1, 0, 0, -1); continue
        # best partner of each word on the other side (normalised edit similarity, 0..1)
        def best(u, V): return max(JaroWinkler.normalized_similarity(u, v) for v in V)
        ba = [best(u, b) for u in a]; bb = [best(v, a) for v in b]
        miss_a = sum(s < 0.85 for s in ba); miss_b = sum(s < 0.85 for s in bb)
        near_a = [s for s in ba if 0.85 <= s < 1.0]              # words that are close but not equal (a changed word)
        worst = min(ba)
        one_sub = int(len(a) == len(b) and miss_a == 0 and len(near_a) == 1 and min(bb) < 1.0)
        ia, ib = _initials(a), _initials(b)
        yb = "".join(b)
        acr = int(len(yb) <= 5 and len(a) >= 2 and (yb == ia or yb.startswith(ia) or ia.startswith(yb) and len(yb) >= 2))
        acr_rev = int(len(a) == 1 and len(b) >= 2 and ("".join(a) == ib or ib.startswith("".join(a)) and len(a[0]) >= 2
                                                     and len(a[0]) <= 5))
        out[i] = (miss_a, miss_b, worst, min(bb), len(near_a), one_sub, acr, max(acr, acr_rev))
    return out

TOK_FEATS = ["w_miss_s1", "w_miss_c", "w_worst_s1", "w_worst_c", "w_near_n", "w_one_sub", "acr", "acr_any"]

def token_features(P, A, B, F):
    a, b = P.a.to_numpy(), P.b.to_numpy()
    xs, ys = A.name_w.to_numpy()[a], B.name_w.to_numpy()[b]
    step = 200_000
    with Pool(N_CPU) as pool:
        res = pool.map(_tok_rows, [(xs[i:i + step].tolist(), ys[i:i + step].tolist()) for i in range(0, len(a), step)])
    R = np.concatenate(res) if res else np.zeros((0, len(TOK_FEATS)), np.float32)
    for j, c in enumerate(TOK_FEATS):
        F[c] = R[:, j]
    return F

def features_v10(P, A, B, F):
    F = token_features(P, A, B, F)
    return F

# ---------------------------------------------------------------------
# Stage 2 context features, copied from Version 2 (v2/v23_code.py): for each candidate, how strong the
# business's other candidates are, and whether this record looks like the other strong copies (name + address).
# ---------------------------------------------------------------------
K_CTX = 8            # each candidate is compared with this many of the business's best candidates
S2_EXTRA = ["p1", "p1_rank", "p1_max", "p1_2nd", "p1_sum", "p1_rel", "n_hi", "n_kept",
            "sup_max", "sup_sum", "sup_cnt", "sup_name_max", "sup_addr_max", "sup_other_src"]

def stage2_features(key, p1, cname, caddr, is_s3, K=K_CTX):
    """Context features. key: business of each row; p1: stage-1 chance; cname/caddr: candidate's cleaned text."""
    d = pd.DataFrame({"key": key, "p1": p1.astype(np.float32), "row": np.arange(len(key)), "s3": is_s3})
    d = d.sort_values(["key", "p1"], ascending=[True, False], kind="stable")
    g = d.groupby("key", sort=False)
    d["p1_rank"] = (g.cumcount() + 1).astype(np.float32)
    d["p1_max"] = g.p1.transform("max")
    d["p1_2nd"] = d.key.map(d[d.p1_rank == 2].set_index("key").p1).fillna(0).to_numpy(np.float32)
    d["p1_sum"] = g.p1.transform("sum")
    d["p1_rel"] = d.p1 / d.p1_max.clip(lower=1e-6)
    d["n_hi"] = (d.p1 > 0.5).groupby(d.key).transform("sum").astype(np.float32)
    d["n_kept"] = g.p1.transform("size").astype(np.float32)
    top = d[d.p1_rank <= K][["key", "row", "p1", "s3"]]
    j = top.merge(top, on="key", suffixes=("", "_o"))
    j = j[j.row != j.row_o]
    r, ro = j.row.to_numpy(), j.row_o.to_numpy()
    sn = cpdist(cname[r].tolist(), cname[ro].tolist(), scorer=fuzz.token_set_ratio, workers=N_CPU).astype(np.float32) / 100
    sa = cpdist(caddr[r].tolist(), caddr[ro].tolist(), scorer=fuzz.token_set_ratio, workers=N_CPU).astype(np.float32) / 100
    po = j.p1_o.to_numpy()
    s = (sn + sa) / 2
    j = pd.DataFrame({"row": r, "w": po * s, "strong": ((s > 0.85) & (po > 0.5)).astype(np.int8),
                      "wn": po * sn, "wa": po * sa, "wx": np.where(j.s3.to_numpy() != j.s3_o.to_numpy(), po * s, 0)})
    agg = j.groupby("row").agg(sup_max=("w", "max"), sup_sum=("w", "sum"), sup_cnt=("strong", "sum"),
                               sup_name_max=("wn", "max"), sup_addr_max=("wa", "max"), sup_other_src=("wx", "max"))
    d = d.set_index("row").sort_index().join(agg)
    return d[S2_EXTRA].fillna(0).astype(np.float32).reset_index(drop=True)


# stage-1 pair features that stage 2 also sees
S2_KEEP = ["cand_addr_len", "s1_addr_len", "name_exact", "k_name", "k_nameset", "k_name_cb", "k_name_ca", "num_cand_extra",
           "num_s1_extra", "num_near", "legal_rel", "cand_nonascii", "is_s3", "nb_tset", "ask_tset", "from_tfidf"]
S2_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, n_jobs=N_CPU, verbose=-1)
