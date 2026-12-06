# =====================================================================
# Version 3: v1's shortlist + v1's model, then a multilingual language model re-checks the best candidates.
# The language model ("cross-encoder") reads BOTH records as text, side by side, and learns from the
# training pairs whether they are the same business. It can read Hindi/Tamil/Telugu/Kannada/Gujarati and
# French directly, and is robust to spelling noise, which hand-written similarity scores are not.
# A small final LightGBM ("blender") combines v1's features, v1's chance and the language model's score.
# =====================================================================
import math, zlib, torch
from sklearn.model_selection import GroupKFold

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()

def tenth(ids):
    """True for a fixed ~10% of business ids (used to hold out rows for early stopping)."""
    return np.array([zlib.crc32(s.encode()) % 10 == 0 for s in ids])

def load_src(name):
    """Loads and cleans one Source 2/3 file once, keeps the raw text for the language model, caches it on disk."""
    path = f"{WORK}/clean_{name}.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = load(ROOT, name)
    df["rn"], df["ra"] = df.business_name, df.business_address
    df = prepare(df)
    df.to_parquet(path)
    return df

# ---------- text shown to the language model ----------
_JUNK = re.compile(r"<?\bnull\b>?|\bn/a\b|<NULL>", re.I)
def rec_text(name, addr):
    """'name (latin spelling) | address'. Non-Latin names are given in both scripts."""
    out = []
    for n, a in zip(name, addr):
        n = str(n).strip(); a = re.sub(r"\s+", " ", _JUNK.sub(" ", str(a))).strip(" ,")
        if re.search(r"[^\x00-\x7f]", n):
            n = f"{n} ({unidecode(n).strip()})"
        if re.search(r"[^\x00-\x7f]", a):
            a = unidecode(a)
        out.append(f"{n} | {a}" if a else n)
    return out

def text_lookup(src, ids):
    """Raw text of the given Source 2/3 ids (reads only the needed rows from the cached file)."""
    t = pl.read_parquet(f"{WORK}/clean_{src}.parquet", columns=["entity_id", "rn", "ra"])
    t = pl.DataFrame({"entity_id": pd.unique(np.asarray(ids))}).join(t, on="entity_id", how="left").to_pandas()
    return pd.Series(rec_text(t.rn.fillna(""), t.ra.fillna("")), index=t.entity_id)

# ---------- per-business context features (computed the same way in training, validation and test) ----------
def add_ctx(D, key):
    g = D.groupby(key)
    D["p1_rank"] = g.p1.rank(ascending=False, method="min").astype(np.float32)
    D["p1_gap"] = (g.p1.transform("max") - D.p1).astype(np.float32)
    D["n_sel"] = g.p1.transform("size").astype(np.float32)
    if "ce" in D:
        D["ce_npos"] = (D.ce > 0).astype(np.float32)
        g = D.groupby(key)
        D["ce_npos"] = g.ce_npos.transform("sum").astype(np.float32)     # how many candidates the model likes
        D["ce_rank"] = g.ce.rank(ascending=False, method="min").astype(np.float32)
        D["ce_max"] = g.ce.transform("max").astype(np.float32)
        D["ce_gap"] = (D.ce_max - D.ce).astype(np.float32)
    return D

def select_for_ce(D, key):
    """Candidates the language model will re-check: v1 chance >= CE_MINP and among the business's CE_TOPK best."""
    r = D.groupby(key).p1.rank(ascending=False, method="first")
    return ((D.p1 >= CE_MINP) & (r <= CE_TOPK)).to_numpy()

def write_candidates(S, s1_ids, path):
    """candidate_pairs.tsv: for each Source 1 row, its re-check candidates (best v1 chance first)."""
    S = S.sort_values(["s1_row", "p1"], ascending=[True, False])
    g = S.groupby("s1_row", sort=False).cand_id.agg(",".join)
    cline = np.full(len(s1_ids), "", dtype=object); cline[g.index.to_numpy()] = g.to_numpy()
    with open(path, "w", encoding="utf-8") as fc:
        fc.write("source1_entity_id\tcandidate_entity_ids\n")
        for s, c in zip(s1_ids, cline):
            fc.write(s + "\t" + c + "\n")
    log("candidate file:", len(S), "pairs,", round(len(S) / len(s1_ids), 2), "per Source 1 record, at most",
        int(S.groupby("s1_row").size().max()) if len(S) else 0)

# ---------- the language model ----------
def ce_load(name):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
    return tok, model.to(DEV)

def _encode(tok, ta, tb):
    enc = tok(list(ta), list(tb), truncation=True, max_length=MAX_LEN)
    return enc["input_ids"]

def _batch(tok, seqs):
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), tok.pad_token_id, np.int64); att = np.zeros((len(seqs), L), np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s; att[i, :len(s)] = 1
    return {"input_ids": torch.from_numpy(ids).to(DEV), "attention_mask": torch.from_numpy(att).to(DEV)}

def _amp():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda")

def ce_train(tok, model, ta, tb, y):
    from transformers import get_linear_schedule_with_warmup
    seqs = _encode(tok, ta, tb); y = np.asarray(y, np.float32)
    log("language model: training on", len(y), "pairs,", f"{y.mean():.1%} true matches,", N_GPU, "GPU(s)")
    net = torch.nn.DataParallel(model) if N_GPU > 1 else model
    steps_ep = math.ceil(len(y) / CE_BS_TRAIN); steps = CE_EPOCHS * steps_ep
    opt = torch.optim.AdamW(model.parameters(), lr=CE_LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss(); t0 = time.time(); step = 0; run = 0.0
    net.train()
    for ep in range(CE_EPOCHS):
        perm = np.random.default_rng(ep).permutation(len(y))
        for i in range(0, len(y), CE_BS_TRAIN):
            j = perm[i:i + CE_BS_TRAIN]
            b = _batch(tok, [seqs[k] for k in j]); yb = torch.from_numpy(y[j]).to(DEV)
            with _amp():
                out = net(**b).logits.squeeze(-1)
            loss = lossf(out.float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 500 == 0 or step == steps:
                log(f"  epoch {ep + 1}/{CE_EPOCHS} step {step}/{steps} loss {run:.4f} ({(time.time() - t0) / 60:.1f} min)")
            if time.time() - t0 > CE_TRAIN_MINUTES * 60:
                log("  time limit reached, stopping training at step", step); break
        else:
            continue
        break
    model.eval()
    return model

@torch.inference_mode()
def ce_score(tok, model, ta, tb):
    """Language-model score (a 'logit': >0 means it thinks it is a match) for each pair."""
    net = torch.nn.DataParallel(model) if N_GPU > 1 else model
    net.eval()
    seqs = _encode(tok, ta, tb)
    order = np.argsort([len(s) for s in seqs], kind="stable")      # similar lengths together = less padding = faster
    out = np.zeros(len(seqs), np.float32)
    for i in range(0, len(order), CE_BS_INFER):
        j = order[i:i + CE_BS_INFER]
        with _amp():
            out[j] = net(**_batch(tok, [seqs[k] for k in j])).logits.squeeze(-1).float().cpu().numpy()
    return out

# ---------- final model that combines everything ----------
BLEND_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, n_jobs=N_CPU, verbose=-1)

def p1_of(boosters, F):
    x = F.to_numpy(np.float32)
    return np.mean([b.predict(x, num_threads=N_CPU) for b in boosters], axis=0).astype(np.float32)
