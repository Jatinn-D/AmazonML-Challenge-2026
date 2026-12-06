# =====================================================================
# Version 5: invest in data cleaning.
#   * Indian scripts -> Latin with hand-written rules + a word list learned from the training pairs
#   * website-style names ("colonialcertifiedtire.com") split back into words
#   * addresses parsed into house number, street, unit, city/locality, state
#   * field-level similarity features + extra shortlist keys built from those parts
#   * LightGBM matcher, same decision rule as v1
# No external data or services. Only the provided files.
# =====================================================================
import os, re, gc, glob, time, json, math, collections
import numpy as np
import pandas as pd
import polars as pl
from multiprocessing import Pool
from unidecode import unidecode
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist
import lightgbm as lgb

N_CPU = os.cpu_count() or 4

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------------------------------------------------------------------
# 1. Loading (same as v1). Handles *_part_N.tsv files (BOM / CRLF / header only in part 0).
# ---------------------------------------------------------------------
def find_file(root, name):
    hits = sorted(glob.glob(f"{root}/**/{name}.tsv", recursive=True))
    if hits:
        return [hits[0]]
    parts = glob.glob(f"{root}/**/{name}_part_*.tsv", recursive=True)
    parts.sort(key=lambda p: int(re.findall(r"_part_(\d+)", p)[-1]))
    if not parts:
        raise FileNotFoundError(f"{name}.tsv not found under {root}")
    return parts

def load(root, name):
    frames, header = [], None
    for p in find_file(root, name):
        txt = open(p, encoding="utf-8-sig").read().replace("\r\n", "\n").replace("\r", "")
        if txt.startswith(("entity_id\t", "source1_entity_id\t")):
            header, txt = txt.split("\n", 1)
        frames.append(txt)
    body = "".join(f if f.endswith("\n") else f + "\n" for f in frames)
    df = pl.read_csv((header + "\n" + body).encode(), separator="\t", quote_char=None, infer_schema_length=0)
    return df.fill_null("").to_pandas()

# ---------------------------------------------------------------------
# 2a. Rule-based transliteration for the 9 Indian scripts.
#     All 9 Unicode blocks share one layout (same letter = same offset from the block start),
#     so one table covers Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam.
#     Output uses English-style spelling because Source 1 names are English words in Latin letters.
# ---------------------------------------------------------------------
CONS = {0x15:"k",0x16:"kh",0x17:"g",0x18:"gh",0x19:"n",0x1A:"ch",0x1B:"chh",0x1C:"j",0x1D:"jh",0x1E:"n",
        0x1F:"t",0x20:"th",0x21:"d",0x22:"dh",0x23:"n",0x24:"t",0x25:"th",0x26:"d",0x27:"dh",0x28:"n",0x29:"n",
        0x2A:"p",0x2B:"ph",0x2C:"b",0x2D:"bh",0x2E:"m",0x2F:"y",0x30:"r",0x31:"r",0x32:"l",0x33:"l",0x34:"l",
        0x35:"v",0x36:"sh",0x37:"sh",0x38:"s",0x39:"h",
        0x58:"q",0x59:"kh",0x5A:"gh",0x5B:"z",0x5C:"r",0x5D:"rh",0x5E:"f",0x5F:"y"}
VOW = {0x05:"a",0x06:"a",0x07:"i",0x08:"i",0x09:"u",0x0A:"u",0x0B:"ri",0x0C:"li",0x0D:"e",0x0E:"e",0x0F:"e",
       0x10:"ai",0x11:"o",0x12:"o",0x13:"o",0x14:"au",0x60:"ri",0x61:"li",0x72:"e",0x73:"u",0x74:"u"}
SIGN = {0x3E:"a",0x3F:"i",0x40:"i",0x41:"u",0x42:"u",0x43:"ri",0x44:"ri",0x45:"e",0x46:"e",0x47:"e",0x48:"ai",
        0x49:"o",0x4A:"o",0x4B:"o",0x4C:"au",0x62:"li",0x63:"li",0x55:"",0x56:"ai",0x57:"au"}
NUKTA_MAP = {"k":"q","g":"gh","j":"z","d":"r","dh":"rh","ph":"f"}
CHILLU = {0x0D7A:"n",0x0D7B:"n",0x0D7C:"r",0x0D7D:"l",0x0D7E:"l",0x0D7F:"k",0x0D54:"m",0x0D55:"y",0x0D56:"l"}
_INDIC = re.compile(r"[ऀ-ൿ]")

def indic_word(w):
    """One word in an Indian script -> Latin letters (Latin characters pass through)."""
    w = w.replace("റ്റ", "ട").replace("ന്റ", "ന്ട")  # Malayalam tta/nta
    out, pend = [], None
    def flush(v):
        nonlocal pend
        if pend is not None:
            out.append(pend + (v if v is not None else "\x00"))   # \x00 = inherent 'a', decided below
            pend = None
    for ch in w:
        o = ord(ch)
        if o in CHILLU:
            flush(None); out.append(CHILLU[o]); continue
        if not (0x0900 <= o < 0x0D80):
            flush(None)
            if ch not in "‌‍":
                out.append(unidecode(ch))
            continue
        b = o & ~0x7F; k = o - b
        if k in CONS:
            flush(None); pend = CONS[k]
        elif b == 0x0980 and k == 0x4E:          # Bengali khanda ta
            flush(None); out.append("t")
        elif k == 0x3C:                          # nukta: ka->qa, ja->za, pha->fa ...
            if pend is not None: pend = NUKTA_MAP.get(pend, pend)
        elif k in SIGN:
            flush(SIGN[k])
        elif k == 0x4D:                          # virama: no vowel
            flush("")
        elif k in VOW:
            flush(None); out.append(VOW[k])
        elif k in (0x01, 0x02) or (b == 0x0A00 and k == 0x70):
            flush(None); out.append("\x01")      # nasal sign
        elif k == 0x03:
            flush(None); out.append("h")
        elif 0x66 <= k <= 0x6F:
            flush(None); out.append(str(k - 0x66))
        elif k == 0x50:
            flush(None); out.append("om")
        else:
            flush(None)
    flush(None)
    s = "".join(out)
    s = re.sub(r"\x00$", "", s)                  # word-final inherent vowel is silent: राम -> ram
    s = s.replace("\x00", "a")
    s = re.sub(r"\x01(?=[pbm])", "m", s).replace("\x01", "n")
    return s.lower()

# Filled by learn_dicts() from the training pairs (Source 1 English name <-> Source 2/3 Indian-script name).
NAME_DICT = {}      # transliterated word -> English word, e.g. "praivet" -> "private", "pra." -> "pvt"
SEG_STATE = {}      # Indian-script address part -> state code, e.g. "पश्चिमबङ्ग" -> "wb"
VOCAB = {}          # English word -> cost, used to split website-style names

# ---------------------------------------------------------------------
# 2b. Cleaning helpers (v1 rules kept, plus transliteration/splitting)
# ---------------------------------------------------------------------
ABBR = {"rd":"road","st":"street","ave":"avenue","av":"avenue","blvd":"boulevard","bd":"boulevard","hwy":"highway",
        "dr":"drive","ln":"lane","ct":"court","pl":"place","pkwy":"parkway","cir":"circle","ste":"suite","fl":"floor",
        "apt":"apartment","no":"number","nr":"near","opp":"opposite","bldg":"building","ind":"industrial",
        "dist":"district","r":"rue","ch":"chemin","n":"north","s":"south","e":"east","w":"west","mt":"mount",
        "ft":"fort","hts":"heights","sq":"square","imp":"impasse","all":"allee","trl":"trail","ter":"terrace",
        "cres":"crescent","expy":"expressway","fwy":"freeway","rte":"route","hno":"house","flr":"floor",
        "tk":"trunk","cty":"county","sec":"sector","sect":"sector","ph":"phase","mg":"marg","nagr":"nagar"}
NULLS = {"null", "na", "none", "nan"}
LEGAL_SK = {"lmtd","ltd","prwt","pwt","llc","llp","inc","ncrprtd","crp","crprtn","c","cmpny","plc","srl","ss","sa",
            "sc","erl","snc","gmbh","t","m","s","d","dba","lp","pc","pllc","pa","ms","and","ss","sas","ss","eurl",
            "sci","ci","smt","sr","pt","co","cmpny",
            # filler words (skeleton form): of, the, de/du/d', des, la/le/l', les, et, en, au/aux
            "of","ds","l","ls","et","en","a","aks"}
WEB = re.compile(r"https?://|www\.|\.(?:com|net|org|in|co|io|biz|fr|us)\b|^#|\s#")

def base(s):
    s = str(s).lower()
    s = re.sub(r"<?null>?|n/a", " ", s)
    s = re.sub(r"https?://|www\.|\.(com|net|org|in|co|io|biz|fr|us)\b", " ", s)
    s = s.replace("&", " and ").replace("+", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def to_latin(s, use_dict=True):
    """Indian-script words -> Latin (dictionary first, then rules); everything else -> unidecode."""
    s = str(s)
    if _INDIC.search(s):
        ws = []
        for w in s.split():
            if _INDIC.search(w):
                t = indic_word(w)
                ws.append(NAME_DICT.get(t, t) if use_dict else t)
            else:
                ws.append(w)
        s = " ".join(ws)
    return unidecode(s).lower()

def skel_tok(t):
    """Spelling-robust 'skeleton' of a word (v1): drop vowels, ph->f, bh->b, collapse double letters."""
    if not t or t.isdigit():
        return t
    t = t.replace("0", "o").replace("1", "l") if re.search(r"[a-z]", t) else t
    t = re.sub(r"ph", "f", t)
    t = re.sub(r"([bkgtdcs])h", r"\1", t)
    t = t.replace("v", "w").replace("q", "k").replace("z", "s").replace("x", "ks")
    t = t[0] + re.sub(r"[aeiouy]", "", t[1:])
    return re.sub(r"(.)\1+", r"\1", t)

_PH = str.maketrans({"b": "p", "g": "k", "d": "t", "j": "c", "c": "k", "w": "w", "s": "s"})
def phon_tok(t):
    """Coarser 'sound' key: skeleton + voiced=voiceless (Tamil script has no b/g/d: பிசினஸ் = pisinas = business)."""
    return re.sub(r"(.)\1+", r"\1", skel_tok(t).translate(_PH)) if t and not t.isdigit() else t

def segment(tok):
    """Split a glued word using word costs learned from Source 1 names ('colonialcertifiedtire' ->
    'colonial certified tire'). Returns None when no clean split exists."""
    n = len(tok)
    if n < 6 or not VOCAB:
        return None
    best = [0.0] + [1e9] * n; back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i - 1):          # pieces of 2+ letters
            c = VOCAB.get(tok[j:i])
            if c is not None and best[j] + c < best[i]:
                best[i] = best[j] + c; back[i] = j
    if best[n] >= 1e9:
        return None
    parts, i = [], n
    while i > 0:
        parts.append(tok[back[i]:i]); i = back[i]
    parts.reverse()
    return parts if 1 < len(parts) <= 5 else None

def clean_name(raw):
    """Returns (clean name, flags) where flags = 1 web-style, 2 Indian script, 4 split applied."""
    s = str(raw); flag = 0
    if "|" in s:                                          # "Dental Colonial | www.dentalcol.com" -> keep the real name
        parts = [p for p in s.split("|") if p.strip()]
        keep = [p for p in parts if not WEB.search(p)]
        s = " ".join(keep or parts)
    if WEB.search(s):
        flag |= 1
    if _INDIC.search(s):
        flag |= 2
    s = base(to_latin(s))
    toks = []
    for t in s.split():
        t2 = t.replace("0", "o").replace("1", "l") if re.search(r"[a-z]", t) and re.search(r"\d", t) else t
        if flag & 1 and t2 not in VOCAB and len(t2) >= 6 and t2.isalpha():   # only website-style names
            sp = segment(t2)
            if sp:
                toks.extend(sp); flag |= 4; continue
        toks.append(t)
    return " ".join(toks), flag

# ---------------------------------------------------------------------
# 2c. States (v1 tables) + address parsing
# ---------------------------------------------------------------------
US = {"alabama":"al","alaska":"ak","arizona":"az","arkansas":"ar","california":"ca","colorado":"co","connecticut":"ct",
"delaware":"de","florida":"fl","georgia":"ga","hawaii":"hi","idaho":"id","illinois":"il","indiana":"in","iowa":"ia",
"kansas":"ks","kentucky":"ky","louisiana":"la","maine":"me","maryland":"md","massachusetts":"ma","michigan":"mi",
"minnesota":"mn","mississippi":"ms","missouri":"mo","montana":"mt","nebraska":"ne","nevada":"nv","new hampshire":"nh",
"new jersey":"nj","new mexico":"nm","new york":"ny","north carolina":"nc","north dakota":"nd","ohio":"oh","oklahoma":"ok",
"oregon":"or","pennsylvania":"pa","rhode island":"ri","south carolina":"sc","south dakota":"sd","tennessee":"tn",
"texas":"tx","utah":"ut","vermont":"vt","virginia":"va","washington":"wa","west virginia":"wv","wisconsin":"wi",
"wyoming":"wy","district of columbia":"dc","puerto rico":"pr"}
IN = {"andhra pradesh":"ap","arunachal pradesh":"ar","assam":"as","bihar":"br","chhattisgarh":"cg","goa":"ga",
"gujarat":"gj","haryana":"hr","himachal pradesh":"hp","jharkhand":"jh","karnataka":"ka","kerala":"kl",
"madhya pradesh":"mp","maharashtra":"mh","manipur":"mn","meghalaya":"ml","mizoram":"mz","nagaland":"nl","odisha":"od",
"orissa":"od","punjab":"pb","rajasthan":"rj","sikkim":"sk","tamil nadu":"tn","tamilnadu":"tn","telangana":"ts",
"tripura":"tr","uttar pradesh":"up","uttarakhand":"uk","uttaranchal":"uk","west bengal":"wb","delhi":"dl",
"new delhi":"dl","jammu and kashmir":"jk","ladakh":"la","puducherry":"py","pondicherry":"py","chandigarh":"ch",
"andaman and nicobar islands":"an","lakshadweep":"ld","dilli":"dl","paschimbanga":"wb","pashchim banga":"wb"}
# France (test only): regions and the departments seen in them. Codes start with "f" so they never clash.
FR = {"hauts de france":"fhdf","nord":"fhdf","pas de calais":"fhdf","aisne":"fhdf","oise":"fhdf","somme":"fhdf",
"nouvelle aquitaine":"fnaq","gironde":"fnaq","landes":"fnaq","dordogne":"fnaq","pyrenees atlantiques":"fnaq",
"lot et garonne":"fnaq","charente":"fnaq","charente maritime":"fnaq","vienne":"fnaq","haute vienne":"fnaq",
"deux sevres":"fnaq","correze":"fnaq","creuse":"fnaq",
"pays de la loire":"fpdl","loire atlantique":"fpdl","maine et loire":"fpdl","vendee":"fpdl","sarthe":"fpdl",
"mayenne":"fpdl","ile de france":"fidf","paris":"fidf","bretagne":"fbre","normandie":"fnor","grand est":"fges",
"occitanie":"focc","auvergne rhone alpes":"fara","bourgogne franche comte":"fbfc","centre val de loire":"fcvl",
"provence alpes cote d azur":"fpac","corse":"fcor"}
MERGE_ST = {"ts": "ap"}            # Telangana was split from Andhra Pradesh; the data mixes them
_STATE, _EXACT = {}, {}
for _d in (US, IN):
    for _full, _code in _d.items():
        _STATE[tuple(skel_tok(t) for t in _full.split())] = _code
        _EXACT[_full] = _code              # exact spelling: catches short names like Ohio, Iowa, Utah, Goa
_FR = dict(FR)                             # French names only count when they are a whole address part
_CODES = set(US.values()) | set(IN.values())

def seg_states(seg_raw, seg_lat):
    """State codes found in one comma-separated address part."""
    found = set()
    if seg_raw.strip() in SEG_STATE:
        found.add(SEG_STATE[seg_raw.strip()])
    toks = re.sub(r"[^a-z ]", " ", seg_lat).split()
    if not toks:
        return found
    whole = " ".join(toks)
    if whole in _FR:
        found.add(_FR[whole]); return found
    if whole in _EXACT:
        found.add(_EXACT[whole]); return found
    if len(toks) == 1 and toks[0] in _CODES:
        found.add(toks[0]); return found
    sk = [skel_tok(t) for t in toks]
    for n in (4, 3, 2, 1):
        for i in range(len(sk) - n + 1):
            key = tuple(sk[i:i + n])
            if key in _STATE and (n > 1 or len(key[0]) >= 3):
                found.add(_STATE[key])
    return found

FILLER = {"de","du","des","la","le","les","l","d","et","of","the","and","a","au","aux","en","sur"}
STYPE = {"road","street","avenue","boulevard","highway","drive","lane","court","place","parkway","circle","way",
         "trail","terrace","crescent","expressway","freeway","route","rue","chemin","impasse","allee","quai","cours",
         "marg","path","pike","loop","run","row","square","plaza","alley","point","ridge","cove","bend","pass",
         "hollow","crossing","landing","walk","esplanade","promenade","sentier","voie","cite","residence"}
UNITW = {"apartment","suite","floor","unit","box","building","flat","shop","plot","door","room","office","house",
         "block","tower","wing","bldg","khasra","kh","survey","gat","ward","sector","phase","premises","pobox"}
UNITRE = re.compile(r"^(?:#|number\b|po\b|p o\b)")

def norm_seg(seg_raw):
    """One comma part of an address -> list of clean words (abbreviations expanded, 'St Nazaire' = Saint)."""
    toks = [t for t in base(to_latin(seg_raw, use_dict=False)).split() if t not in NULLS]
    out = []
    for i, t in enumerate(toks):
        if t in ("st", "ste") and i == 0 and len(toks) > 1 and toks[1].isalpha() and not any(x.isdigit() for x in toks):
            out.append("saint" if t == "st" else "sainte")
        else:
            out.append(ABBR.get(t, t))
    return out

def parse_addr(raw):
    """Split an address into parts. Returns dict of strings:
       hn    house/door number of the street part
       street street name words (skeleton), without number or street type
       unit  numbers found in unit/flat/floor/plot parts
       locs  other parts (city, district, locality), each as skeleton text, joined by '|'
       city  the locality part closest to the state (usually the city)
       nums  all numbers
       states state codes"""
    raw = str(raw)
    hn = street = ""; units, locs, states, nums = [], [], set(), []
    for seg_raw in raw.split(","):
        toks = norm_seg(seg_raw)
        if not toks:
            continue
        st = seg_states(seg_raw, " ".join(toks))
        nums.extend(re.findall(r"\d+", " ".join(toks)))
        alpha = [t for t in toks if t.isalpha()]
        if st and len(alpha) <= 4 and not any(t in STYPE for t in alpha):
            states |= st; continue                       # pure state part (e.g. "Texas", "UP")
        states |= st
        if toks[0] in UNITW or UNITRE.match(" ".join(toks)) or (toks[0] == "po" and "box" in toks):
            units.extend(re.findall(r"\d+", " ".join(toks)) or [t for t in toks[1:2]])
            if not any(t in STYPE for t in toks):
                continue
        has_type = any(t in STYPE for t in toks)
        if not street and (has_type or re.match(r"^\d", toks[0])) and alpha:
            m = re.match(r"^(\d+)", toks[0])
            if m:
                hn = m.group(1)
            street = " ".join(skel_tok(t) for t in alpha if t not in STYPE and t not in UNITW
                              and t not in FILLER) or " ".join(
                skel_tok(t) for t in alpha)
            continue
        if alpha:
            locs.append(" ".join(skel_tok(t) for t in alpha if t not in UNITW and t not in {"city", "district"}) or
                        " ".join(skel_tok(t) for t in alpha))
    locs = [l for l in dict.fromkeys(locs) if l]
    return {"hn": hn, "street": street, "unit": " ".join(dict.fromkeys(units)), "locs": "|".join(locs),
            "city": locs[-1] if locs else "", "nums": " ".join(dict.fromkeys(nums)),
            "states": "|".join(sorted({MERGE_ST.get(x, x) for x in states}))}

# ---------------------------------------------------------------------
# 2d. prepare(): all cleaned columns, on all CPU cores
# ---------------------------------------------------------------------
COLS = ["name_b", "name_sk", "name_skc", "name_ph", "nflag", "addr_n", "addr_sk",
        "hn", "street", "unit", "locs", "city", "nums", "states"]

def _clean_rows(args):
    rows, dicts = args
    global NAME_DICT, SEG_STATE, VOCAB
    NAME_DICT, SEG_STATE, VOCAB = dicts
    out = []
    for name, addr in rows:
        nb, flag = clean_name(name)
        sk = [skel_tok(t) for t in nb.split()]
        core = [t for t in sk if t not in LEGAL_SK] or sk
        corep = [phon_tok(t) for t, s in zip(nb.split(), sk) if s not in LEGAL_SK] or [phon_tok(t) for t in nb.split()]
        an = " ".join(t for seg in str(addr).split(",") for t in norm_seg(seg))
        pa = parse_addr(addr)
        out.append((nb, " ".join(core), "".join(core), " ".join(corep), flag, an,
                    " ".join(skel_tok(t) for t in an.split()),
                    pa["hn"], pa["street"], pa["unit"], pa["locs"], pa["city"], pa["nums"], pa["states"]))
    return out

def prepare(df):
    df = df.reset_index(drop=True)
    names, addrs = df.business_name.tolist(), df.business_address.tolist()
    df = df.drop(columns=["business_name", "business_address"])
    step = 50_000; dicts = (NAME_DICT, SEG_STATE, VOCAB)
    jobs = ((list(zip(names[i:i + step], addrs[i:i + step])), dicts) for i in range(0, len(names), step))
    cols = [[] for _ in COLS]
    with Pool(N_CPU) as pool:
        for chunk in pool.imap(_clean_rows, jobs):          # stream results: keeps memory low
            for j, col in enumerate(zip(*chunk)):
                cols[j].extend(col)
    del names, addrs
    for j, c in enumerate(COLS):
        df[c] = cols[j]; cols[j] = None
    df["nflag"] = df.nflag.astype(np.int8)
    df["alen"] = df.addr_n.str.len().astype(np.int32)       # only the length of the plain address is used
    df.drop(columns=["addr_n"], inplace=True)
    gc.collect()
    return df

# ---------------------------------------------------------------------
# 2e. Learn the word lists from the provided training files only.
# ---------------------------------------------------------------------
def learn_vocab(name_lists):
    """Word costs for splitting glued names: words from Source 1 names (train + test S1 are clean Latin)."""
    cnt = collections.Counter()
    for names in name_lists:
        for n in names:
            cnt.update(base(unidecode(str(n))).split())
    tot = sum(cnt.values())
    # pieces of 3+ letters, or very common 2-letter words ("of", "de", "co"); a small fixed penalty per piece
    return {w: math.log(tot / c) + 3 for w, c in cnt.items()
            if w.isalpha() and ((len(w) >= 3 and c >= 5) or (len(w) == 2 and c >= 2000))}

def learn_dicts(s1, gt, others):
    """s1: train Source 1 (raw), gt: ground truth, others: list of raw Source 2/3 frames.
    Aligns words of Indian-script names with the true English name, word by word, when the word counts match."""
    link = {}
    for r in gt.itertuples():
        for c in r.matched_entity_ids.split(","):
            if c:
                link[c] = r.source1_entity_id
    s1n = dict(zip(s1.entity_id, s1.business_name)); s1a = dict(zip(s1.entity_id, s1.business_address))
    wc = collections.defaultdict(collections.Counter); sc = collections.defaultdict(collections.Counter)
    for B in others:
        m = B.business_name.str.contains(r"[ऀ-ൿ]", regex=True) | \
            B.business_address.str.contains(r"[ऀ-ൿ]", regex=True)
        for eid, n, a in zip(B.entity_id[m], B.business_name[m], B.business_address[m]):
            s = link.get(eid)
            if s is None:
                continue
            ta = n.split(); tb = re.sub(r"[^a-z0-9 ]", " ", unidecode(s1n[s]).lower()).split()
            if len(ta) == len(tb):
                for x, y in zip(ta, tb):
                    if _INDIC.search(x):
                        wc[indic_word(x)][y] += 1
            st = set()
            for seg in s1a[s].split(","):
                st |= seg_states(seg, base(unidecode(seg)))
            if len(st) == 1:
                for seg in a.split(","):
                    if _INDIC.search(seg):
                        sc[seg.strip()][next(iter(st))] += 1
    nd = {}
    for k, c in wc.items():
        y, n = c.most_common(1)[0]
        if n >= 3 and n / sum(c.values()) >= 0.6:
            nd[k] = y
    sd = {}
    for k, c in sc.items():
        y, n = c.most_common(1)[0]
        if n >= 5 and n / sum(c.values()) >= 0.8:
            sd[k] = MERGE_ST.get(y, y)
    return nd, sd

# ---------------------------------------------------------------------
# 3. Shortlist ("blocking").
#    (a) v1: per state, TF-IDF top-k by name (char 3-grams of skeleton) and by address words.
#    (b) new: exact keys built from the parsed parts. Any candidate that shares
#        house number + first street word, or city + first core-name word, joins the shortlist.
# ---------------------------------------------------------------------
def _vec_name():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 3), dtype=np.float32, sublinear_tf=True)
def _vec_addr():
    return TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), dtype=np.float32, sublinear_tf=True)

def exact_keys(D):
    """Three lists of blocking keys per record ('' = no key):
    house number + first street word, city + first core-name word, whole core name."""
    k1 = [f"{h}#{s.split()[0]}" if h and s else "" for h, s in zip(D.hn, D.street)]
    k2 = [f"{c}#{n.split()[0]}" if c and n else "" for c, n in zip(D.city, D.name_sk)]
    k3 = [n if len(n) >= 4 else "" for n in D.name_skc]
    return k1, k2, k3

class Index:
    """Shortlist index over one pool of candidate records (one country of Source 2 or Source 3)."""
    def __init__(self, B, k_state=15, k_unk=10, max_block=30):
        self.B, self.k_state, self.max_block = B, k_state, max_block
        self.cache = {}
        self.members = {}
        for pos, lst in enumerate(B.states.str.split("|")):
            for s in lst:
                if s:
                    self.members.setdefault(s, []).append(pos)
        self.unknown = np.flatnonzero(B.states.to_numpy() == "")
        # many unknown states (France often has no region): give that pool the full k
        self.k_unk = k_state if len(self.unknown) > 0.2 * len(B) else k_unk
        self.keys = []
        for ks in exact_keys(B):
            d = {}
            for pos, k in enumerate(ks):
                if k:
                    d.setdefault(k, []).append(pos)
            self.keys.append({k: np.asarray(v, np.int64) for k, v in d.items() if len(v) <= max_block})

    def _build(self, key, pos):
        if key in self.cache:
            return self.cache[key]
        pos = np.asarray(pos, dtype=np.int64)
        entry = {"pos": pos}
        for col, mk in (("name_skc", _vec_name), ("addr_sk", _vec_addr)):
            try:
                v = mk(); M = v.fit_transform(self.B[col].to_numpy()[pos])
                entry[col] = (v, M.T.tocsr())
            except ValueError:
                entry[col] = None
        self.cache[key] = entry
        return entry

    def query(self, A, thr=0.1, chunk=40_000):
        """Returns DataFrame(a, b, sim_name, sim_addr, kx): a = row in A, b = row in self.B,
        kx = bit mask of exact keys shared (1 = house number + street, 2 = city + name word, 4 = same name)."""
        out = []
        ast = A.states.str.split("|").tolist()
        groups = {}
        for i, lst in enumerate(ast):
            for s in lst:
                groups.setdefault(s, []).append(i)
        jobs = []
        for s, rows in groups.items():
            if s == "":
                jobs.append(("__all__", np.arange(len(self.B)), rows, self.k_state))
            elif s in self.members:
                jobs.append((s, self.members[s], rows, self.k_state))
        known = [i for i, lst in enumerate(ast) if lst != [""]]
        if len(self.unknown) and known:
            jobs.append(("__unknown__", self.unknown, known, self.k_unk))
        for key, pos, rows, k in jobs:
            e = self._build(key, pos)
            rows = np.asarray(rows)
            for col, tag in (("name_skc", 0), ("addr_sk", 1)):
                if e[col] is None:
                    continue
                v, BT = e[col]
                texts = A[col].to_numpy()[rows]
                for i in range(0, len(rows), chunk):
                    C = sp_matmul_topn(v.transform(texts[i:i + chunk]), BT, top_n=k, threshold=thr,
                                       n_threads=N_CPU).tocoo()
                    out.append((rows[i + C.row], e["pos"][C.col], C.data, tag))
        for bit, (ka, kb) in enumerate(zip(exact_keys(A), self.keys)):
            ra, rb = [], []
            for i, key in enumerate(ka):
                hit = kb.get(key) if key else None
                if hit is not None:
                    ra.append(np.full(len(hit), i, np.int64)); rb.append(hit)
            if ra:
                ra = np.concatenate(ra); rb = np.concatenate(rb)
                out.append((ra, rb, np.zeros(len(ra), np.float32), 2 + bit))
        if not out:
            return pd.DataFrame({"a": [], "b": [], "sim_name": [], "sim_addr": [], "kx": []})
        a = np.concatenate([o[0] for o in out]).astype(np.int64)
        b = np.concatenate([o[1] for o in out]).astype(np.int64)
        sim = np.concatenate([o[2] for o in out]).astype(np.float32)
        tag = np.concatenate([np.full(len(o[0]), o[3], np.int8) for o in out])
        df = pd.DataFrame({"key": a * len(self.B) + b,
                           "sim_name": np.where(tag == 0, sim, np.nan),
                           "sim_addr": np.where(tag == 1, sim, np.nan),
                           "kx": np.where(tag >= 2, 1 << np.maximum(tag - 2, 0), 0).astype(np.int8)})
        df = df.groupby("key", sort=False).agg(sim_name=("sim_name", "max"), sim_addr=("sim_addr", "max"),
                                               kx=("kx", "sum")).reset_index()
        df["a"] = (df.key // len(self.B)).astype(np.int32)
        df["b"] = (df.key % len(self.B)).astype(np.int32)
        return df.drop(columns="key")

# ---------------------------------------------------------------------
# 4. Features: how similar is each (Source 1, candidate) pair?
# ---------------------------------------------------------------------
FULL = [("tset", fuzz.token_set_ratio), ("tsort", fuzz.token_sort_ratio), ("ratio", fuzz.ratio),
        ("partial", fuzz.partial_ratio), ("jw", JaroWinkler.normalized_similarity)]

def _sets(arr):
    return [set(s.split()) if s else set() for s in arr]

def _jacc(p, q):
    return np.array([len(x & y) / len(x | y) if (x or y) else -1 for x, y in zip(p, q)], np.float32)

def _best_loc(la, lb):
    """Best JW similarity between any locality part of A and any of B (order of parts does not matter)."""
    out = np.full(len(la), -1, np.float32)
    for i, (x, y) in enumerate(zip(la, lb)):
        if x and y:
            xs, ys = x.split("|")[:5], y.split("|")[:5]
            out[i] = max(JaroWinkler.normalized_similarity(p, q) for p in xs for q in ys)
    return out

# ---------------------------------------------------------------------
# 3b. Cheap first stage. The wide shortlist (~100 per business) is scored with a few fast
#     features and a small LightGBM; only the best K1 per business and source are kept.
#     Only those reach the full feature set, the main model and candidate_pairs.tsv.
# ---------------------------------------------------------------------
K1 = 6                     # kept per business per source (Source 2 + Source 3 -> at most 12)
CHEAP = ["sim_name", "sim_addr", "kx", "nskc_ratio", "nskc_partial", "ask_ratio", "ask_partial", "nph_ratio",
         "cand_addr_len", "s1_addr_len", "cand_name_len", "s1_name_len"]

def cheap_features(P, A, B):
    """Same definitions as the matching columns of features(), so the first stage can be trained on them."""
    a, b = P.a.to_numpy(), P.b.to_numpy()
    g = lambda D, col, idx: D[col].to_numpy()[idx]
    f = {"sim_name": P.sim_name.to_numpy(np.float32), "sim_addr": P.sim_addr.to_numpy(np.float32),
         "kx": P.kx.to_numpy().astype(np.float32)}
    for col, pre, nm, sc in (("name_skc", "nskc", "ratio", fuzz.ratio), ("name_skc", "nskc", "partial", fuzz.partial_ratio),
                             ("addr_sk", "ask", "ratio", fuzz.ratio), ("addr_sk", "ask", "partial", fuzz.partial_ratio),
                             ("name_ph", "nph", "ratio", fuzz.ratio)):
        f[f"{pre}_{nm}"] = cpdist(g(A, col, a).tolist(), g(B, col, b).tolist(), scorer=sc, workers=N_CPU).astype(np.float32)
    f["cand_addr_len"] = g(B, "alen", b).astype(np.float32); f["s1_addr_len"] = g(A, "alen", a).astype(np.float32)
    f["cand_name_len"] = np.fromiter((len(s) for s in g(B, "name_b", b)), np.float32, len(b))
    f["s1_name_len"] = np.fromiter((len(s) for s in g(A, "name_b", a)), np.float32, len(a))
    return np.column_stack([f[c] for c in CHEAP])

def top_k(group, score, k=K1):
    """Boolean mask: the k best scores within each group."""
    r = pd.DataFrame({"g": group, "s": score}).groupby("g")["s"].rank(ascending=False, method="first")
    return (r <= k).to_numpy()

def prune(P, A, B, stage1):
    """Wide shortlist -> the K1 best candidates per business, by the first-stage model."""
    if len(P) == 0:
        return P
    q = stage1.predict(cheap_features(P, A, B), num_threads=N_CPU)
    return P[top_k(P.a.to_numpy(), q)].reset_index(drop=True)

def context_features(f, group):
    """How each candidate compares with the other kept candidates of the same business."""
    v = f["nsk_tset"].to_numpy() + f["ask_tset"].to_numpy()
    grp = pd.DataFrame({"a": group, "v": v}).groupby("a")["v"]
    f["rank_s1"] = grp.rank(ascending=False, method="min").to_numpy(np.float32)
    f["gap_s1"] = (grp.transform("max").to_numpy() - v).astype(np.float32)
    f["n_cand_s1"] = grp.transform("size").to_numpy(np.float32)
    return f

def features(P, A, B, is_s3, chunk=400_000):
    """Pair features, computed in chunks of pairs to keep memory low, then the per-S1 context features."""
    parts = [_pair_features(P.iloc[i:i + chunk], A, B, is_s3) for i in range(0, len(P), chunk)]
    f = pd.concat(parts, ignore_index=True) if parts else _pair_features(P, A, B, is_s3)
    del parts
    f = context_features(f, P.a.to_numpy())
    return f.astype(np.float32)

def _pair_features(P, A, B, is_s3):
    a, b = P.a.to_numpy(), P.b.to_numpy()
    g = lambda D, col, idx: D[col].to_numpy()[idx]
    f = pd.DataFrame({"sim_name": P.sim_name.to_numpy(np.float32), "sim_addr": P.sim_addr.to_numpy(np.float32),
                      "kx": P.kx.to_numpy()})
    # --- names (v1) + sound key (new)
    for col, pre, scorers in (("name_b", "nb", FULL), ("name_sk", "nsk", FULL),
                              ("name_skc", "nskc", [("ratio", fuzz.ratio), ("partial", fuzz.partial_ratio)]),
                              ("name_ph", "nph", [("tset", fuzz.token_set_ratio), ("ratio", fuzz.ratio)]),
                              ("addr_sk", "ask", [("tset", fuzz.token_set_ratio), ("ratio", fuzz.ratio),
                                                  ("partial", fuzz.partial_ratio)])):
        x, y = g(A, col, a).tolist(), g(B, col, b).tolist()
        for nm, sc in scorers:
            f[f"{pre}_{nm}"] = cpdist(x, y, scorer=sc, workers=N_CPU).astype(np.float32)
    na, nb_ = _sets(g(A, "name_sk", a)), _sets(g(B, "name_sk", b))
    f["name_jacc"] = _jacc(na, nb_)
    dflt = math.log(max(len(B), 2))
    f["name_idf"] = np.array([sum(IDF.get(t, dflt) for t in x & y) / sum(IDF.get(t, dflt) for t in x | y)
                              if (x | y) else -1 for x, y in zip(na, nb_)], np.float32)
    f["name_idf_miss"] = np.array([sum(IDF.get(t, dflt) for t in x - y) for x, y in zip(na, nb_)], np.float32)
    f["name_first_eq"] = np.array([(x.split()[:1] == y.split()[:1]) if x and y else -1
                                   for x, y in zip(g(A, "name_sk", a), g(B, "name_sk", b))], np.int8)
    # --- addresses: whole-string numbers (v1)
    nl, nr = _sets(g(A, "nums", a)), _sets(g(B, "nums", b))
    f["num_jacc"] = _jacc(nl, nr)
    f["num_contain"] = np.array([len(p & q) / len(q) if q else -1 for p, q in zip(nl, nr)], np.float32)
    # --- addresses: parsed parts (new)
    ha, hb = g(A, "hn", a), g(B, "hn", b)
    f["hn_eq"] = np.array([-1 if not (x and y) else int(x.lstrip("0") == y.lstrip("0")) for x, y in zip(ha, hb)], np.int8)
    f["hn_in"] = np.array([-1 if not x else int(x in q) for x, q in zip(ha, nr)], np.int8)
    sa_, sb_ = g(A, "street", a).tolist(), g(B, "street", b).tolist()
    miss = np.array([not (x and y) for x, y in zip(sa_, sb_)])
    for nm, sc in (("ratio", fuzz.ratio), ("tset", fuzz.token_set_ratio), ("partial", fuzz.partial_ratio)):
        v = cpdist(sa_, sb_, scorer=sc, workers=N_CPU).astype(np.float32); v[miss] = -1
        f[f"street_{nm}"] = v
    ca, cb = g(A, "city", a).tolist(), g(B, "city", b).tolist()
    v = cpdist(ca, cb, scorer=JaroWinkler.normalized_similarity, workers=N_CPU).astype(np.float32)
    v[np.array([not (x and y) for x, y in zip(ca, cb)])] = -1
    f["city_jw"] = v
    f["loc_best"] = _best_loc(g(A, "locs", a), g(B, "locs", b))
    la, lb = [set(s.replace("|", " ").split()) for s in g(A, "locs", a)], [set(s.replace("|", " ").split()) for s in g(B, "locs", b)]
    f["loc_jacc"] = _jacc(la, lb)
    ua, ub = _sets(g(A, "unit", a)), _sets(g(B, "unit", b))
    f["unit_rel"] = np.array([-1 if not (x and y) else int(bool(x & y)) for x, y in zip(ua, ub)], np.int8)
    sa, sb = g(A, "states", a), g(B, "states", b)
    f["state_rel"] = np.array([-1 if (not p or not q) else (1 if set(p.split("|")) & set(q.split("|")) else 0)
                               for p, q in zip(sa, sb)], np.int8)
    # --- simple facts
    f["name_exact"] = (g(A, "name_skc", a) == g(B, "name_skc", b)).astype(np.int8)
    f["cand_addr_len"] = g(B, "alen", b)
    f["s1_addr_len"] = g(A, "alen", a)
    f["cand_name_len"] = np.fromiter((len(s) for s in g(B, "name_b", b)), np.int32, len(b))
    f["s1_name_len"] = np.fromiter((len(s) for s in g(A, "name_b", a)), np.int32, len(a))
    f["cand_flag"] = g(B, "nflag", b)
    f["cand_has_street"] = (np.array([bool(x) for x in sb_])).astype(np.int8)
    f["is_s3"] = np.int8(is_s3)
    # how common is this name in the pool? a common name ("Sai Enterprises") is weaker evidence
    f["a_name_freq"] = g(A, "nfreq", a).astype(np.float32)
    f["b_name_freq"] = g(B, "nfreq", b).astype(np.float32)
    # how many Source 1 businesses carry this name? (each candidate belongs to at most one of them)
    f["a_s1_freq"] = g(A, "s1freq", a).astype(np.float32)
    f["b_s1_freq"] = g(B, "s1freq", b).astype(np.float32)
    return f

def _name_keys_job(args):
    names, dicts = args
    global NAME_DICT, SEG_STATE, VOCAB
    NAME_DICT, SEG_STATE, VOCAB = dicts
    out = []
    for n in names:
        nb, _ = clean_name(n)
        sk = [skel_tok(t) for t in nb.split()]
        out.append("".join([t for t in sk if t not in LEGAL_SK] or sk))
    return out

def s1_name_counts(s1_raw):
    """Count of each cleaned core name over a whole Source 1 file, per country."""
    names = s1_raw.business_name.tolist(); step = 100_000; dicts = (NAME_DICT, SEG_STATE, VOCAB)
    with Pool(N_CPU) as pool:
        keys = [k for ch in pool.map(_name_keys_job, [(names[i:i + step], dicts) for i in range(0, len(names), step)])
                for k in ch]
    return pd.Series(keys).groupby([s1_raw.country.to_numpy(), np.array(keys)]).size()

def add_s1freq(D, counts):
    D["s1freq"] = pd.MultiIndex.from_arrays([D.country, D.name_skc]).map(counts).fillna(0).to_numpy(np.float32)

IDF = {}

def add_freq(Ac, Bc):
    """nfreq = how many records in this candidate pool carry the same cleaned core name.
    A common name ("Sai Enterprises") is weaker evidence than a rare one.
    Also sets IDF: how rare each name word is in this pool (generic words like 'association' score low)."""
    wc = collections.Counter(t for n in Bc.name_sk for t in set(n.split()))
    IDF.clear(); IDF.update({w: math.log(len(Bc) / c) for w, c in wc.items()})
    vc = Bc.name_skc.value_counts()
    Ac["nfreq"] = Ac.name_skc.map(vc).fillna(0).to_numpy(np.float32)
    Bc["nfreq"] = Bc.name_skc.map(vc).fillna(0).to_numpy(np.float32)

# ---------------------------------------------------------------------
# 5. Scoring (same formula as the leaderboard) and the decision rule (v1)
# ---------------------------------------------------------------------
def macro_f05(pred, truth, ids):
    sc = []
    for s in ids:
        p, t = pred.get(s, set()), truth.get(s, set())
        if not t:
            sc.append(1.0 if not p else 0.0); continue
        tp = len(p & t)
        if tp == 0:
            sc.append(0.0); continue
        P, R = tp / len(p), tp / len(t)
        sc.append(1.25 * P * R / (0.25 * P + R))
    return float(np.mean(sc))

def decide(pairs, thr):
    """pairs: DataFrame(s1_id, cand_id, p). Keep p >= thr; each S2/S3 record goes to at most one S1 (its best)."""
    d = pairs[pairs.p >= thr].sort_values("p", ascending=False).drop_duplicates("cand_id")
    return d.groupby("s1_id")["cand_id"].apply(set).to_dict()
