# =====================================================================
# Version 10 cleaning fixes (aimed at the "shortlist never found it" mistakes).
#  1. Indian-script words -> Latin with v5's hand-written rules (all 9 scripts share one Unicode layout),
#     then a word list learned from the TRAINING pairs fixes the spelling ('praivet' -> 'private').
#  2. States: v1 missed short names (Ohio, Iowa, Utah, Goa), the code 'TG' (Telangana), and state names
#     written in Indian scripts or as 'Keralam'. Unknown address parts get their state from a list learned from
#     the training pairs (only parts that nearly always mean one state).
#  3. Digit-for-letter typos in words: '5uryaiya' -> 'suryaiya', 'Leam1ng' -> 'leamlng' (v1 only did 0 and 1).
# The Indian-script rules below are copied from Version 5 (v5/v5_core.py).
# =====================================================================
import collections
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
SEG_STATE = {}      # address part (lower case) -> state code, learned from training pairs

def to_latin(s, use_dict=True):
    """Indian-script words -> Latin (learned word list first, then rules); everything else -> unidecode."""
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

def base(s):
    s = to_latin(s)
    s = re.sub(r"<?null>?|n/a", " ", s)
    s = re.sub(r"https?://|www\.|\.(com|net|org|in|co|io|biz|fr|us)\b", " ", s)
    s = s.replace("&", " and ").replace("+", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"})
def skel_tok(t):
    """v1 skeleton, plus: a word of 4+ characters with letters and ONE digit gets the digit read as a letter."""
    if not t or t.isdigit():
        return t
    if re.search(r"[a-z]", t):
        nd = sum(ch.isdigit() for ch in t)
        t = t.translate(_LEET) if (nd == 1 and len(t) >= 4) else t.replace("0", "o").replace("1", "l")
    t = re.sub(r"ph", "f", t)
    t = re.sub(r"([bkgtdcs])h", r"\1", t)
    t = t.replace("v", "w").replace("q", "k").replace("z", "s").replace("x", "ks")
    t = t[0] + re.sub(r"[aeiouy]", "", t[1:])
    return re.sub(r"(.)\1+", r"\1", t)

_EXACT = {full: code for d in (US, IN) for full, code in d.items()}
_EXACT.update({"tg": "ts", "keralam": "kl", "orissa": "od", "pondicherry": "py"})
_states_v1 = states_of
def _seg_key(seg):
    return re.sub(r"\s+", " ", str(seg).strip().lower())

def states_of(raw_addr):
    """v1 state reading + whole-part exact names (Ohio ...) + learned parts (Indian scripts, 'Keralam' ...)."""
    found = set(x for x in _states_v1(raw_addr).split("|") if x)
    for seg in str(raw_addr).split(","):
        w = re.sub(r"[^a-z ]", " ", unidecode(seg).lower()).strip()
        w = re.sub(r"\s+", " ", w)
        if w in _EXACT:
            found.add(MERGE_ST.get(_EXACT[w], _EXACT[w]))
    if not found:
        for seg in str(raw_addr).split(","):
            c = SEG_STATE.get(_seg_key(seg))
            if c: found.add(c)
    return "|".join(sorted(found))

def _no_state(addrs):
    return np.array([_states_v1(a) == "" for a in addrs], bool)

def _pool_map(fn, items, step=200_000):
    with Pool(N_CPU) as pool:
        return pool.map(fn, [items[i:i + step] for i in range(0, len(items), step)])

def learn_dicts(s1, gt, others, min_n=5):
    """Learns NAME_DICT (Indian-script word -> English word) and SEG_STATE (address part -> state) from the
    TRAINING pairs only. s1: raw train Source 1, gt: ground truth, others: raw Source 2/3 frames."""
    link = {}
    for s, m in zip(gt.source1_entity_id, gt.matched_entity_ids):
        for c in m.split(","):
            if c: link[c] = s
    s1n = dict(zip(s1.entity_id, s1.business_name)); s1a = dict(zip(s1.entity_id, s1.business_address))
    wc = collections.defaultdict(collections.Counter); sc = collections.defaultdict(collections.Counter)
    for B in others:
        for eid, n, a in zip(B.entity_id, B.business_name, B.business_address):
            s = link.get(eid)
            if s is None: continue
            if _INDIC.search(n):
                ta = n.split(); tb = re.sub(r"[^a-z0-9 ]", " ", unidecode(s1n[s]).lower()).split()
                if len(ta) == len(tb):
                    for x, y in zip(ta, tb):
                        if _INDIC.search(x): wc[indic_word(x)][y] += 1
            if a.strip() and not _states_v1(a):
                st = [x for x in states_of(s1a[s]).split("|") if x]
                if len(st) == 1:
                    for seg in a.split(","):
                        k = _seg_key(seg)
                        if k and not re.search(r"\d", k): sc[k][st[0]] += 1
    nd = {k: c.most_common(1)[0][0] for k, c in wc.items()
          if c.most_common(1)[0][1] >= 3 and c.most_common(1)[0][1] / sum(c.values()) >= 0.6}
    sd = {k: c.most_common(1)[0][0] for k, c in sc.items()
          if c.most_common(1)[0][1] >= min_n and c.most_common(1)[0][1] / sum(c.values()) >= 0.95}
    return nd, sd
