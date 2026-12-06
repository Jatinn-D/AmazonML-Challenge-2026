ROOT = os.environ.get("ROOT", "/kaggle/input")      # the notebook searches here for the .tsv files
WORK = os.environ.get("WORK", "/kaggle/working")    # models + outputs are saved here
N_TRAIN_S1 = int(os.environ.get("N_TRAIN_S1", 150_000))   # training businesses (same 150k as v1/v7/v8, so scores compare)
BATCH = int(os.environ.get("BATCH", 100_000))       # test businesses processed at once (lower it if memory runs out)
K_UNK = 10              # candidates with no readable state: how many name look-alikes to take (v1 used 10)
S1_MAX_TREES = 600      # stage-1 model size limit (more trees = slower test prediction; Kaggle stops at 12 hours)
KEEP_P = 0.01           # stage 1 -> stage 2: keep candidates with at least this chance ...
KTOP = 20               # ... and at most this many per business and source. This is also candidate_pairs.tsv.
SMOKE = int(os.environ.get("SMOKE", 0))             # 1 = tiny quick run on a slice of the data (checks the code only)
os.makedirs(WORK, exist_ok=True)
log("CPU cores:", N_CPU, "| training businesses:", N_TRAIN_S1, "| smoke test:", bool(SMOKE))
