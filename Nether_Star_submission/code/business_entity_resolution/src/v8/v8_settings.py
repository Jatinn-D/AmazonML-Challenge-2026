ROOT = os.environ.get("ROOT", "/kaggle/input")      # the notebook searches here for the .tsv files
WORK = os.environ.get("WORK", "/kaggle/working")    # models + outputs are saved here
N_TRAIN_S1 = int(os.environ.get("N_TRAIN_S1", 150_000))  # training businesses (same 150k as v1, so scores compare)
BATCH = int(os.environ.get("BATCH", 100_000))       # test businesses processed at once (lower it if memory runs out)
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", 3000))    # upper limit of trees per model (early stopping picks the number)
REFIT = int(os.environ.get("REFIT", 0))             # 1 = also retrain each model on all 150k (better, but ~2 more hours)
K_CAND = int(os.environ.get("K_CAND", 15))       # candidates kept per business in candidate_pairs.tsv
SMOKE = int(os.environ.get("SMOKE", 0))             # 1 = tiny quick run on a slice of the data (checks the code only)
os.makedirs(WORK, exist_ok=True)
log("CPU cores:", N_CPU, "| training businesses:", N_TRAIN_S1, "| refit:", bool(REFIT), "| smoke test:", bool(SMOKE))
