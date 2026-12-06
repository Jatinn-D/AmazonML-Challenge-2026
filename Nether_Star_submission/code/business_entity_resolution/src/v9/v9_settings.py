ROOT = os.environ.get("ROOT", "/kaggle/input")      # the notebook searches here for the .tsv files
WORK = os.environ.get("WORK", "/kaggle/working")    # models + outputs are saved here
N_TRAIN_S1 = int(os.environ.get("N_TRAIN_S1", 150_000))  # training businesses (same 150k as v1, so scores compare)
BATCH = int(os.environ.get("BATCH", 100_000))       # test businesses processed at once (lower it if memory runs out)
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", 3000))    # upper limit of trees per model (early stopping picks the number)
REFIT = int(os.environ.get("REFIT", 1))             # 1 = retrain the chosen models on all 150k after choosing tree counts
MODELS_USE = os.environ.get("MODELS_USE", "lgb_b,xgb").split(",")   # which v8 models to train (these 2 blended = 0.9807, same as all 4)
SMOKE = int(os.environ.get("SMOKE", 0))             # 1 = tiny quick run on a slice of the data (checks the code only)
os.makedirs(WORK, exist_ok=True)
log("CPU cores:", N_CPU, "| training businesses:", N_TRAIN_S1, "| models:", MODELS_USE, "| refit:", bool(REFIT),
    "| smoke test:", bool(SMOKE))
