ROOT = os.environ.get("ROOT", "/kaggle/input")      # the notebook searches here for the .tsv files
WORK = os.environ.get("WORK", "/kaggle/working")    # models + outputs are saved here
SMOKE = int(os.environ.get("SMOKE", 0))             # 1 = quick test on a small slice (for checking the code only)
N_TRAIN_S1 = 150_000 if not SMOKE else 6_000        # training businesses; same sample (seed 0) and same 30k held-out as v1
BATCH = int(os.environ.get("BATCH", 100_000))       # test businesses processed at once (lower it if memory runs out)

# ---- the language model ("cross-encoder") ----
# Multilingual MiniLM: 118M parameters, Apache-2.0 licence, knows 50+ languages incl. Hindi, Tamil, Telugu, French.
CE_MODEL = os.environ.get("CE_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
CE_MINP = 0.01          # only candidates whose v1 chance is at least 1% ...
CE_TOPK = 12            # ... and among the business's 12 best (both sources together) are re-checked by the model
MAX_LEN = 96            # tokens per pair (name + address of both records)
CE_EPOCHS = 2           # passes over the training pairs
CE_TRAIN_MAX_PAIRS = 900_000
CE_TRAIN_MINUTES = 80   # safety limit: training stops after this many minutes even if not finished
CE_LR = 5e-5
CE_BS_TRAIN = 64
CE_BS_INFER = 1024
