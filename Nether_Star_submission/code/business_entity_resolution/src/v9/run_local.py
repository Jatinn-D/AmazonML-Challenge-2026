# Runs the notebook pieces as one script (for testing outside Kaggle):
#   ROOT=/mnt/project-files WORK=/some/dir SMOKE=1 python3 run_local.py train predict
import sys, os
H = os.path.dirname(os.path.abspath(__file__))
parts = ["lib_v5_core.py", "lib_v7_keys.py", "lib_v8_code.py", "v9_code.py", "v9_settings.py"]
parts += [f"v9_{s}.py" for s in sys.argv[1:]]
for p in parts:
    exec(compile(open(os.path.join(H, p)).read(), p, "exec"), globals())
