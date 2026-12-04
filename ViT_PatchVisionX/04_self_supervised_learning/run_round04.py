"""Runs all of round 04 in ONE terminal: step 1 (DINO pretraining) and then step 2 (fine-tuning with the round-03 recipe).

    python run_round04.py

Both steps resume where they stopped, so the same command can simply be started again after an interruption.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in ("ssl_pretrain.py", "finetune.py"):
        print(f"\n################ round 04: {script} ################\n", flush=True)
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"{script} failed with exit code {r.returncode}")
    print("\nround 04 finished.", flush=True)
