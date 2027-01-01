"""Referee for code-based whole-body tracking on the Booster T2: plant, clips, episodes and scores."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before NumPy starts: a controller's computing time is that of one core
    os.environ[_name] = "1"
