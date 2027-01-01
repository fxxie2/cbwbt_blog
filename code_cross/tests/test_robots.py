"""The same program on every robot in robots/: each finishes its example motion with three random draws.   python -m pytest -q tests"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HOME = Path(__file__).resolve().parents[1]
ROBOTS = sorted(p.parent.name for p in (HOME / "robots").glob("*/robot.json"))


@pytest.mark.parametrize("robot", ROBOTS)
def test_finishes(robot, tmp_path):
    env = {**os.environ, "CBWBT_ROBOT": robot}
    subprocess.run([sys.executable, HOME / "tools/make_example.py", robot], check=True, env=env)
    (tmp_path / "clips.txt").write_text(f"{robot}.npz\n")
    subprocess.run([sys.executable, "-m", "cbwbt.evaluate", "controller", "--clips", tmp_path / "clips.txt", "--root", HOME / "examples", "--seeds", "3", "--workers", "3",
                    "--conditions", "official", "--realtime", "--preview", "50", "--out", tmp_path / "out.json"], check=True, cwd=HOME, env=env)
    rows = json.loads((tmp_path / "out.json").read_text())["episodes"]
    assert len(rows) == 3 and all(r["done"] for r in rows), [(r["fail"], r["steps"]) for r in rows]


def test_no_robot_is_named_in_the_program():
    code = "".join(re.sub(r"//.*", "", (HOME / "controller" / f).read_text()) for f in ("plan.c", "estimator.c", "robot.h"))
    assert not re.search(r"unitree|booster|agibot|fourier|engineai|kuavo|tien|torque_hi|\bT2\b|\bG1\b|\bH1\b", code, re.I)
