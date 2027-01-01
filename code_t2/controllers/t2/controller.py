# Single-threaded T2 tracker in cbwbt.plant order.
import ctypes as c, hashlib, subprocess, tempfile, time
from pathlib import Path

import mujoco as mj
import numpy as np
from cbwbt import plant


# Workers see only complete builds.
root, pkg = Path(__file__).parent, Path(mj.__file__).parent
src = root / "estimator.c", root / "plan.c"
key = hashlib.sha256(b"split" + b"".join(x.read_bytes() for x in src)).hexdigest()
so = root / f"{mj.__version__}.{key}.so"
if not so.exists():
    # Keep fast math off at link time to preserve subnormal handling.
    with tempfile.TemporaryDirectory(dir=root) as stage:
        cc = ["gcc", "-O3", "-march=native", "-ffast-math", "-fPIC", "-I", pkg / "include", "-c", *src]
        link = ["gcc", "-shared", "estimator.o", "plan.o", next(pkg.glob("libmujoco.so.*")), "-lm", "-o", so.name]
        for cmd in (cc, link):
            subprocess.check_call(cmd, cwd=stage)
        Path(stage, so.name).replace(so)

lib = c.CDLL(str(so))
P, I, D = [c.c_void_p], [c.c_int], c.c_double
lib.relay.argtypes = P * 4
lib.f.argtypes = P * 5 + I * 3 + P + [D]
lib.run.argtypes = P * 11 + I * 3 + [D]
lib.drive.argtypes = P*9 + I*3 + [c.c_size_t, D]
drives = np.array([plant.EFFORT, plant.SPEED, plant.STALL], float)


def check(ok):
    if not ok:
        raise ValueError("Invalid T2 input")


# Keep arrays alive. Raw addresses avoid ctypes reference cycles.
def buf(x, *shape):
    a = np.asarray(x, float, order="C")
    if not a.flags.aligned:
        a = a.copy()
    check(a.shape == shape)
    return a


class Controller:
    SENSORS = "stream"

    def __init__(s, m):
        # Check the fixed T2 layout.
        check(m.signature == plant.build().signature and not mj.mj_isSparse(m))
        check(m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL)
        s.nominal = m

    def reset(s, obs, p):
        s.step, s.n, s.stops = -1, 0, 0
        # Each kernel mutates its own model.
        s.state, s.plan = (mj.MjData(s.nominal.__copy__()) for _ in range(2))
        d, b = s.state, s.plan
        d.qpos[:], d.qvel[:] = p.qpos[0], p.qvel[0]
        # Touch and align planner storage.
        s.filter = (D * 8000)()
        w = np.full(700 * 1024 + 31, 0, "B")
        s.work = w[-w.ctypes.data % 32:]
        s.buffer, s.drives = s.work.ctypes.data, drives.ctypes.data
        s.fixed = (c.c_void_p * 7)(d.model._address, d._address, b.model._address,
                                   b._address, s.buffer, c.addressof(s.filter), s.drives)

    def act(s, o, p):
        # Shared safety deadline.
        deadline = time.thread_time() + .0155
        t, n, k, h = o.step, s.n, len(o.gyro), len(p)
        check(h and s.step < t < 2**26 and (k == 4 * (t - s.step) if n else t == 0 and k == 1))
        sent = buf(o.issued, n, 31)
        rows = np.concatenate((o.gyro, o.accel, o.quat, o.joint_pos, o.joint_vel), axis=1)
        if not n:
            rows[:, 3:6] = 0
        out = np.zeros(31)
        args = (buf(rows, k, 72), sent, buf(p.qpos, h, 38), buf(p.qvel, h, 37),
                buf(p.pos, h, 14, 3), buf(p.quat, h, 14, 4), buf(p.lin, h, 14, 3), out)
        status = lib.drive(s.fixed, *(x.ctypes.data for x in args), 4*t, k, n, h, deadline)
        check(status != -4)
        s.step, s.n = t, n + 1
        check(status >= 0)
        s.stops += status
        return out
