"""Single-pass X2 control with one fixed deadline."""
import ctypes as ct
import hashlib
import operator
import os
from pathlib import Path
import subprocess
import time

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parent
Ptr = ct.c_void_p


def compiled(name, palms=0):
  src = ROOT / (name + ".c")
  key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
  lib = ROOT / f"{name}.{mj.__version__}.{key}.{palms}.so"
  if not lib.exists():
    pkg = Path(mj.__file__).parent
    tmp = lib.with_suffix(f".{os.getpid()}.so")
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", f"-DPALMS={palms}",
                    "-shared", "-fPIC", "-I", pkg / "include", src,
                    next(pkg.glob("libmujoco.so.*")), "-lm", "-o", tmp], check=True)
    tmp.replace(lib)
  return ct.CDLL(str(lib))


def check(ok):
  if not ok:
    raise ValueError("Invalid X2 model, packet or reference")


class Controller:
  SENSORS = "stream"
  previous = None

  def __init__(self, model):
    m = model
    check((m.nq, m.nv, m.nu, m.na, m.njnt) == (38, 37, 31, 0, 32)
          and m.nbody == 35 and m.nsite and not mj.mj_isSparse(m)
          and not m.nflex and m.opt.timestep == .005
          and (foot := m.body_geomadr[7]) >= 0 and m.geom_priority[foot])
    self.planner = Planner(m.__copy__())
    self.nominal = m.__copy__()
    self.kernels = [compiled("estimator", p).estimate for p in (0, 1)]

  def reference(self, p):
    n = len(p)
    check(0 < n < 2**31)
    # Pack the five fields in one aligned buffer.
    if n > self.capacity:
      width = max(51, n)
      self.preview = np.empty((215, width))
      self.capacity = width
      self.fields = np.split(self.preview, (38, 75, 117, 173))
      for a in self.fields:
        a.shape = (width, -1) if len(a) < 42 else (width, 14, -1)
      self.addresses = (Ptr * 5)(*(a.ctypes.data for a in self.fields))
    if n < self.capacity:
      self.preview.fill(0)
    for a, x in zip(self.fields, (p.qpos, p.qvel, p.pos, p.quat, p.lin)):
      x = np.asarray(x, float)
      check(x.shape == (n, *a.shape[1:]))
      a[:n] = x
    check(np.isfinite(self.preview).all())
    return n

  def allocate_rows(self, n):
    self.rows = np.empty((n, 72))
    self.rows_ptr = self.rows.ctypes.data

  def reset(self, obs, preview):
    p = self.planner
    self.previous = None
    p.faults = self.guards = self.observer_guards = self.capacity = 0
    self.allocate_rows(4)
    n = p.initial_len = self.reference(preview)
    p.reset()
    q, v, pos, quat, _ = self.fields
    self.model = self.nominal.__copy__()  # receives the calibration
    d = self.state = mj.MjData(self.model)
    xy = quat[0, 7, 1:3]
    feet = pos[:n,3:7:3]
    low = min(feet[0,:,2])
    self.palms = low > 1 and xy @ xy > .9
    if not self.palms:
      # Three sole rows carry seven rows' stiffness. Keep self-collisions.
      m = p.m
      mask = m.geom_conaffinity
      mask[mask == 1] = 3
      m.geom_contype[0], mask[0] = 2, 0
      for side in ("left", "right"):
        for row in range(1, 8):
          i = m.geom(f"{side}_foot{row}_collision").id
          if row in (1, 4, 7):
            a = m.geom_solimp[i, :2]
            a[:] = a / (a + (1 - a) * 3 / 7)
          else:
            mask[i] = 1
    self.f = self.kernels[int(self.palms)]
    self.filter = (ct.c_double * 8000)()
    d.qpos[:], d.qvel[:], d.ctrl[:] = q[0], v[0], q[0,7:]
    models = self.model, d, self.nominal, p.m, p.d
    self.fixed = (Ptr * 8)(*(x._address for x in models), *p.fixed)
    self.previous, self.step = b"", -1

  def act(self, obs, preview):
    stop_at = time.thread_time() + .014
    step = operator.index(obs.step)
    check(self.previous is not None and self.step < step < 2**26)
    length = self.reference(preview)
    # Append exactly one command to the previous packet's immutable prefix.
    n = len(self.previous) // 248 + (self.step >= 0)
    k = 4 * (step - self.step) if n else 1
    check(n or step == 0)
    sent = np.asarray(obs.issued, float)
    check(sent.shape == (n, 31))
    history = sent.tobytes()
    check(history.startswith(self.previous))
    last = np.frombuffer(history)[-31:]
    check(last.flags.aligned and np.isfinite(last).all())

    check(obs.gyro.shape == obs.accel.shape == (k, 3) and obs.quat.shape == (k, 4)
          and obs.joint_pos.shape == obs.joint_vel.shape == (k, 31))
    if k > len(self.rows):
      self.allocate_rows(k)
    rows = self.rows[:k]
    samples = obs.gyro, obs.accel, obs.quat, obs.joint_pos, obs.joint_vel
    np.concatenate(samples, axis=1, out=rows)
    if not n:
      rows[:, 3:6] = 0
    check(np.isfinite(rows).all())
    # Only native failures require reset.
    self.previous, self.step = None, step
    p = self.planner
    phase = p.drive(self.f, self.fixed, self.filter, self.rows_ptr, self.addresses,
                    history, step*4, k, n, min(length, 51), int(self.palms), p.initial_len, stop_at)
    check(phase != -92)
    if phase <= -90:
      self.observer_guards += phase == -91
      self.guards += 1
      result = p.out.copy()
    else:
      result = p.finish(self.state, phase)
    self.previous = history
    return result


class Planner:
  def __init__(self, m):
    lib = compiled("plan")
    self.drive = lib.drive
    self.drive.argtypes = [Ptr]*6 + [ct.c_int]*6 + [ct.c_double]
    self.drive.restype = ct.c_int
    self.nominal = m
    self.d = d = mj.MjData(m)
    work = np.zeros(700 * 1024 + 31, np.uint8)
    self.work = work[-work.ctypes.data % 32:]
    self.out = np.zeros(31)
    # Mirrored launch angles, one scale per channel.
    angles = np.fromfile(ROOT / "launch.dat", "i1").reshape(26, 10)
    self.launch = angles / [47, 53, 180, 440, 42, 55, 60, 109, 60, 470]
    self.fixed = self.work.ctypes.data, self.out.ctypes.data, self.launch.ctypes.data

    # Press regulator from two poses, nine commands and one hold.
    tick = lib.linearize
    tick.argtypes, tick.restype = [Ptr]*4, None
    pose, controls = np.fromfile(ROOT / "rise.dat", "(2,38)<f4,(10,29)<i2")[0]
    d.qpos[:] = pose[0]
    R = np.diag(.15 * ((m.actuator_gainprm[:29,0] / m.actuator_forcerange[:29,1])**2 + .25))
    P = Q = np.diag(np.r_[0,0,55,2,7,0,[.75]*31, .18,.18,.25,.02,.02,.01,[.001]*31])
    self.rise = []
    for i, u in enumerate(controls / 1e4):
      if i == 9:
        mj.mj_resetData(m, d)
        d.qpos[:] = pose[1]
      d.ctrl[:29] = u
      A, B = np.empty((74, 74)), np.empty((74, 31))
      q, v = d.qpos.copy(), d.qvel.copy()
      tick(m._address, d._address, A.ctypes.data, B.ctypes.data)
      for _ in range(3):
        tick(m._address, d._address, None, None)
      check(not d.warning.number.any())
      G = B[:, :29]
      for _ in range(2):
        G, A = A @ G + G, A @ A
      self.rise.append((q, v, u, A, G))
    for i in reversed(range(10)):
      q, v, u, A, G = self.rise[i]
      for _ in range(100 if i == 9 else 1):
        H = G.T @ P
        K = -np.linalg.solve(R + H @ G, H @ A)
        P = Q + A.T @ P @ (A + G @ K)
      self.rise[i] = q, v, u, K

  def reset(self):
    self.m = self.nominal.__copy__()
    self.d = mj.MjData(self.m)
    self.clear()

  def clear(self):
    # A fault must preserve sole geometry and stiffness.
    self.work.fill(0)
    self.out.fill(0)
    mj.mj_resetData(self.m, self.d)

  def finish(self, state, phase):
    m, d, out = self.m, self.d, self.out
    if phase >= 0:
      q, v, u, K = self.rise[min(phase, 9)]
      error = np.empty(74)
      mj.mj_differentiatePos(m, error[:37], 1, q, d.qpos)
      error[37:] = d.qvel - v
      out[:29] = u + np.clip(K @ error, -1.2, 1.2)
      out[29:] = 0
    if phase < -88 or not abs(out).max() <= 100:
      # Neutral spring, passive damping for one call.
      self.clear()
      self.faults += 1
      out[:29] = state.qpos[7:36]
    return out.copy()
