"""Errors of each step, the rule for a fall and SuperMimic's training reward (native joint order, the 29 joints without the head)."""

import numpy as np

from .plant import DEFAULT_Q, DRIVEN, EFFORT, KP, TABLE

ANCHOR, HANDS = 0, (10, 13)
ACTION_SCALE = (0.25 * EFFORT / KP)[DRIVEN]
_R = np.array([j["range"] for j in TABLE["joints"]])[DRIVEN]
_MID, _HALF = _R.mean(1), 0.45 * (_R[:, 1] - _R[:, 0])  # mjlab's soft limits, factor 0.9
SOFT = _MID - _HALF, _MID + _HALF


def conj(q):
    return q * np.array([1., -1, -1, -1])


def mul(a, b):
    w, v, s, u = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate((w * s - (v * u).sum(-1, keepdims=True), w * u + s * v + np.cross(v, u)), -1)


def rot(q, v):
    q = np.broadcast_to(q, (*v.shape[:-1], 4))
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def angle(a, b):
    d = mul(a, conj(b))
    return 2 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), abs(d[..., 0]))


def yaw(q):
    a = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2]**2 + q[3]**2)) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


def errors(q, dq, body, ref, k):
    pos, quat = body[:2]
    rp, rq = ref.pos[k], ref.quat[k]
    gap = np.linalg.norm(pos - rp, axis=-1)
    turn = angle(quat, rq)
    local = rot(conj(quat[0]), pos - pos[0]) - rot(conj(rq[0]), rp - rp[0])
    return dict(joint_position_rad=np.sqrt(np.mean((q - ref.qpos[k, 7:][DRIVEN])**2)),
                joint_velocity_rad_s=np.sqrt(np.mean((dq - ref.qvel[k, 6:][DRIVEN])**2)),
                root_relative_body_position_m=np.linalg.norm(local, axis=-1).mean(),
                body_position_m=gap.mean(), hand_position_m=gap[list(HANDS)].mean(), root_position_m=gap[0],
                root_orientation_rad=turn[0], body_orientation_rad=turn.mean())


def failed(body, ref, k, height):
    pos, quat, r = body[0][ANCHOR], body[1][ANCHOR], ref.quat[k, ANCHOR]
    tilt = 2 * abs((quat[1:3]**2).sum() - (r[1:3]**2).sum())
    return abs(pos[2] - ref.pos[k, ANCHOR, 2]) > height or tilt > 0.8


def reward(q, body, ref, k, target, previous):
    """Tracking reward; 0.1 per step is perfect. The action is the target in the policy's normalized units."""
    pos, quat, lin, ang = body
    rp, rq = ref.pos[k], ref.quat[k]
    turn = yaw(mul(quat[ANCHOR], conj(rq[ANCHOR])))
    goal = np.r_[pos[ANCHOR, :2], rp[ANCHOR, 2]] + rot(turn, rp - rp[ANCHOR])
    goal_q = mul(np.broadcast_to(turn, rq.shape), rq)
    sq = lambda a, b: ((a - b)**2).sum(-1).mean()
    act, last = ((x[DRIVEN] - DEFAULT_Q[7:][DRIVEN]) / ACTION_SCALE for x in (target, previous))
    out = np.maximum(SOFT[0] - q, 0) + np.maximum(q - SOFT[1], 0)
    return 0.02 * (.5 * np.exp(-((pos[ANCHOR] - rp[ANCHOR])**2).sum() / .09)
                   + .5 * np.exp(-angle(quat[ANCHOR], rq[ANCHOR])**2 / .16)
                   + np.exp(-sq(pos, goal) / .09) + np.exp(-(angle(quat, goal_q)**2).mean() / .16)
                   + np.exp(-sq(lin, ref.lin[k])) + np.exp(-sq(ang, ref.ang[k]) / 3.14**2)
                   - .1 * ((act - last)**2).sum() - 2 * out.sum())
