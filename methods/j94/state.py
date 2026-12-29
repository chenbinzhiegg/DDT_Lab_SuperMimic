import numpy as np
import torch

# State vector s of length 68 (for world model & critic, never passed to policy):
S_DIM = 68
S_QUAT = slice(0, 4)
S_GRAV = slice(4, 7)
S_VEL = slice(7, 10)      # world linear velocity m/s
S_OMEGA = slice(10, 13)   # body angular velocity rad/s
S_Z = 13
S_LEGQ = slice(14, 20)    # 6 leg positions: FL hip,thigh,calf, FR hip,thigh,calf
S_DQ = slice(20, 28)      # all 8 joint velocities in JOINTS order
S_UQ = slice(28, 60)      # 4-step queue of last executed normalized policy actions:
#   28:36 = u_{t-1}, 36:44 = u_{t-2}, 44:52 = u_{t-3}, 52:60 = u_{t-4}
S_LOAD = slice(60, 62)    # mean wheel vertical load over last interval / 1000 N
S_SUPP = slice(62, 64)    # per-wheel bearing fraction over last interval [0,1]
S_AIRFRAC = 64            # bilateral air fraction over last interval [0,1]
S_EVERAIR = 65            # event memory: flight observed after initial support
S_LANDED = 66             # event memory: touch observed after flight
S_YAW = 67                # true unwrapped yaw relative to reset (rad), critic/reward/WM only

LEARNED_IDX = np.array(list(range(28)) + list(range(60, 68)), dtype=np.int64)
LEARNED_TORCH = torch.tensor(LEARNED_IDX, dtype=torch.long)
assert len(LEARNED_IDX) == 36

LEG_Q_LOW = np.array([-0.7853981634, -1.8325957146, -2.72, -0.7853981634, -1.8325957146, -2.72], dtype=np.float32)
LEG_Q_HIGH = np.array([0.7853981634, 3.4033920414, -0.85, 0.7853981634, 3.4033920414, -0.85], dtype=np.float32)


def wrap_pi_np(x):
    return np.arctan2(np.sin(x), np.cos(x))


def initial_contact_events(loads_10x2):
    """loads_10x2 (T,10,2) in N -> per-boundary state contact features for states 0..T.

    Boundary k state is BEFORE control step k; contact stats use interval k-1 (for k=0 use first interval preview
    is avoided: k=0 uses instantaneous values supplied separately by caller via reset stats).
    """
    T = loads_10x2.shape[0]
    load_mean = np.zeros((T, 2), dtype=np.float32)
    supp = np.zeros((T, 2), dtype=np.float32)
    airfrac = np.zeros(T, dtype=np.float32)
    ever_air = np.zeros(T, dtype=np.float32)
    landed = np.zeros(T, dtype=np.float32)
    ever_air_flag = False
    landed_flag = False
    supported_once = False
    # second pass for landed latch (clean sequential pass above done below)
    ever_air_flag = False
    landed_flag = False
    supported_once = False
    airborne_active = False
    for t in range(T):
        L = loads_10x2[t]
        sup_mask = L >= 5.0
        air_mask = ~sup_mask
        bi_air = air_mask[:, 0] & air_mask[:, 1]
        af = float(bi_air.mean())
        if sup_mask.all(axis=1).any():
            supported_once = True
        if supported_once and af >= 0.5:
            ever_air_flag = True
            airborne_active = True
        if airborne_active and (sup_mask[:, 0].any() or sup_mask[:, 1].any()) and af < 1.0:
            # wheel regains support after airborne interval
            landed_flag = True
        load_mean[t] = L.mean(axis=0) / 1000.0
        supp[t] = sup_mask.mean(axis=0)
        airfrac[t] = af
        ever_air[t] = float(ever_air_flag)
        landed[t] = float(landed_flag)
    return load_mean, supp, airfrac, ever_air, landed


def build_state_np(d, uq_list, load_info, ever_air, landed, yaw_rel):
    """Build (68,) float32 state before control step from MuJoCo data d and history."""
    from methods.j94.observation import LEG_QPOS_FLAT
    qpos = d.qpos
    quat = np.asarray(qpos[3:7], dtype=np.float64)
    quat = quat / (np.linalg.norm(quat) + 1e-12)
    R = d.xmat[1].reshape(3, 3)
    grav = -R[2]
    legq = qpos[LEG_QPOS_FLAT]
    dq = np.asarray(d.qvel[6:14], dtype=np.float64)
    uq = np.zeros(4, dtype=np.float32)
    uq8 = np.zeros(32, dtype=np.float32)
    for i in range(4):
        if i < len(uq_list):
            uq8[i * 8:(i + 1) * 8] = uq_list[i]
    lm, sp, af = load_info
    s = np.zeros(S_DIM, dtype=np.float32)
    s[S_QUAT] = quat
    s[S_GRAV] = grav
    s[S_VEL] = d.qvel[:3]
    s[S_OMEGA] = d.qvel[3:6]
    s[S_Z] = qpos[2]
    s[S_LEGQ] = legq
    s[S_DQ] = dq
    s[S_UQ] = uq8
    s[S_LOAD] = lm
    s[S_SUPP] = sp
    s[S_AIRFRAC] = af
    s[S_EVERAIR] = ever_air
    s[S_LANDED] = landed
    s[S_YAW] = yaw_rel
    return s


def build_initial_state_np(d, lm, sp, af):
    return build_state_np(d, [], (np.asarray(lm) / 1000.0, np.asarray(sp, dtype=np.float32), float(af)),
                          0.0, 0.0, 0.0)


def shift_u_queue_torch(s, u_norm):
    """Return next state's 32-dim queue [u_t, u_{t-1}, u_{t-2}, u_{t-3}] given current state s."""
    return torch.cat([u_norm, s[..., 28:52]], dim=-1)


def _roty(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], dim=-2)


def _rotx(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], dim=-2)


def _matmul_rot(R, v):
    return torch.einsum('bij,bj->bi', R, v)


def _eye(B, dev, dt):
    return torch.eye(3, device=dev, dtype=dt).expand(B, 3, 3)


def _chain_transform(p, R, xyz, rpy_pitch, q):
    B = p.shape[0]
    dev, dt = p.device, p.dtype
    p = p + _matmul_rot(R, torch.tensor(xyz, device=dev, dtype=dt).expand(B, 3))
    Rr = _roty(torch.full((B,), float(rpy_pitch), device=dev, dtype=dt)) if rpy_pitch != 0.0 else _eye(B, dev, dt)
    R = torch.bmm(torch.bmm(R, Rr), _roty(q)) if rpy_pitch != 0.0 else torch.bmm(R, _roty(q))
    return p, R


def leg_fk_body_torch(leg_q):
    """Exact URDF forward kinematics of wheel foot body origin relative to base in body frame.

    leg_q: (..., 6) = [FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf].
    Returns (..., 6).
    """
    shape = leg_q.shape[:-1]
    q = leg_q.reshape(-1, 6)
    dev, dt = q.device, q.dtype
    B = q.shape[0]
    outs = []
    for side in (0, 1):
        sgn = 1.0 if side == 0 else -1.0
        i = side * 3
        qh, qt, qc = q[:, i], q[:, i + 1], q[:, i + 2]
        # hip origin: xyz (0.0945, sgn*0.0775, 0), axis x
        p = torch.tensor([0.0945, sgn * 0.0775, 0.0], device=dev, dtype=dt).expand(B, 3).clone()
        R = _rotx(qh)
        # thigh origin (-0.0945, sgn*0.0005, 0), axis y
        p = p + _matmul_rot(R, torch.tensor([-0.0945, sgn * 0.0005, 0.0], device=dev, dtype=dt).expand(B, 3))
        R = torch.bmm(R, _roty(qt))
        # calf origin (0, sgn*0.091, -0.25), rpy (0, 0.85, 0), axis y
        p, R = _chain_transform(p, R, (0.0, sgn * 0.091, -0.25), 0.85, qc)
        # foot origin (0.18376, sgn*0.0305, -0.16951), rpy 0
        p = p + _matmul_rot(R, torch.tensor([0.18376, sgn * 0.0305, -0.16951], device=dev, dtype=dt).expand(B, 3))
        outs.append(p)
    return torch.cat(outs, dim=-1).reshape(*shape, 6)


_C85 = float(np.cos(0.85))
_S85 = float(np.sin(0.85))


def build_ref_frame_np(m, d, foot_bids, yaw_rel):
    """18-dim reference frame: [z, sin(yaw), cos(yaw), grav(3), vel_w(3), om_b(3), end_rel_body(6)]."""
    R = d.xmat[1].reshape(3, 3)
    grav = -R[2]
    base_p = d.xpos[1]
    ends = []
    for bid in foot_bids:
        ends.append(R.T @ (d.xpos[bid] - base_p))
    return np.concatenate([[d.qpos[2], np.sin(yaw_rel), np.cos(yaw_rel)], grav,
                           d.qvel[:3], d.qvel[3:6], np.concatenate(ends)]).astype(np.float32)
