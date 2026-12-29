import numpy as np
import torch


class ReplayBuffer:
    """FIFO transition replay (capacity in transitions, evicts oldest complete episodes)."""

    def __init__(self, capacity=120000):
        self.capacity = int(capacity)
        self.episodes = {}  # ep_id -> dict of arrays
        self.order = []     # ep_id insertion order
        self.total = 0
        self.next_ep_id = 0
        self._pool_cache = {}
        self._imag_cache = None

    def add_episode(self, ep):
        """ep dict arrays of length L (control steps):
        s (L+1,68), u_wm (L,8), u_exec (L,8), u_policy (L,8), ctrl_sent (L,8), reward (L,), done (L,), trunc (L,),
        mu (float), ctx (float scalar per ep or L), intent (L,4), target_rad (float), fixed_intent (float/bool),
        loads_sub (L,10,2), obs_cur (L+1,36) noisy obs before each action (plus final obs), go_latch (L,),
        go_step (int or None), liftoff_step (int or None), touch_step (int or None), ref_id (int), interface (str),
        no_go_mode (float), bin_returns (3,) discounted returns per 1s bin.
        """
        L = len(ep['done'])
        if L == 0:
            return None
        eid = self.next_ep_id
        self.next_ep_id += 1
        ep = dict(ep)
        ep['L'] = L
        self.episodes[eid] = ep
        self.order.append(eid)
        self.total += L
        self._pool_cache.clear()
        self._imag_cache = None
        while self.total > self.capacity and len(self.order) > 1:
            old = self.order.pop(0)
            self.total -= self.episodes.pop(old)['L']
        return eid

    def _eligible_window_episodes(self, horizon):
        """Episodes that contain at least one intact non-crossing-termination window of length horizon."""
        out = []
        for eid in self.order:
            ep = self.episodes[eid]
            L = ep['L']
            d = ep['done']
            # valid start t in [0, L-horizon] such that done[t : t+horizon-1] are all 0 (no termination inside window)
            for t in range(0, L - horizon + 1):
                if horizon > 1 and np.any(d[t:t + horizon - 1] > 0.5):
                    continue
                out.append((eid, t))
        return out

    def sample_windows(self, batch=384, horizon=8, liftoff_bucket=0.25, touchdown_bucket=0.25, rng=None):
        """Sample start transition tuples (eid, t) with 50% uniform, 25% liftoff, 25% first-touchdown ±100ms.

        Returns dict of stacked tensors/arrays and realized sampling fractions (for logging fill shortfalls).
        """
        rng = np.random.default_rng() if rng is None else rng
        eids = self.order
        if not eids:
            raise RuntimeError('empty replay')
        # Build (and cache per horizon) per-episode valid start pools; never cross episode or termination
        cache_key = int(horizon)
        if cache_key not in self._pool_cache:
            unif_arrs, lift_arrs, touch_arrs = [], [], []
            for eid in eids:
                ep = self.episodes[eid]
                L = ep['L']
                if L < horizon:
                    continue
                starts_t = np.arange(0, L - horizon + 1, dtype=np.int64)
                cs = np.concatenate([[0], np.cumsum(ep['done'] > 0.5)])
                keep = (cs[starts_t + horizon - 1] - cs[starts_t]) == 0
                t_vals = starts_t[keep]
                if len(t_vals) == 0:
                    continue
                eids_col = np.full(len(t_vals), eid, dtype=np.int64)
                unif_arrs.append(np.column_stack([eids_col, t_vals]))
                ls, ts = ep.get('liftoff_step'), ep.get('touch_step')
                if ls is not None:
                    lm = (t_vals <= ls) & (ls < t_vals + horizon)
                    if lm.any():
                        lift_arrs.append(np.column_stack([eids_col[lm], t_vals[lm]]))
                if ts is not None:
                    tm = (t_vals >= ts - 5) & (t_vals <= ts + 5)
                    if tm.any():
                        touch_arrs.append(np.column_stack([eids_col[tm], t_vals[tm]]))
            self._pool_cache[cache_key] = tuple(
                np.vstack(x) if x else np.zeros((0, 2), dtype=np.int64) for x in (unif_arrs, lift_arrs, touch_arrs))
        unif_arr, lift_arr, touch_arr = self._pool_cache[cache_key]
        if len(unif_arr) == 0:
            raise RuntimeError('no intact windows available')

        n_u = int(round(batch * 0.5))
        n_l = int(round(batch * liftoff_bucket))
        n_t = batch - n_u - n_l
        shortfalls = dict(liftoff_filled=0, touchdown_filled=0)
        def draw_arr(arr, n):
            if n <= 0:
                return np.zeros((0, 2), dtype=np.int64)
            if len(arr) == 0:
                return None
            return arr[rng.integers(0, len(arr), size=n)]

        got_u = n_u
        u_part = draw_arr(unif_arr, n_u)
        l_part = draw_arr(lift_arr, n_l)
        got_l = 0 if l_part is None else len(l_part)
        t_part = draw_arr(touch_arr, n_t)
        got_t = 0 if t_part is None else len(t_part)
        if got_l < n_l:
            shortfalls['liftoff_filled'] = n_l - got_l
        if got_t < n_t:
            shortfalls['touchdown_filled'] = n_t - got_t
        parts = [p for p in (u_part, l_part, t_part) if p is not None and len(p) > 0]
        base = np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.int64)
        need_fill = batch - len(base)
        fill_part = draw_arr(unif_arr, need_fill)
        picks_arr = np.vstack([base, fill_part]) if need_fill > 0 else base
        rng.shuffle(picks_arr)
        ep_ids = picks_arr[:, 0].astype(np.int64)
        t_starts = picks_arr[:, 1].astype(np.int64)

        # Build batched tensors from episode arrays (guarantees no cross-episode slicing)
        s0 = np.zeros((batch, 68), dtype=np.float32)
        u_seq = np.zeros((batch, horizon, 8), dtype=np.float32)
        ts_seq = np.zeros((batch, horizon, 68), dtype=np.float32)
        d_seq = np.zeros((batch, horizon), dtype=np.float32)
        loads_seq = np.zeros((batch, horizon, 10, 2), dtype=np.float32)
        supp_seq = np.zeros((batch, horizon, 2), dtype=np.float32)
        peak_seq = np.zeros((batch, horizon), dtype=np.float32)
        ctx = np.zeros((batch, 1), dtype=np.float32)
        offsets_u = np.arange(horizon)[None, :]
        offsets_s = np.arange(1, horizon + 1)[None, :]
        uniq_eids, inv = np.unique(ep_ids, return_inverse=True)
        for ue in uniq_eids:
            mask = np.flatnonzero(ep_ids == ue)
            ep = self.episodes[int(ue)]
            t0s = t_starts[mask]
            s0[mask] = ep['s'][t0s]
            u_seq[mask] = ep['u_wm'][t0s[:, None] + offsets_u]
            ts_seq[mask] = ep['s'][t0s[:, None] + offsets_s]
            d_seq[mask] = ep['done'][t0s[:, None] + offsets_u]
            ld = ep['loads_sub'][t0s[:, None] + offsets_u]
            loads_seq[mask] = ld
            supp_seq[mask] = (ld >= 5.0).mean(axis=2)
            peak_seq[mask] = (ld[..., 0] + ld[..., 1]).max(axis=-1)
            ctx[mask, 0] = float((ep['mu'] - 1.0) * 10.0)
        out = dict(s0=s0, u_seq=u_seq, target_s_seq=ts_seq, done_seq=d_seq, loads_N_seq=loads_seq,
                   supp_frac_seq=supp_seq, peak_N_seq=peak_seq, ctx=ctx,
                   ep_ids=ep_ids, t_starts=t_starts,
                   bucket_counts=dict(uniform=got_u, liftoff=got_l, touchdown=got_t, fill_uniform=int(need_fill)),
                   shortfalls=shortfalls)
        return out

    def sample_imag_starts(self, batch=128, rng=None):
        """Starts from replay: 25% go->liftoff, 25% first touchdown -0.2s..0, 50% uniform; exclude terminal next states."""
        rng = np.random.default_rng() if rng is None else rng
        if self._imag_cache is None:
            u_l, go_l, td_l = [], [], []
            for eid in self.order:
                ep = self.episodes[eid]
                L = ep['L']
                t_vals = np.arange(L, dtype=np.int64)
                done_prev = np.concatenate([[0.0], ep['done'][:-1]])
                t_vals = t_vals[done_prev <= 0.5]
                if len(t_vals) == 0:
                    continue
                ec = np.full(len(t_vals), eid, dtype=np.int64)
                u_l.append(np.column_stack([ec, t_vals]))
                gs, ls, ts = ep.get('go_step'), ep.get('liftoff_step'), ep.get('touch_step')
                if gs is not None and ls is not None:
                    gm = (t_vals >= gs) & (t_vals < ls)
                    if gm.any():
                        go_l.append(np.column_stack([ec[gm], t_vals[gm]]))
                if ts is not None:
                    tm = (t_vals >= ts - 10) & (t_vals < ts)
                    if tm.any():
                        td_l.append(np.column_stack([ec[tm], t_vals[tm]]))
            self._imag_cache = tuple(np.vstack(x) if x else np.zeros((0, 2), dtype=np.int64) for x in (u_l, go_l, td_l))
        pool_u, pool_go, pool_td = self._imag_cache
        if len(pool_u) == 0:
            raise RuntimeError('no imagination start states')

        n_go = int(round(batch * 0.25))
        n_td = int(round(batch * 0.25))
        n_u = batch - n_go - n_td

        def draw_or_u(arr, n):
            if n <= 0:
                return np.zeros((0, 2), dtype=np.int64)
            src = arr if len(arr) > 0 else pool_u
            return src[rng.integers(0, len(src), size=n)]

        picks_arr = np.vstack([draw_or_u(pool_go, n_go), draw_or_u(pool_td, n_td), draw_or_u(pool_u, n_u)])
        picks_arr = picks_arr[:batch]
        B = len(picks_arr)
        s0 = np.zeros((B, 68), dtype=np.float32)
        ctx = np.zeros((B, 1), dtype=np.float32)
        intent0 = np.zeros((B, 4), dtype=np.float32)
        target_rad = np.zeros(B, dtype=np.float32)
        speed = np.zeros(B, dtype=np.float32)
        fixed_intent = np.zeros(B, dtype=bool)
        t0_list = picks_arr[:, 1].tolist()
        obs_ep, ctrl_ep, go_ep, uexec_ep = [], [], [], []
        ref_ids = np.zeros(B, dtype=np.int64)
        ep_ids = picks_arr[:, 0].astype(np.int64)
        no_go_modes = np.zeros(B, dtype=np.float32)
        for b, eid_np in enumerate(ep_ids):
            eid = int(eid_np)
            t = int(t0_list[b])
            ep = self.episodes[eid]
            s0[b] = ep['s'][t]
            ctx[b, 0] = (ep['mu'] - 1.0) * 10.0
            intent0[b] = ep['intent'][t]
            target_rad[b] = ep['target_rad']
            speed[b] = ep['intent'][t, 0]
            fixed_intent[b] = bool(ep['fixed_intent'])
            ref_ids[b] = ep.get('ref_id', -1)
            no_go_modes[b] = ep.get('no_go_mode', 0.0)
            obs_ep.append(ep['obs_cur'])
            ctrl_ep.append(ep['ctrl_sent'])
            go_ep.append(ep['go_latch'])
            uexec_ep.append(ep['u_exec'])
        return dict(s0=s0, ctx=ctx, intent0=intent0, target_rad=target_rad, speed=speed,
                    fixed_intent=fixed_intent, t0=t0_list, obs_ep=obs_ep, ctrl_ep=ctrl_ep, go_ep=go_ep,
                    ref_ids=ref_ids, ep_ids=ep_ids, no_go_mode=no_go_modes, uexec_ep=uexec_ep)


def rem_init(batch, u, l, t):
    return max(0, batch - u - l - t)
