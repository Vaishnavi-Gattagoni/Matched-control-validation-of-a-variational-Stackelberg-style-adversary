"""Adversary components.
  AdvVAE        : per-agent VAE on the observed displacement history (5 steps x 2). cdl=True adds the
                  coupled dictionary learning (CDL) regulariser of the DSAA paper (analysis dictionary
                  phi, synthesis dictionary psi, sparse code S = phi^T Z).
  sa / acm      : simulated annealing and the alternating coordinate loop (Algo. 2 / ACM of Driving_Code),
                  restated for a latent-space adversary on tensors.
  GenSet        : fixed set of windows + frozen encoder statistics so that every SA candidate is evaluated
                  on the same noise (deterministic payoff).
  rtd_*         : robust tensor/matrix decomposition L+S purification and detection (DSAA paper, adapted).

Adaptations vs the papers (to be stated in the manuscript):
  * CDL is learned with gradient descent on  l1*sum((S^2+eps)^(p/2)) + l2*||Z - psi S||^2  (p=0.5),
    NOT the ADMM (psi) / IRLS (phi) updates of the paper.
  * RTD is a matrix (agents x 10) L+S decomposition per scene with rank-r SVD projection and an adaptive
    (MAD-based) hard threshold, not the full symmetric tensor decomposition of the paper.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import DEV, ade_fde, subset


class AdvVAE(nn.Module):
    def __init__(self, d_in=10, hid=64, latent=16, cdl=False, K=None):
        super().__init__()
        self.latent, self.cdl = latent, cdl
        self.K = K or 2 * latent
        self.enc = nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.mu, self.lv = nn.Linear(hid, latent), nn.Linear(hid, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, d_in))
        if cdl:
            self.phi = nn.Parameter(0.1 * torch.randn(latent, self.K))   # analysis dictionary
            self.psi = nn.Parameter(0.1 * torch.randn(latent, self.K))   # synthesis dictionary

    @property
    def action_dim(self):             # dimension of the mean-manipulation vector a_m
        return self.K if self.cdl else self.latent

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.lv(h)

    def cdl_loss(self, z, l1, l2, p=0.5, eps=1e-4):
        S = z @ self.phi
        return l1 * ((S ** 2 + eps) ** (p / 2)).mean() + l2 * ((z - S @ self.psi.t()) ** 2).mean()

    def shift(self, a_m):             # latent shift produced by a mean manipulation
        return a_m @ self.psi.t() if self.cdl else a_m


def train_vae(d_train, latent=16, epochs=15, cdl=False, kl_w=1e-3, l1=0.05, l2=0.1, batch=256, lr=2e-3, tag="vae",
              deadline=None, info=None, d_in=None):
    """d_train: (K,10) rescaled displacement histories of valid agents.
    Returns None (and info['interrupted']=True) if `deadline` (absolute time.time()) is hit: a partially
    trained VAE is never returned."""
    import time
    info = {} if info is None else info
    info.update(epochs_requested=epochs, epochs_completed=0, interrupted=False)
    vae = AdvVAE(d_in=d_in or d_train.shape[1], latent=latent, cdl=cdl).to(DEV)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    d = d_train.to(DEV)
    for ep in range(epochs):
        perm = torch.randperm(d.shape[0], device=DEV)
        tot = 0.0
        for i in range(0, d.shape[0], batch):
            if deadline is not None and time.time() > deadline:
                info["interrupted"] = True
                return None
            x = d[perm[i:i + batch]]
            mu, lv = vae.encode(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            loss = F.mse_loss(vae.dec(z), x) + kl_w * (-0.5 * torch.mean(1 + lv - mu ** 2 - lv.exp()))
            if cdl:
                loss = loss + vae.cdl_loss(z, l1, l2)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        info["epochs_completed"] = ep + 1
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"[{tag}] epoch {ep+1}/{epochs} loss={tot/max(1,(d.shape[0]+batch-1)//batch):.5f}", flush=True)
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae.eval()


class GenSet:
    """Fixed windows + frozen (mu, logvar, eps). gen(a_m, a_s) -> model input X with manipulated history."""
    def __init__(self, vae, win, seed=0):
        self.vae, self.win = vae, subset(win, torch.arange(win.N))
        self.dev_win = self.win
        for k in ("X", "Y", "A", "valid", "head", "d_obs"):
            setattr(self.dev_win, k, getattr(self.win, k).to(DEV))
        self.vmask = self.dev_win.valid
        D = self.dev_win.d_obs[self.vmask].reshape(-1, 10)
        with torch.no_grad():
            self.mu, self.lv = vae.encode(D)
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.eps = torch.randn(self.mu.shape, generator=g, device=DEV)
        self.D = D

    @torch.no_grad()
    def gen_dobs(self, a_m, a_s):
        a_m, a_s = a_m.to(DEV), a_s.to(DEV)
        z = self.mu + self.vae.shift(a_m)[None] + torch.exp(0.5 * (self.lv + a_s[None])) * self.eps
        out = self.vae.dec(z).reshape(-1, 5, 2)
        d = self.dev_win.d_obs.clone()
        d[self.vmask] = out
        return d

    @torch.no_grad()
    def gen_X(self, a_m, a_s):
        return self.dev_win.build_X(self.gen_dobs(a_m, a_s))

    def ade_adv(self, model, a_m, a_s, rescale):
        w = self.dev_win
        return ade_fde(model, self.gen_X(a_m, a_s), w.A, w.Y, w.valid, rescale, batch=64)[0]


def cost(a_m, a_s):
    return float(torch.norm(a_m) + torch.norm(a_s))


def screen_coords(gs, model, rescale, dim, k, delta=0.5, deadline=None):
    """Finite-difference sensitivity screening -> indices of the k most damaging coordinates
    (sparse-budget adversary). Returns (coords_m, coords_s), or None if `deadline` is hit."""
    import time
    z_m, z_s = torch.zeros(dim), torch.zeros(gs.vae.latent)
    base = gs.ade_adv(model, z_m, z_s, rescale)
    sm, ss = [], []
    for i in range(dim):
        if deadline is not None and time.time() > deadline:
            return None
        a = z_m.clone(); a[i] = delta
        sm.append(gs.ade_adv(model, a, z_s, rescale) - base)
    for i in range(gs.vae.latent):
        if deadline is not None and time.time() > deadline:
            return None
        a = z_s.clone(); a[i] = delta
        ss.append(gs.ade_adv(model, z_m, a, rescale) - base)
    top = lambda s, kk: [int(i) for i in np.argsort(-np.abs(np.array(s)))[:kk]]
    return top(sm, k), top(ss, min(k, gs.vae.latent))


def sa(a0, coords, payoff_fn, p0, e0, err_cap, maxiter, l=0.1, h=0.6, d=0.05, deadline=None):
    """Simulated annealing over the listed coordinates (structure follows Driving_Code `sa`)."""
    import time
    best, bp, be = a0.clone(), p0, e0
    for i in coords:
        if deadline is not None and time.time() > deadline:
            return best, bp, be, True                      # interrupted
        cur, pc, ec = best.clone(), bp, be
        good, jumped = cur.clone(), False
        for it in range(1, maxiter + 1):
            if deadline is not None and time.time() > deadline:
                return best, bp, be, True
            cur[i] += np.random.uniform(l, max(l + 1e-3, h - d * it))
            pn, en = payoff_fn(cur)
            if pn > pc:
                pc, ec, good = pn, en, cur.clone()
                if en > err_cap:
                    break
            elif en > ec and not jumped:      # one 'jump' allowed when error still rises
                jumped = True
            else:
                break
        if pc > bp:
            best, bp, be = good, pc, ec
    return best, bp, be, False


def acm(a_m, a_s, gs, model, rescale, C, err_cap, maxiter, coords_m, coords_s, max_rounds=2, deadline=None):
    """Alternating coordinate maximisation (Driving_Code ACM): SA on a_m, then SA on a_s."""
    def pay(am, as_):
        e = gs.ade_adv(model, am, as_, rescale)
        return e - C * cost(am, as_), e
    p, e = pay(a_m, a_s)
    for _ in range(max_rounds):
        p0 = p
        a_m, p, e, intr = sa(a_m, coords_m, lambda a: pay(a, a_s), p, e, err_cap, maxiter, deadline=deadline)
        if intr:
            return a_m, a_s, p, e, True
        a_s, p, e, intr = sa(a_s, coords_s, lambda a: pay(a_m, a), p, e, err_cap, maxiter, deadline=deadline)
        if intr:
            return a_m, a_s, p, e, True
        if abs(p - p0) < 1e-5 or e > err_cap:
            break
    return a_m, a_s, p, e, False                        


# ---------------------------------------------------------------- RTD (robust L+S)
def _lowrank(M, r):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    r = min(r, len(s))
    return (U[:, :r] * s[:r]) @ Vt[:r]


def rtd_decompose(M, r=3, iters=8, kappa=3.0):
    """M (k,10) ~ L (rank<=r) + S (sparse, adaptive hard threshold). Returns L, S."""
    S = np.zeros_like(M)
    for _ in range(iters):
        L = _lowrank(M - S, r)
        R = M - L
        tau = kappa * np.median(np.abs(R - np.median(R))) / 0.6745 + 1e-8   # adaptive robust-sigma threshold
        S = np.where(np.abs(R) > tau, R, 0.0)
    return L, S


def rtd_scores(d_obs, valid, r=3):
    """Per-agent anomaly score = ||M - L||_2 of the rank-r robust fit. d_obs (N,V,5,2) CPU, valid (N,V)."""
    N, V = valid.shape
    sc = np.zeros((N, V), np.float32)
    Ls = np.zeros((N, V, 10), np.float32)
    D = d_obs.reshape(N, V, 10).cpu().numpy(); vm = valid.cpu().numpy()
    for n in range(N):
        k = int(vm[n].sum())
        M = D[n, :k]
        if k <= r + 1:
            Ls[n, :k] = M; continue
        L, _ = rtd_decompose(M, r)
        Ls[n, :k] = L
        sc[n, :k] = np.linalg.norm(M - L, axis=1)
    return sc, Ls


def rtd_calibrate(sc, valid, q=0.95):
    return float(np.quantile(sc[valid.cpu().numpy()], q))


def rtd_purify(d_obs, valid, r, thr):
    """Replace flagged agents' histories by their low-rank reconstruction. Returns purified d_obs, flag mask."""
    sc, Ls = rtd_scores(d_obs, valid, r)
    flag = torch.from_numpy(sc > thr) & valid.cpu()
    out = d_obs.clone().cpu()
    L = torch.from_numpy(Ls).reshape(*valid.shape, 5, 2)
    out[flag] = L[flag]
    return out, flag, sc


def auroc(pos, neg):
    """Rank-based AUROC without sklearn."""
    from scipy.stats import rankdata
    x = np.concatenate([pos, neg]); r = rankdata(x)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
