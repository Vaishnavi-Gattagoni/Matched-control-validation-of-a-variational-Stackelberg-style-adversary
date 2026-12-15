"""Shared pieces: tensor construction, GRIP++ model wrapper (re-uses Driving_Code's
autonomous_driving.Model unchanged), training, ADE/FDE evaluation.

Deviations from Driving_Code (state them in the paper):
  * data are held as tensors (npz windows), not one JSON file per slice;
  * the adjacency is computed once per window from the clean last observed frame and kept
    fixed when the observation is manipulated;
  * the uncertainty head's first Linear layer (hard-coded for 120 nodes in the original) is
    re-sized to the dataset's num_node. Predictions do not depend on this head.
  * GRIP++ is trained from scratch on each dataset (no pretrained best_model.pt is assumed).
"""
import os, json, time, copy
import numpy as np
import torch
import torch.nn as nn
import autonomous_driving as AD
from config import OBS, PRED

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True      # LSTM kernels may still be non-bit-exact across machines
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ data
class Windows:
    """Holds CPU tensors for one split. X:(N,4,6,V) Y:(N,2,6,V) A:(N,3,V,V) valid:(N,V)"""
    def __init__(self, npz_path, meta, rescale=None, cache_A=True):
        z = np.load(npz_path)
        pos, head, valid = z["pos"], z["head"], z["valid"]
        self.N, self.V = pos.shape[0], pos.shape[1]
        d = pos[:, :, 1:] - pos[:, :, :-1]                      # (N,V,11,2) displacements
        if rescale is None:
            dd = d[valid]                                         # (K,11,2)
            rescale = float(dd.std()) + 1e-6
        self.rescale = rescale
        d = d / rescale
        self.d_obs = torch.from_numpy(d[:, :, :OBS - 1]).float()       # (N,V,5,2) obs displacements
        d_fut = d[:, :, OBS - 1:]                                      # (N,V,6,2) future displacements
        self.Y = torch.from_numpy(d_fut).float().permute(0, 3, 2, 1).contiguous()   # (N,2,6,V)
        self.head = torch.from_numpy(head[:, :, :OBS]).float()                     # (N,V,6)
        self.valid = torch.from_numpy(valid)
        self.pos_last = pos[:, :, OBS - 1]
        self.X = self.build_X(self.d_obs)
        # adjacency
        apath = npz_path.replace(".npz", f"_A{meta['neighbor_dist']:g}.npy")
        if cache_A and os.path.exists(apath):
            self.A = torch.from_numpy(np.load(apath))
        else:
            g = AD.Graph(num_node=self.V, max_hop=2)
            A = np.zeros((self.N, 3, self.V, self.V), np.float32)
            for n in range(self.N):
                k = int(valid[n].sum())
                xy = pos[n, :k, OBS - 1]
                dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
                nb = np.zeros((self.V, self.V))
                nb[:k, :k] = (dist < meta["neighbor_dist"]).astype(float)
                A[n] = _norm_adj(g, nb)
            self.A = torch.from_numpy(A)
            if cache_A:
                np.save(apath, A)

    def build_X(self, d_obs):
        """d_obs (N,V,5,2) displacement history -> model input (N,4,6,V)."""
        N, V = d_obs.shape[:2]
        disp = torch.zeros(N, V, OBS, 2, dtype=d_obs.dtype, device=d_obs.device)
        disp[:, :, 1:] = d_obs
        mark = self.valid.to(d_obs.device).float()[:, :, None].expand(N, V, OBS)
        disp = disp * mark[..., None]
        X = torch.stack([disp[..., 0], disp[..., 1], self.head.to(d_obs.device) * mark, mark], 1)  # (N,4,V,6)
        return X.permute(0, 1, 3, 2).contiguous()                                                  # (N,4,6,V)


def _norm_adj(g, nb):
    A = g.get_adjacency(nb)
    return g.normalize_adjacency(A)


def load_split(cache, dataset, split, rescale=None):
    meta = json.load(open(os.path.join(cache, f"{dataset}_meta.json")))
    return Windows(os.path.join(cache, f"{dataset}_{split}.npz"), meta, rescale), meta


# ------------------------------------------------------------------ model
class GRIPpp(AD.Model):
    """Driving_Code GRIP++ with the uncertainty head sized for V nodes."""
    def __init__(self, V):
        super().__init__(in_channels=4, graph_args={"max_hop": 2, "num_node": V}, edge_importance_weighting=True)
        self.trajectory_uncertainty.pose_regressor[0] = nn.Linear(24 * V, self.trajectory_uncertainty.emb_dims // 2)


def evidential_loss(gt, params, lmbda=0.1):
    """Same NIG loss as GRIPInterface.evidential_loss in Driving_Code (incl. its (N,1,T,1) broadcast)."""
    gamma, nu, alpha, beta = params
    N, C, T, V = gt.shape
    f = lambda t: t.reshape(N, 1, T, 1).expand(-1, C, T, V)
    gamma, nu, alpha, beta = f(gamma), f(nu), f(alpha), f(beta)
    eps = 1e-6
    inter = 2 * beta * (1 + nu)
    nll = 0.5 * torch.log(torch.pi / (nu + eps)) - alpha * torch.log(inter + eps) \
          + (alpha + 0.5) * torch.log(nu * (gt - gamma) ** 2 + inter + eps) + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)
    reg = torch.abs(gt - gamma) * (2. * nu + alpha)
    return torch.mean(nll) + lmbda * torch.mean(reg)


def masked_mse(pred, gt, valid):
    m = valid[:, None, None, :].float()
    return (((pred - gt) ** 2) * m).sum() / (m.sum() * pred.shape[1] * pred.shape[2] + 1e-9)


def forward(model, X, A, Y):
    return model(pra_x=X, pra_A=A, pra_pred_length=PRED, pra_teacher_forcing_ratio=0, pra_teacher_location=Y)


def train(model, X, A, Y, valid, epochs, batch=16, lr=1e-3, use_evidential=True, tlimit=None, tag="train",
          hist=None, deadline=None, info=None):
    """Supervised GRIP++ training (MSE + 0.01*evidential, as in Driving_Code retrain).

    `deadline` is an absolute time.time() value checked before EVERY batch. `info` (dict) receives
    epochs_requested / epochs_completed / interrupted. If interrupted the model weights are PARTIALLY
    trained and MUST NOT be used as a finished model: callers have to inspect info["interrupted"].
    An epoch that is cut part-way is not counted as completed."""
    if info is None:
        info = {}
    info.update(epochs_requested=epochs, epochs_completed=0, interrupted=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = X.shape[0]
    t0 = time.time()
    if tlimit:
        deadline = min(deadline, t0 + tlimit) if deadline else t0 + tlimit
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        tot, nb = 0.0, 0
        for i in range(0, N, batch):
            if deadline is not None and time.time() > deadline:
                info["interrupted"] = True
                break
            ix = perm[i:i + batch]
            x, a, y, v = X[ix].to(DEV), A[ix].to(DEV), Y[ix].to(DEV), valid[ix].to(DEV)
            pred, _, _, unc = forward(model, x, a, y)
            loss = masked_mse(pred, y, v)
            if use_evidential:
                loss = loss + 0.01 * evidential_loss(y, unc)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        if info["interrupted"]:
            print(f"[{tag}] INTERRUPTED by time limit during epoch {ep+1}/{epochs}; completed epochs={info['epochs_completed']}", flush=True)
            break
        info["epochs_completed"] = ep + 1
        print(f"[{tag}] epoch {ep+1}/{epochs} loss={tot/max(nb,1):.4f} t={time.time()-t0:.0f}s", flush=True)
        if hist is not None:
            hist.append({"tag": tag, "epoch": ep + 1, "loss": tot / max(nb, 1), "t_s": time.time() - t0})
    model.eval()
    return model


def predict(model, x, a, y):
    """model: GRIP++ nn.Module, or the string "cv" for the constant-velocity baseline
    (every future step repeats the last observed displacement)."""
    if isinstance(model, str):
        assert model == "cv"
        return x[:, :2, -1:, :].expand(-1, -1, PRED, -1).contiguous()
    return forward(model, x, a, y)[0]


@torch.no_grad()
def agent_errors(model, X, A, Y, valid, rescale, batch=64):
    """Per-agent ADE and FDE in metres (numpy arrays, order = valid.nonzero() row-major)."""
    if not isinstance(model, str):
        model.eval()
    ades, fdes = [], []
    for i in range(0, X.shape[0], batch):
        x, a, y, v = X[i:i + batch].to(DEV), A[i:i + batch].to(DEV), Y[i:i + batch].to(DEV), valid[i:i + batch].to(DEV)
        pred = predict(model, x, a, y)
        err = torch.linalg.norm((torch.cumsum(pred, 2) - torch.cumsum(y, 2)) * rescale, dim=1)   # (N,6,V)
        ades.append(err.mean(1)[v].cpu()); fdes.append(err[:, -1][v].cpu())
    return torch.cat(ades).numpy(), torch.cat(fdes).numpy()


def ade_fde(model, X, A, Y, valid, rescale, batch=32):
    a, f = agent_errors(model, X, A, Y, valid, rescale, batch)
    return float(a.mean()), float(f.mean())


def subset(win, idx):
    """Shallow copy of a Windows object restricted to window indices idx (tensor/list)."""
    import copy as _c
    w = _c.copy(win)
    idx = torch.as_tensor(idx)
    for k in ("X", "Y", "A", "valid", "head", "d_obs"):
        setattr(w, k, getattr(win, k)[idx])
    w.pos_last = win.pos_last[idx.numpy()]
    w.N = len(idx)
    return w


def snapshot(model):
    return copy.deepcopy(model).eval()
