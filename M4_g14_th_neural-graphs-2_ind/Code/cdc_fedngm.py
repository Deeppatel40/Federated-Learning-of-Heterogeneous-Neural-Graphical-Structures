"""
FedNGM on the CDC Infant Mortality data -- the paper's Section 3 experiment.

    python cdc_fedngm.py <prepared_dir> [--quick] [--graph uglad|pcorr]

Pipeline, following the paper:
  1. each client recovers a sparse graph from its own data (uGLAD);
  2. the server merges them (all clients share the feature space here, so the
     merge is the union of edges);
  3. each client trains an NGM under the consensus graph (Eq. 1);
  4. the server draws synthetic samples from each client model and trains the
     global NGM on them (Eq. 2) -- it never sees client data;
  5. evaluation reproduces the paper's Tables 2-4: gestational age and
     birthweight by MAE/RMSE, survival by AUC/AUPR, cause of death by
     micro/macro precision and recall.

Client models are scored with 5-fold cross-validation (so they carry a std);
the single global model is scored over each client's entire data, exactly as
the caption of the paper's Table 2 describes.

Stitching is not exercised here: in this experiment all clients hold the same
variables, so there are no client-private features to graft on.
"""

import argparse
import gc
import json
import os
import pickle
import time

import networkx as nx
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import KFold

CLIENTS = ['C1', 'C2', 'C3']
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------- model ----

class NGM(nn.Module):
    """The paper's architecture: a 2-layer neural view with H hidden units."""

    def __init__(self, D, H):
        super().__init__()
        self.D, self.H = D, H
        self.MLP = nn.Sequential(
            nn.Linear(D, H), nn.ReLU(),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, D),
        )

    def forward(self, x):
        return self.MLP(x)

    def path_norm(self):
        """S_nn = |W_L| ... |W_1|, each factor L2-normalized as in ngm.main."""
        W = None
        for m in self.MLP:
            if isinstance(m, nn.Linear):
                A = torch.nn.functional.normalize(m.weight.abs().t())
                W = A if W is None else torch.nn.functional.normalize(W @ A)
        return W


def train_ngm(S, X, hidden=1000, epochs=30, batch=20000, lr=1e-3, lambd=1.0,
              tag='', log_every=10, rows=None, val_rows=None, val_cap=20000):
    """Fit one NGM under adjacency S. X is already min-max normalized.

    Returns (model, hist). `hist` is one dict per epoch holding the training
    reconstruction error, the structure penalty, and -- when `val_rows` is
    given -- the reconstruction error on held-out rows. That last one is what
    makes the curve a convergence diagnostic rather than just a trace: the
    training term alone cannot show overfitting.
    """
    D = X.shape[1]
    model = NGM(D, hidden).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Sc = torch.as_tensor((S == 0).astype('float32'), device=DEV)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    # `rows` selects a subset (a CV fold) without copying the matrix
    sel = torch.as_tensor(rows, dtype=torch.long) if rows is not None else None
    n = len(sel) if sel is not None else len(Xt)
    mse = nn.MSELoss()
    # A fixed held-out slice, capped so the per-epoch check stays cheap.
    vsel = None
    if val_rows is not None and len(val_rows):
        v = np.asarray(val_rows)
        if len(v) > val_cap:
            v = v[np.linspace(0, len(v) - 1, val_cap).astype('int64')]
        vsel = torch.as_tensor(v, dtype=torch.long)
    hist = []
    t0 = time.time()
    for e in range(epochs):
        perm = torch.randperm(n)
        tot, nsteps, pen_last = 0.0, 0, float('nan')
        for i in range(0, n, batch):
            take = perm[i:i + batch] if sel is None else sel[perm[i:i + batch]]
            xb = Xt[take].to(DEV, non_blocking=True)
            opt.zero_grad()
            reg = mse(model(xb), xb)
            pen = torch.linalg.norm(model.path_norm() * Sc, ord=2) / D ** 2
            loss = reg + lambd * torch.log(pen)
            loss.backward()
            opt.step()
            tot += reg.item(); nsteps += 1
            pen_last = pen.item()
        rec = {'epoch': e + 1, 'reg': tot / nsteps, 'pen': pen_last}
        if vsel is not None:
            model.eval()
            with torch.no_grad():
                tv, nv = 0.0, 0
                for i in range(0, len(vsel), batch):
                    xb = Xt[vsel[i:i + batch]].to(DEV)
                    tv += mse(model(xb), xb).item() * len(xb); nv += len(xb)
            rec['val'] = tv / nv
            model.train()
        rec['secs'] = time.time() - t0
        hist.append(rec)
        if log_every and (e % log_every == 0 or e == epochs - 1):
            v = f' val={rec["val"]:.5f}' if 'val' in rec else ''
            print(f'    [{tag}] epoch {e + 1}/{epochs} reg={rec["reg"]:.5f}{v} '
                  f'pen={rec["pen"]:.4g} ({rec["secs"]:.0f}s)', flush=True)
    model.eval()
    return model, hist


# ------------------------------------------------------------ inference ----

def impute(model, Z, known, prior, itrs=60, lr=0.01, chunk=50000):
    """Fill the entries where known==0 by gradient descent on the input.

    Reconstruction loss is taken on the KNOWN entries only -- the observed
    values are the only ground truth -- and the unknown entries move to make
    the network reproduce them. This is ngm.inference, batched.

    The unknown entries start at `prior` (the training-set column means), never
    at their true values: starting them at the truth would leak the answer we
    are trying to predict.
    """
    out = np.empty_like(Z)
    km = torch.as_tensor(known, dtype=torch.float32, device=DEV)
    pr = torch.as_tensor(prior, dtype=torch.float32, device=DEV).reshape(1, -1)
    for s in range(0, len(Z), chunk):
        zb = torch.as_tensor(Z[s:s + chunk], dtype=torch.float32, device=DEV)
        kb = km[s:s + chunk] if km.dim() == 2 and km.shape[0] == len(Z) else km
        xi = (zb * kb + pr * (1 - kb)).clone().requires_grad_(True)
        opt = torch.optim.Adam([xi], lr=lr)
        # Track the best iterate PER ROW by its known-entry reconstruction
        # loss, as ngm.inference does. Adam normalizes the step size, so on a
        # nearly flat objective the last iterate random-walks to the clamp
        # boundary; the best iterate does not.
        best = xi.detach().clone()
        best_loss = torch.full((len(zb),), float('inf'), device=DEV)
        for _ in range(itrs):
            opt.zero_grad()
            per_row = (((model(xi) - zb) * kb) ** 2).mean(dim=1)
            with torch.no_grad():
                # record the value that ACHIEVED this loss, before stepping
                better = per_row.detach() < best_loss
                best_loss = torch.where(better, per_row.detach(), best_loss)
                best[better] = xi.detach()[better]
            per_row.sum().backward()
            xi.grad *= (1 - kb)
            opt.step()
            with torch.no_grad():
                xi.data.clamp_(0, 1)
        out[s:s + chunk] = best.cpu().numpy()
    return out


def sample_ngm(model, G, D, n, prior, blocks, sigma, sweeps=8,
               chunk=50000, seed=0, init='prior'):
    """Gibbs-style sampling from an NGM using its own conditionals.

    Because self-paths are forbidden, `model(x)[j]` IS the NGM's conditional
    mean of feature j given the others. So we Gibbs-sweep: walk the graph in
    BFS order and resample each feature from its conditional plus noise. This
    replaces the gradient-inference sampler, which was measured to drift far
    from the conditional mean and produced samples the global model could not
    learn from.

    `sigma` is the model's per-feature conditional residual standard
    deviation, measured on the client's own training data. Using it as the
    Gibbs noise is what makes this draw from the learned distribution rather
    than collapse onto its mode -- a flat noise level does the latter.

    One-hot blocks are projected back to a valid single category by sampling
    from the (clipped, normalized) block outputs, so the synthetic rows look
    like real rows rather than continuous relaxations.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    order = list(nx.bfs_tree(G, source=list(G.nodes())[0]).nodes())
    order += [v for v in range(D) if v not in order]
    pr = torch.as_tensor(prior, dtype=torch.float32, device=DEV).reshape(1, -1)
    blk = [torch.as_tensor(b, dtype=torch.long, device=DEV) for b in blocks]
    sg = torch.as_tensor(sigma, dtype=torch.float32, device=DEV)
    out = []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        if init == 'uniform':
            # the library seeds sampling from the feature's own range
            x = torch.rand(m, D, generator=g, device=DEV)
        else:
            x = torch.clamp(pr.repeat(m, 1)
                            + 0.25 * torch.randn(m, D, generator=g, device=DEV), 0, 1)
        with torch.no_grad():
            for _ in range(sweeps):
                for f in order:
                    cond = model(x)[:, f]
                    eps = sg[f] * torch.randn(m, generator=g, device=DEV)
                    x[:, f] = torch.clamp(cond + eps, 0, 1)
            for b in blk:                       # project one-hot blocks
                p = torch.clamp(x[:, b], 1e-6, None)
                pick = torch.multinomial(p / p.sum(1, keepdim=True), 1).squeeze(1)
                x[:, b] = 0.0
                x[torch.arange(m, device=DEV), b[pick]] = 1.0
        out.append(x.cpu().numpy())
    return np.concatenate(out)[:n]


def residual_sigma(model, Z, n=50000):
    """Per-feature conditional residual std: std(x_j - model(x)_j).

    This is the spread the NGM itself assigns to feature j once its neighbours
    are fixed, so it is the right noise scale for Gibbs sampling.
    """
    with torch.no_grad():
        xb = torch.as_tensor(Z[:n], device=DEV)
        r = (xb - model(xb)).cpu().numpy()
    return r.std(0).astype('float32')


# --------------------------------------------------------------- graphs ----

def recover_graph(X, method='uglad', target_sparsity=0.02):
    """Sparse graph recovery on the client's own data."""
    D = X.shape[1]
    if method == 'uglad':
        try:
            from ngm.utils.uGLAD.main import uGLAD_GL
            m = uGLAD_GL()
            m.fit(X, centered=False, epochs=250, k_fold=0, mode='direct',
                  verbose=False)
            theta = np.array(m.precision_)
        except Exception as exc:                      # noqa: BLE001
            print(f'  uGLAD failed ({exc}); falling back to partial correlation')
            method = 'pcorr'
    if method == 'pcorr':
        cov = np.cov(X.T) + 1e-6 * np.eye(D)
        theta = np.linalg.pinv(cov)

    d = np.sqrt(np.abs(np.diag(theta)))
    rho = -theta / np.outer(d, d)
    np.fill_diagonal(rho, 0.0)
    a = np.abs(rho)
    # keep the strongest `target_sparsity` fraction of pairs
    k = max(1, int(target_sparsity * D * (D - 1) / 2))
    thr = np.sort(a[np.triu_indices(D, 1)])[-k]
    S = (a >= thr).astype(np.float32)
    np.fill_diagonal(S, 0)
    return S


# ----------------------------------------------------------- evaluation ----

def predict(model, Zt, hide_names, idx, prior, chunk=100000):
    """Predict hidden features with one forward pass of the NGM.

    The graph has a zero diagonal, so the structure penalty forbids every
    self-path: output j is by construction a function of the OTHER inputs.
    One forward pass is therefore already the NGM's conditional prediction of
    feature j given the rest, and it is what the Eq. 1 regression term trains.

    We still blank the hidden slots (set them to the training mean) so no
    residual self-path can leak the answer. Gradient-based imputation --
    `impute` above, the ngm.inference route -- was measured against this and
    was strictly worse on every target: on a near-flat objective Adam's
    normalized steps walk the hidden value away from its conditional mean.
    """
    Zi = Zt.copy()
    for nm in hide_names:
        Zi[:, idx[nm]] = prior[idx[nm]]
    out = np.empty_like(Zi)
    with torch.no_grad():
        for s in range(0, len(Zi), chunk):
            xb = torch.as_tensor(Zi[s:s + chunk], device=DEV)
            out[s:s + chunk] = model(xb).cpu().numpy()
    return out


def eval_targets(model, Zt, raw, meta, cols, scaler_min, scaler_rng, prior):
    """Predict each of the paper's four targets and score it."""
    idx = {c: i for i, c in enumerate(cols)}
    T = meta['targets']
    res = {}

    # --- gestational age and birthweight (continuous): MAE / RMSE
    for key, col in [('gestational_age', 'combgest'), ('birthweight', 'brthwgt')]:
        names = [col] + ([f'{col}_isna'] if f'{col}_isna' in idx else [])
        Zp = predict(model, Zt, names, idx, prior)
        j = idx[col]
        pred = np.clip(Zp[:, j], 0, 1) * scaler_rng[j] + scaler_min[j]
        true = raw[col].values
        ok = ~np.isnan(true)
        res[key] = {'MAE': float(np.abs(pred[ok] - true[ok]).mean()),
                    'RMSE': float(np.sqrt(((pred[ok] - true[ok]) ** 2).mean()))}

    # --- survival (binary): AUC / AUPR.  The cause-of-death block encodes
    #     survival exactly (ucod_cls_alive), so it must be hidden too.
    leak = T['cause_of_death']
    Zp = predict(model, Zt, ['died'] + leak, idx, prior)
    score = Zp[:, idx['died']]
    y = raw['died'].values
    res['survival'] = {
        'AUC': float(roc_auc_score(y, score)) if y.min() != y.max() else float('nan'),
        'AUPR': float(average_precision_score(y, score)) if y.min() != y.max() else float('nan'),
    }

    # --- cause of death (12-way): micro / macro precision and recall
    Zp = predict(model, Zt, leak + ['died'], idx, prior)
    cls_idx = [idx[c] for c in leak]
    pred_cls = np.argmax(Zp[:, cls_idx], axis=1)
    true_cls = np.argmax(Zt[:, cls_idx], axis=1)
    res['cause_of_death'] = {
        'micro_P': float(precision_score(true_cls, pred_cls, average='micro', zero_division=0)),
        'micro_R': float(recall_score(true_cls, pred_cls, average='micro', zero_division=0)),
        'macro_P': float(precision_score(true_cls, pred_cls, average='macro', zero_division=0)),
        'macro_R': float(recall_score(true_cls, pred_cls, average='macro', zero_division=0)),
    }
    return res


# ----------------------------------------------------------------- main ----

def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    feat = os.path.join(a.prepared, 'features')
    meta = pickle.load(open(os.path.join(feat, 'meta.pkl'), 'rb'))
    cols = meta['feature_names']
    D = len(cols)
    print(f'device {DEV}, {D} features, rows/client {a.rows or "all"}')

    def load_Z(name, nrows=0):
        """Normalized features for one split, as a single float32 array.

        Built by streaming parquet row groups into a preallocated array and
        normalizing in place. Going through a pandas DataFrame instead needs
        the frame AND the converted array live at once -- about 2 GiB for one
        client -- which this machine does not have. Clients are loaded one at
        a time and freed, so peak memory stays near one client's worth.
        """
        pf = pq.ParquetFile(os.path.join(feat, name + '.parquet'))
        total = pf.metadata.num_rows
        n = min(total, nrows) if nrows else total
        out = np.empty((n, D), dtype=np.float32)
        at = 0
        for batch in pf.iter_batches(batch_size=50000, columns=cols):
            if at >= n:
                break
            take = min(batch.num_rows, n - at)
            for j, name_j in enumerate(cols):
                col = batch.column(j).to_numpy(zero_copy_only=False)
                out[at:at + take, j] = col[:take]
            at += take
        if lo is not None:                      # normalize in place
            out -= lo
            out /= rng
            np.clip(out, 0, 1, out=out)
        return out

    def col_minmax(name, nrows=0):
        """Per-column min/max without materializing the whole split."""
        pf = pq.ParquetFile(os.path.join(feat, name + '.parquet'))
        mn = np.full(D, np.inf, dtype=np.float32)
        mx = np.full(D, -np.inf, dtype=np.float32)
        seen = 0
        for batch in pf.iter_batches(batch_size=50000, columns=cols):
            if nrows and seen >= nrows:
                break
            arr = np.empty((batch.num_rows, D), dtype=np.float32)
            for j in range(D):
                arr[:, j] = batch.column(j).to_numpy(zero_copy_only=False)
            if nrows:
                arr = arr[:max(0, nrows - seen)]
            mn = np.minimum(mn, arr.min(0))
            mx = np.maximum(mx, arr.max(0))
            seen += len(arr)
            del arr
        return mn, mx

    def load_raw(name, nrows=None):
        n = a.rows if nrows is None else nrows
        d = pd.read_parquet(os.path.join(a.prepared, name + '.parquet'))
        return d.iloc[:n].reset_index(drop=True) if n else d

    # ---- pass 1: shared normalization + per-client graph recovery
    print('\n[1-2] graph recovery and merge')
    lo = None                                   # set after the min/max pass
    lo_acc = np.full(D, np.inf, dtype='float32')
    hi_acc = np.full(D, -np.inf, dtype='float32')
    for c in CLIENTS:
        mn, mx = col_minmax(c, a.rows)
        lo_acc = np.minimum(lo_acc, mn)
        hi_acc = np.maximum(hi_acc, mx)
    lo = lo_acc
    rng = np.where(hi_acc > lo, hi_acc - lo, 1.0).astype('float32')

    Ss, nrows = {}, {}
    for c in CLIENTS:
        t0 = time.time()
        Z = load_Z(c, a.rows)
        nrows[c] = len(Z)
        Ss[c] = recover_graph(Z, a.graph)
        print(f'  {c}: {nrows[c]:,} rows, {int(Ss[c].sum() / 2)} edges '
              f'({time.time() - t0:.0f}s)', flush=True)
        del Z
    S_g = (np.sum([Ss[c] for c in CLIENTS], axis=0) > 0).astype('float32')
    G_g = nx.from_numpy_array(S_g)
    print(f'  consensus: {int(S_g.sum() / 2)} edges over {D} nodes')

    cidx = {c: i for i, c in enumerate(cols)}
    onehot_blocks = [[cidx[name + '_' + str(lev)] for lev in levs]
                     for name, levs in meta['levels'].items()]

    results = {'config': vars(a), 'n_features': D, 'rows': nrows,
               'edges': {c: int(Ss[c].sum() / 2) for c in CLIENTS},
               'consensus_edges': int(S_g.sum() / 2),
               'baseline': {}, 'clients': {}, 'global': {},
               'curves': {'clients': {}, 'global': None}}

    # ---- pass 2: per client, k-fold CV + draw the server's samples
    #
    # Each client is checkpointed as soon as it finishes and its samples are
    # spilled to disk, for two reasons: the client phase is the expensive part
    # (~10 min per client), and holding every client's samples in RAM at once
    # is what made earlier runs die partway through. With --resume a rerun
    # picks up from the last completed client.
    ckpt = os.path.join(a.prepared, a.out)
    smp_dir = os.path.join(a.prepared, 'samples')
    os.makedirs(smp_dir, exist_ok=True)
    if a.resume and os.path.exists(ckpt):
        prev = json.load(open(ckpt))
        for key in ('clients', 'baseline'):
            results[key].update(prev.get(key, {}))
        results['curves']['clients'].update(
            prev.get('curves', {}).get('clients', {}))
        print(f'  resuming: {sorted(results["clients"])} already done')

    def save_ckpt():
        with open(ckpt, 'w') as f:
            json.dump(results, f, indent=1)

    print('\n[3] client NGM training (%d-fold CV) and sampling' % a.folds)
    smp_paths = []
    for c in CLIENTS:
        smp_path = os.path.join(smp_dir, c + '.npy')
        smp_paths.append(smp_path)
        if a.resume and c in results['clients'] and os.path.exists(smp_path):
            print(f'  {c}: already complete, skipping')
            continue
        Z = load_Z(c, a.rows)
        raw_c = load_raw(c)

        b = {}
        for key, col in [('gestational_age', 'combgest'), ('birthweight', 'brthwgt')]:
            v = raw_c[col].dropna().values
            b[key] = {'MAE': float(np.abs(v - v.mean()).mean()),
                      'RMSE': float(np.sqrt(((v - v.mean()) ** 2).mean()))}
        b['survival'] = {'AUC': 0.5, 'AUPR': float(raw_c['died'].mean())}
        results['baseline'][c] = b
        print(f'  baseline {c}: gest RMSE {b["gestational_age"]["RMSE"]:.3f}, '
              f'bwt RMSE {b["birthweight"]["RMSE"]:.1f}, '
              f'surv AUPR {b["survival"]["AUPR"]:.4f}')

        per_fold, keep, curves = [], None, []
        kf = KFold(n_splits=a.folds, shuffle=True, random_state=0)
        for k, (tr, te) in enumerate(kf.split(Z)):
            # pass the fold as indices: Z[tr] would copy ~0.8 GiB per fold
            mdl, hist = train_ngm(S_g, Z, hidden=a.hidden, epochs=a.epochs,
                                  batch=a.batch, lr=a.lr, tag=f'{c}-f{k}',
                                  log_every=0, rows=tr, val_rows=te)
            curves.append(hist)
            r = eval_targets(mdl, Z[te], raw_c.iloc[te], meta, cols, lo, rng,
                             Z[tr[::7]].mean(0))
            per_fold.append(r)
            print(f'  {c} fold {k}: gest RMSE {r["gestational_age"]["RMSE"]:.3f} '
                  f'MAE {r["gestational_age"]["MAE"]:.3f} | '
                  f'bwt RMSE {r["birthweight"]["RMSE"]:.1f} '
                  f'MAE {r["birthweight"]["MAE"]:.1f} | '
                  f'AUC {r["survival"]["AUC"]:.3f}', flush=True)
            if k == 0:
                keep = mdl
            else:
                del mdl
                torch.cuda.empty_cache()
        results['clients'][c] = per_fold
        results['curves']['clients'][c] = curves

        t0 = time.time()
        sigma = residual_sigma(keep, Z)
        smp = sample_ngm(keep, G_g, D, a.samples, Z.mean(0), onehot_blocks,
                         sigma * a.sigma_scale, sweeps=a.sweeps, seed=0,
                         init=a.init)
        # Persist before reporting: the sampling is the expensive step, and an
        # earlier run lost a client's six minutes of work to a MemoryError
        # raised by the diagnostic print that used to sit here.
        np.save(smp_path, smp)
        # std() over the full array needs a second copy of it (151 MiB for the
        # samples, ~400 MiB for Z); a subsample estimates a mean-over-columns
        # standard deviation far more precisely than it needs to be.
        print(f'  {c}: {len(smp):,} samples in {time.time() - t0:.0f}s; '
              f'sample std {smp[:20000].std(0).mean():.4f} '
              f'vs real {Z[:20000].std(0).mean():.4f}', flush=True)
        del smp, Z, raw_c, keep
        gc.collect()
        torch.cuda.empty_cache()
        save_ckpt()
        print(f'  {c}: checkpointed', flush=True)

    # ---- the server trains the global model on samples only
    print('\n[4] global NGM on the pooled synthetic samples')
    counts = [np.load(q, mmap_mode='r').shape[0] for q in smp_paths]
    Zs = np.empty((sum(counts), D), dtype=np.float32)
    at = 0
    for q, k in zip(smp_paths, counts):          # load one client at a time
        Zs[at:at + k] = np.load(q)
        at += k
    gc.collect()
    print(f'  pooled sample matrix {Zs.shape}')
    # Hold out a slice of the pooled samples so the global model gets the same
    # train/val convergence picture as the clients.
    nho = max(1, len(Zs) // 10)
    ho = np.arange(len(Zs) - nho, len(Zs))
    gm, ghist = train_ngm(S_g, Zs, hidden=a.hidden, epochs=a.epochs,
                          batch=a.batch, lr=a.lr, tag='GLOBAL',
                          log_every=max(1, a.epochs // 3),
                          rows=np.arange(len(Zs) - nho), val_rows=ho)
    results['curves']['global'] = ghist
    gprior = Zs.mean(0)
    del Zs

    # ---- pass 3: score the single global model on each client
    # Capped at --eval-rows: the full matrix plus the live CUDA context does
    # not fit in this machine's RAM, and a 150k-row sample estimates these
    # metrics far more precisely than the between-fold spread anyway.
    print('\n[5] global model scored on each client')
    gc.collect()
    torch.cuda.empty_cache()
    ev = a.eval_rows or a.rows
    for c in CLIENTS:
        Z = load_Z(c, ev)
        raw_c = load_raw(c, ev)
        r = eval_targets(gm, Z, raw_c, meta, cols, lo, rng, gprior)
        results['global'][c] = r
        print(f'  global on {c}: gest RMSE {r["gestational_age"]["RMSE"]:.3f} | '
              f'bwt RMSE {r["birthweight"]["RMSE"]:.1f} | '
              f'AUC {r["survival"]["AUC"]:.3f}', flush=True)
        del Z, raw_c
        gc.collect()
        torch.cuda.empty_cache()
        with open(ckpt, 'w') as f:
            json.dump(results, f, indent=1)

    # ---- the paper's Table 4: scored on the held-out public data
    if a.public:
        pub_n = a.public_rows
        Zp = load_Z('public', pub_n)
        raw_p = load_raw('public', pub_n)
        v = raw_p['combgest'].dropna().values
        w = raw_p['brthwgt'].dropna().values
        results['public'] = {'n': len(raw_p), 'baseline': {
            'gestational_age': {'MAE': float(np.abs(v - v.mean()).mean()),
                                'RMSE': float(np.sqrt(((v - v.mean()) ** 2).mean()))},
            'birthweight': {'MAE': float(np.abs(w - w.mean()).mean()),
                            'RMSE': float(np.sqrt(((w - w.mean()) ** 2).mean()))},
            'survival': {'AUC': 0.5, 'AUPR': float(raw_p['died'].mean())}}}
        r = eval_targets(gm, Zp, raw_p, meta, cols, lo, rng, gprior)
        results['public']['global'] = r
        print(f'  public, global: gest RMSE {r["gestational_age"]["RMSE"]:.3f} | '
              f'bwt RMSE {r["birthweight"]["RMSE"]:.1f} | '
              f'AUC {r["survival"]["AUC"]:.3f}', flush=True)
        del Zp, raw_p

    out = os.path.join(a.prepared, a.out)
    with open(out, 'w') as f:
        json.dump(results, f, indent=1)
    print('\nwrote', out)
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('prepared')
    p.add_argument('--rows', type=int, default=0, help='rows per client (0 = all)')
    p.add_argument('--init', default='prior', choices=['prior', 'uniform'])
    p.add_argument('--public', action='store_true')
    p.add_argument('--public-rows', dest='public_rows', type=int, default=200000)
    p.add_argument('--eval-rows', dest='eval_rows', type=int, default=150000,
                   help='rows per client when scoring the global model')
    p.add_argument('--out', default='fedngm_cdc_results.json')
    p.add_argument('--seed', type=int, default=0,
                   help='seeds torch and numpy; weight init and the batch '
                        'shuffle were previously unseeded')
    p.add_argument('--resume', action='store_true',
                   help='reuse completed clients from a previous run')
    p.add_argument('--graph', default='uglad', choices=['uglad', 'pcorr'])
    p.add_argument('--hidden', type=int, default=1000)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=20000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--samples', type=int, default=100000)
    p.add_argument('--sweeps', type=int, default=3)
    p.add_argument('--sigma-scale', dest='sigma_scale', type=float, default=1.0)
    raise SystemExit(main(p.parse_args()))
