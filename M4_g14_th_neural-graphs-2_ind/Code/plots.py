"""
Figures for the M3 FedNGM reproduction on the CDC Infant Mortality data.

    python plots.py <results.json> <out_dir>

Every figure sets our measurements against the numbers published in the paper
(its Tables 2-4), because the point of this milestone is agreement or
disagreement with those specific values, not our numbers in isolation.
"""

import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
    
PAPER = {
    'private': {
        'C1': {'local': {'gest_MAE': 1.453, 'gest_RMSE': 2.631,
                         'bwt_MAE': 373.28, 'bwt_RMSE': 495.24,
                         'AUC': 0.728, 'AUPR': 0.256},
               'global': {'gest_MAE': 1.412, 'gest_RMSE': 2.588,
                          'bwt_MAE': 377.93, 'bwt_RMSE': 492.26,
                          'AUC': 0.797, 'AUPR': 0.251}},
        'C2': {'local': {'gest_MAE': 1.359, 'gest_RMSE': 2.392,
                         'bwt_MAE': 379.77, 'bwt_RMSE': 497.15,
                         'AUC': 0.735, 'AUPR': 0.242},
               'global': {'gest_MAE': 1.366, 'gest_RMSE': 2.403,
                          'bwt_MAE': 379.02, 'bwt_RMSE': 499.78,
                          'AUC': 0.799, 'AUPR': 0.240}},
        'C3': {'local': {'gest_MAE': 1.427, 'gest_RMSE': 2.528,
                         'bwt_MAE': 366.47, 'bwt_RMSE': 479.41,
                         'AUC': 0.732, 'AUPR': 0.293},
               'global': {'gest_MAE': 1.370, 'gest_RMSE': 2.494,
                          'bwt_MAE': 366.08, 'bwt_RMSE': 482.12,
                          'AUC': 0.795, 'AUPR': 0.253}},
    },
    'public': {'global': {'gest_MAE': 1.384, 'gest_RMSE': 2.494,
                          'bwt_MAE': 373.29, 'bwt_RMSE': 492.30,
                          'AUC': 0.799, 'AUPR': 0.241}},
}

CLIENTS = ['C1', 'C2', 'C3']

# Categorical slots validated for all-pairs CVD separation; the baseline is a
# reference, so it is neutral gray rather than a fourth series.
C_OURS_L = '#2a78d6'    # blue   - our local NGM
C_OURS_G = '#eb6834'    # orange - our global NGM
C_PAPER_L = '#1baf7a'   # aqua   - paper local
C_PAPER_G = '#6250d6'   # violet - paper global
C_BASE = '#c3c2b7'
SURFACE, INK, INK_SOFT, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'


def _style():
    mpl.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE, 'axes.edgecolor': AXIS,
        'axes.labelcolor': INK_SOFT, 'axes.titlecolor': INK,
        'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'text.color': INK, 'xtick.color': INK_SOFT, 'ytick.color': INK_SOFT,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'grid.color': GRID,
        'grid.linewidth': 0.8, 'legend.frameon': False, 'legend.fontsize': 8.5,
        'font.size': 9,
    })


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print('saved', path)
    return fig


def _agg(res, client, key_a, key_b):
    """Mean and std over the client's CV folds for one metric."""
    v = [f[key_a][key_b] for f in res['clients'][client]]
    return float(np.mean(v)), float(np.std(v))


def fig_private(res, path):
    """Measured performance on each client's private data.

    Three series per panel: the mean-predictor reference, the locally trained
    NGM scored by cross-validation, and the single distilled global model.
    """
    _style()
    panels = [
        ('Gestational age', 'RMSE (weeks)', 'gestational_age', 'RMSE', True),
        ('Birthweight', 'RMSE (grams)', 'birthweight', 'RMSE', True),
        ('1-year survival', 'AUC', 'survival', 'AUC', False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    x = np.arange(len(CLIENTS))
    w = 0.26

    for ax, (title, ylab, tkey, mkey, show_base) in zip(axes, panels):
        ours_l = [_agg(res, c, tkey, mkey) for c in CLIENTS]
        series = [
            ('local NGM', [m for m, _ in ours_l], [s_ for _, s_ in ours_l], C_OURS_L),
            ('global NGM', [res['global'][c][tkey][mkey] for c in CLIENTS],
             None, C_OURS_G),
        ]
        if show_base:
            series.insert(0, ('mean baseline',
                              [res['baseline'][c][tkey][mkey] for c in CLIENTS],
                              None, C_BASE))

        n = len(series)
        for i, (lab, vals, errs, col) in enumerate(series):
            off = (i - (n - 1) / 2) * w
            b = ax.bar(x + off, vals, w * 0.9, label=lab, color=col,
                       edgecolor=SURFACE, linewidth=1.5,
                       yerr=errs, capsize=2,
                       error_kw=dict(ecolor=INK_SOFT, lw=0.9))
            fmt = '%.0f' if 'gram' in ylab else '%.2f'
            ax.bar_label(b, fmt=fmt, padding=1.5, fontsize=7, color=INK_SOFT)

        ax.set_xticks(x, CLIENTS)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.margins(y=0.20)
        if not show_base:
            ax.axhline(0.5, color=INK_SOFT, lw=1, ls=':')
            # anchored to the axes, not the data: at the right edge the label
            # fell behind the last bar
            ax.annotate('chance', xy=(0.01, 0.5), xycoords=('axes fraction', 'data'),
                        fontsize=7.5, color=INK_SOFT, va='bottom', ha='left')

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(l), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Measured performance on the clients' private data "
                 '(lower is better except AUC)', y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def fig_mae(res, path):
    """The same comparison under mean absolute error."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    x = np.arange(len(CLIENTS))
    w = 0.26
    for ax, (title, ylab, tkey) in zip(axes, [
            ('Gestational age', 'MAE (weeks)', 'gestational_age'),
            ('Birthweight', 'MAE (grams)', 'birthweight')]):
        ours_l = [_agg(res, c, tkey, 'MAE') for c in CLIENTS]
        series = [
            ('mean baseline', [res['baseline'][c][tkey]['MAE'] for c in CLIENTS],
             None, C_BASE),
            ('local NGM', [m for m, _ in ours_l], [s_ for _, s_ in ours_l], C_OURS_L),
            ('global NGM', [res['global'][c][tkey]['MAE'] for c in CLIENTS],
             None, C_OURS_G),
        ]
        for i, (lab, vals, errs, col) in enumerate(series):
            off = (i - 1) * w
            b = ax.bar(x + off, vals, w * 0.9, label=lab, color=col,
                       edgecolor=SURFACE, linewidth=1.5, yerr=errs, capsize=2,
                       error_kw=dict(ecolor=INK_SOFT, lw=0.9))
            ax.bar_label(b, fmt='%.0f' if 'gram' in ylab else '%.2f',
                         padding=1.5, fontsize=7, color=INK_SOFT)
        ax.set_xticks(x, CLIENTS); ax.set_ylabel(ylab); ax.set_title(title)
        ax.grid(axis='y'); ax.set_axisbelow(True); ax.margins(y=0.18)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Mean absolute error by client', y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def fig_public(res, path):
    """The global model scored on the held-out public half."""
    if 'public' not in res:
        print('no public-data results in this run; skipping fig3')
        return None
    _style()
    ours = res['public']['global']
    base = res['public']['baseline']
    items = [('gest MAE\n(weeks)', ours['gestational_age']['MAE'],
              base['gestational_age']['MAE']),
             ('gest RMSE\n(weeks)', ours['gestational_age']['RMSE'],
              base['gestational_age']['RMSE']),
             ('bwt MAE\n(grams)', ours['birthweight']['MAE'],
              base['birthweight']['MAE']),
             ('bwt RMSE\n(grams)', ours['birthweight']['RMSE'],
              base['birthweight']['RMSE']),
             ('survival\nAUC', ours['survival']['AUC'], 0.5)]

    fig, axes = plt.subplots(1, len(items), figsize=(11, 3.4))
    for ax, (lab, o_, b_) in zip(axes, items):
        bars = ax.bar([0, 1], [b_, o_], color=[C_BASE, C_OURS_G],
                      edgecolor=SURFACE, linewidth=1.5, width=0.66)
        ax.bar_label(bars, fmt='%.0f' if 'grams' in lab else '%.2f',
                     padding=2, fontsize=7.5, color=INK_SOFT)
        ax.set_xticks([0, 1], ['baseline', 'global'], fontsize=7.5)
        ax.set_title(lab, fontsize=9)
        ax.grid(axis='y'); ax.set_axisbelow(True); ax.margins(y=0.2)
    fig.suptitle('Global NGM on held-out public data '
                 f'(n={res["public"].get("n", "?"):,})', y=1.04)
    fig.tight_layout()
    return _save(fig, path)


def fig_graphs(res, path):
    """Recovered graph sizes and how the union merge inflates them."""
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    names = CLIENTS + ['consensus $G_g$']
    vals = [res['edges'][c] for c in CLIENTS] + [res['consensus_edges']]
    cols = [C_OURS_L] * 3 + [C_OURS_G]
    b = ax.bar(names, vals, color=cols, edgecolor=SURFACE, linewidth=2, width=0.62)
    ax.bar_label(b, fmt='%d', padding=2, fontsize=8, color=INK_SOFT)
    ax.set_ylabel('edges recovered')
    ax.set_title(f'Client graphs and the union merge ({res["n_features"]} features)')
    ax.grid(axis='y'); ax.set_axisbelow(True); ax.margins(y=0.16)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- curves ----
#
# The convergence figures. `res['curves']` holds, per epoch, the training
# reconstruction error, the structure penalty, and the reconstruction error on
# rows the model never saw -- for each client fold and for the global model.


def _curve_band(ax, folds, key, color, label, ls='-'):
    """Mean over CV folds with a +/-1 std band, for one recorded quantity."""
    M = np.array([[e[key] for e in f] for f in folds if key in f[0]], dtype=float)
    if not M.size:
        return None
    x = np.arange(1, M.shape[1] + 1)
    m, sd = M.mean(0), M.std(0)
    if M.shape[0] > 1:
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.16, linewidth=0)
    ax.plot(x, m, color=color, lw=1.9, ls=ls, label=label)
    return m


def fig_convergence(res, path):
    """Per-client training vs held-out reconstruction error, by epoch."""
    _style()
    cur = res.get('curves', {}).get('clients', {})
    if not cur:
        print('no client curves in this run; skipping', path)
        return None
    fig, axes = plt.subplots(1, len(CLIENTS), figsize=(9.4, 3.2), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), CLIENTS):
        folds = cur.get(c, [])
        _curve_band(ax, folds, 'reg', C_OURS_L, 'train')
        _curve_band(ax, folds, 'val', C_OURS_G, 'held-out', ls='--')
        ax.set_yscale('log')
        ax.set_xlabel('epoch')
        ax.set_title(f'{c}  ({len(folds)} folds)', fontsize=9)
        ax.grid(True); ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel('reconstruction MSE')
    np.atleast_1d(axes)[0].legend(loc='upper right')
    fig.suptitle(r'Local NGM convergence — band is $\pm$1 std over CV folds',
                 y=1.05)
    fig.tight_layout()
    return _save(fig, path)


def fig_convergence_global(res, path):
    """The global model's own curve, and the structure penalty for every model.

    The caveat the left panel carries matters for reading the whole report: the
    global model's held-out error is held out from the *synthetic* samples it
    was trained on, not from real records. It can therefore converge cleanly
    while still being a poor model of the data -- which is what happens.
    """
    _style()
    gh = res.get('curves', {}).get('global')
    cur = res.get('curves', {}).get('clients', {})
    if not gh:
        print('no global curve in this run; skipping', path)
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))

    _curve_band(a1, [gh], 'reg', C_OURS_L, 'train (samples)')
    _curve_band(a1, [gh], 'val', C_OURS_G, 'held-out samples', ls='--')
    a1.set_yscale('log'); a1.set_xlabel('epoch')
    a1.set_ylabel('reconstruction MSE')
    a1.set_title('Global NGM on pooled synthetic samples', fontsize=9)
    a1.legend(loc='upper right')
    a1.grid(True); a1.set_axisbelow(True)
    # No in-axes note here: the curve fills the panel and any annotation sits
    # on top of it. The caption carries the caveat instead.

    for c, col in zip(CLIENTS, [C_OURS_L, C_PAPER_L, C_PAPER_G]):
        _curve_band(a2, cur.get(c, []), 'pen', col, f'{c} local')
    _curve_band(a2, [gh], 'pen', C_OURS_G, 'global', ls='--')
    a2.set_yscale('log'); a2.set_xlabel('epoch')
    a2.set_ylabel(r'$\|S_{nn}\odot S_g^c\|_2 / D^2$')
    a2.set_title('Structure penalty', fontsize=9)
    a2.legend(loc='upper right', ncol=2)
    a2.grid(True); a2.set_axisbelow(True)

    fig.suptitle('Convergence of the distilled global model', y=1.04)
    fig.tight_layout()
    return _save(fig, path)


def fig_convergence_compare(res, path):
    """Every model's held-out curve on one axis, to compare the levels reached."""
    _style()
    cur = res.get('curves', {}).get('clients', {})
    gh = res.get('curves', {}).get('global')
    if not cur:
        print('no curves in this run; skipping', path)
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for c, col in zip(CLIENTS, [C_OURS_L, C_PAPER_L, C_PAPER_G]):
        _curve_band(ax, cur.get(c, []), 'val', col, f'{c} local (real rows)')
    if gh:
        _curve_band(ax, [gh], 'val', C_OURS_G, 'global (synthetic rows)', ls='--')
    ax.set_yscale('log')
    ax.set_xlabel('epoch'); ax.set_ylabel('held-out reconstruction MSE')
    ax.set_title('Held-out error by epoch, all models')
    ax.legend(loc='upper right')
    ax.grid(True); ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, path)


def main(res_path, out_dir):
    res = json.load(open(res_path))
    fig_private(res, os.path.join(out_dir, 'fig1_private.png'))
    fig_mae(res, os.path.join(out_dir, 'fig2_mae.png'))
    fig_public(res, os.path.join(out_dir, 'fig3_public.png'))
    fig_graphs(res, os.path.join(out_dir, 'fig4_graphs.png'))
    fig_convergence(res, os.path.join(out_dir, 'fig5_convergence_clients.png'))
    fig_convergence_global(res, os.path.join(out_dir, 'fig6_convergence_global.png'))
    fig_convergence_compare(res, os.path.join(out_dir, 'fig7_convergence_all.png'))
    print('\nall figures written to', os.path.abspath(out_dir))
    return 0


if __name__ == '__main__':
    mpl.use('Agg')
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
