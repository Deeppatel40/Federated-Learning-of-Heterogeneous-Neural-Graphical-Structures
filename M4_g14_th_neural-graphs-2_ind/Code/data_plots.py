"""
Data figures for the M3 report: what the CDC cohort and the federated splits
actually look like, before any model is fitted.

    python data_plots.py <prepared_dir> <out_dir>

These exist because two properties of the data drive every result in the
report, and neither is visible from the metric tables alone: the regression
targets have long left tails that a mean predictor handles deceptively well,
and infant death is a ~0.6% event that the paper's protocol deliberately
oversamples into the client splits.

Style and palette are imported from plots so the whole report reads as one
system.
"""

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

# `python -I` drops the script's own directory from sys.path, so put it back
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plots import (CLIENTS, C_OURS_L, C_PAPER_L, C_PAPER_G, C_BASE,  # noqa: E402
                      C_OURS_G, INK_SOFT, SURFACE, _save, _style)

SPLITS = CLIENTS + ['public']
SPLIT_COLOR = {'C1': C_OURS_L, 'C2': C_PAPER_L, 'C3': C_PAPER_G,
               'public': C_BASE}


def load_cols(prepared, split, cols, nrows=0):
    """Read a few columns of one split without materializing the rest."""
    pf = pq.ParquetFile(os.path.join(prepared, split + '.parquet'))
    out = {c: [] for c in cols}
    seen = 0
    for b in pf.iter_batches(batch_size=100000, columns=cols):
        for c in cols:
            out[c].append(b.column(cols.index(c)).to_numpy(zero_copy_only=False))
        seen += b.num_rows
        if nrows and seen >= nrows:
            break
    return {c: np.concatenate(v)[:nrows or None] for c, v in out.items()}


def fig_targets(prepared, path, nrows=500000):
    """The two regression targets, conditioned on the survival outcome.

    Plotting the targets per split was the obvious figure and the wrong one:
    the four splits are near-identical in these marginals, so it showed four
    curves on top of each other. Conditioning on the outcome instead shows
    what the model is actually being asked to find. Each group is normalized
    separately -- deaths are ~0.6% of rows, so a shared normalization would
    flatten them into the axis.

    Drawn from the public half, which is a stratified, unbiased sample of the
    cohort and is shuffled on disk, so a prefix is representative.
    """
    _style()
    d = load_cols(prepared, 'public', ['combgest', 'brthwgt', 'died'], nrows)
    died = d['died'] == 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    panels = [(a1, 'combgest', np.arange(17, 48, 1), 'gestational age (weeks)',
               'Gestational age', 37, 'preterm\n$<$37 wk'),
              (a2, 'brthwgt', np.arange(0, 5600, 150), 'birthweight (g)',
               'Birthweight', 2500, 'low birthweight\n$<$2500 g')]
    for ax, col, bins, xlab, title, thr, note in panels:
        v = d[col]
        ok = np.isfinite(v)
        for mask, color, lab in [(ok & ~died, C_BASE, 'survived'),
                                 (ok & died, C_OURS_G, 'died in first year')]:
            ax.hist(v[mask], bins=bins, color=color, lw=2.0, histtype='step',
                    density=True, label=lab)
        ax.axvline(thr, color=INK_SOFT, lw=1.0, ls=':')
        ax.annotate(note, xy=(thr - (bins[1] - bins[0]), ax.get_ylim()[1] * 0.62),
                    ha='right', fontsize=7.5, color=INK_SOFT, style='italic')
        ax.set_xlabel(xlab)
        ax.set_title(title, fontsize=9)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    a1.set_ylabel('density (each group separately)')
    a1.legend(loc='upper left', fontsize=8)
    fig.suptitle('Why the targets matter: both separate survivors from deaths',
                 y=1.04)
    fig.tight_layout()
    return _save(fig, path)


def fig_splits(prepared, path):
    """How the paper's protocol builds the clients: halve, then oversample.

    The left panel is split size; the right is the infant death rate, which is
    what the oversampling is actually manipulating. The national rate is drawn
    as a reference, because the gap between it and the client bars is the
    distribution shift every client model is trained under.
    """
    _style()
    rates, sizes = {}, {}
    for s in SPLITS:
        d = load_cols(prepared, s, ['died'])
        v = d['died'][np.isfinite(d['died'])]
        sizes[s] = len(d['died'])
        rates[s] = 1000.0 * float(v.mean())
    nat = os.path.join(prepared, 'infant_mortality_2015.parquet')
    nat_rate = None
    if os.path.exists(nat):
        v = load_cols(os.path.dirname(nat), 'infant_mortality_2015', ['died'])
        v = v['died'][np.isfinite(v['died'])]
        nat_rate = 1000.0 * float(v.mean())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    names = SPLITS
    cols = [SPLIT_COLOR[s] for s in names]
    b = a1.bar(names, [sizes[s] / 1e3 for s in names], color=cols,
               edgecolor=SURFACE, linewidth=2, width=0.62)
    a1.bar_label(b, fmt='%.0fk', padding=2, fontsize=8, color=INK_SOFT)
    a1.set_ylabel('rows (thousands)')
    a1.set_title('Split size', fontsize=9)

    b = a2.bar(names, [rates[s] for s in names], color=cols,
               edgecolor=SURFACE, linewidth=2, width=0.62)
    a2.bar_label(b, fmt='%.2f', padding=2, fontsize=8, color=INK_SOFT)
    a2.set_ylabel('infant deaths per 1000 births')
    a2.set_title('Infant death rate', fontsize=9)
    if nat_rate:
        a2.axhline(nat_rate, color=C_OURS_G, lw=1.6, ls='--', zorder=3)
        # Sits over C3, the one bar shorter than the national line, so the
        # label clears both the bars and their value labels.
        a2.annotate(f'national {nat_rate:.2f}', xy=(0.56, nat_rate),
                    xycoords=('axes fraction', 'data'), ha='left',
                    va='bottom', fontsize=7.5, color=C_OURS_G)
    for ax in (a1, a2):
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.margins(y=0.18)
    fig.suptitle('The federated splits: a held-out public half, '
                 'three oversampled clients', y=1.04)
    fig.tight_layout()
    _save(fig, path)
    return {'death_rate': {s: round(rates[s], 2) for s in SPLITS},
            'rows': {s: int(sizes[s]) for s in SPLITS},
            'national_death_rate': round(nat_rate, 2) if nat_rate else None}


def main(prepared, out_dir, res_path=None):
    fig_targets(prepared, os.path.join(out_dir, 'fig8_data_targets.png'))
    stats = fig_splits(prepared, os.path.join(out_dir, 'fig9_data_splits.png'))
    print('\ndata figures written to', os.path.abspath(out_dir))
    if res_path:
        # Same contract as the rest of the report: numbers quoted in the prose
        # come from the results JSON, never retyped from a figure or a log.
        import json
        res = json.load(open(res_path))
        res['data_stats'] = stats
        json.dump(res, open(res_path, 'w'), indent=1)
        print('wrote data_stats into', res_path)
    return 0


if __name__ == '__main__':
    mpl.use('Agg')
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
