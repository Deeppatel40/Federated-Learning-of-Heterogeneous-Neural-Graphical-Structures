"""
Draw the recovered dependency graphs themselves — nodes and edges.

    python graph_plots.py <prepared_dir> <out_dir> [results.json]

M2 could draw its graphs directly: eight synthetic variables make a readable
picture. The CDC graph has ≈400 nodes and ≈1600 edges per client, which drawn
as-is is an unreadable hairball, so two things are done to make it legible.

1. **Collapse the one-hot encoding.** Each categorical field occupies many
   feature columns; those columns are one variable to a clinician. Collapsing
   them to a single node per NCHS field takes the graph to ~70 nodes, which is
   the level the dependency structure is actually interpretable at.
2. **Colour edges by agreement.** Each edge is drawn according to how many
   clients recovered it. This makes the consequence of the union merge of
   Equation 2 visible: an edge found by a single client enters the consensus
   with the same standing as one found by all three.

The adjacency matrices are not stored in the results JSON, so graph recovery
is repeated here; it is deterministic given the same rows and threshold, and
takes a few seconds per client.
"""

import os
import pickle
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_fedngm import recover_graph  # noqa: E402
from plots import (CLIENTS, C_BASE, C_OURS_G, C_OURS_L, C_PAPER_G,  # noqa: E402
                      C_PAPER_L, INK, INK_SOFT, SURFACE, _save, _style)

TARGETS = ['combgest', 'brthwgt', 'died']


def feature_to_field(meta):
    """Map each of the ~400 feature columns back to its source NCHS field."""
    m = {}
    for c in meta['continuous'] + meta['binary']:
        m[c] = c
    for field, levels in meta['levels'].items():
        for lev in levels:
            m[f'{field}_{lev}'] = field
    for name in meta['feature_names']:
        if name not in m:
            if name.endswith('_isna'):
                m[name] = name[:-len('_isna')]
            else:                      # fall back to the longest known prefix
                m[name] = name
    return m


def load_Z(prepared, cols, D, name, nrows, lo, rng):
    pf = pq.ParquetFile(os.path.join(prepared, 'features', name + '.parquet'))
    n = min(pf.metadata.num_rows, nrows) if nrows else pf.metadata.num_rows
    out = np.empty((n, D), dtype=np.float32)
    at = 0
    for b in pf.iter_batches(batch_size=50000, columns=cols):
        if at >= n:
            break
        take = min(b.num_rows, n - at)
        for j in range(D):
            out[at:at + take, j] = b.column(j).to_numpy(zero_copy_only=False)[:take]
        at += take
    out -= lo
    out /= rng
    np.clip(out, 0, 1, out=out)
    return out


def col_minmax(prepared, cols, D, name, nrows):
    pf = pq.ParquetFile(os.path.join(prepared, 'features', name + '.parquet'))
    mn = np.full(D, np.inf, dtype=np.float32)
    mx = np.full(D, -np.inf, dtype=np.float32)
    seen = 0
    for b in pf.iter_batches(batch_size=50000, columns=cols):
        if nrows and seen >= nrows:
            break
        arr = np.empty((b.num_rows, D), dtype=np.float32)
        for j in range(D):
            arr[:, j] = b.column(j).to_numpy(zero_copy_only=False)
        if nrows:
            arr = arr[:max(0, nrows - seen)]
        mn = np.minimum(mn, arr.min(0))
        mx = np.maximum(mx, arr.max(0))
        seen += len(arr)
        del arr
    return mn, mx


def collapse(S, cols, f2f, fields):
    """Feature-level adjacency -> field-level adjacency (any edge counts)."""
    pos = {f: i for i, f in enumerate(fields)}
    idx = np.array([pos[f2f[c]] for c in cols])
    K = len(fields)
    A = np.zeros((K, K), dtype=bool)
    ii, jj = np.nonzero(S)
    A[idx[ii], idx[jj]] = True
    np.fill_diagonal(A, False)
    return A


def packed_layout(G, aspect=1.6):
    """Lay out each connected component separately, then pack them in a grid.

    The consensus graph is not one structure but roughly twenty small ones. A
    single spring layout over all of them spends its effort pushing the
    components apart and leaves each one as an illegible clump, so each is
    laid out in its own cell instead.
    """
    import networkx as nx
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    ncol = max(2, int(np.ceil(np.sqrt(len(comps) * aspect))))

    # A twelve-node component crammed into the same cell as a two-node one is
    # what makes labels collide, so wide components take two columns.
    spans = [2 if len(c) >= 7 else 1 for c in comps]
    rows, row, used = [], [], 0
    for comp, sp in zip(comps, spans):
        if used + sp > ncol and row:
            rows.append(row)
            row, used = [], 0
        row.append((comp, sp))
        used += sp
    if row:
        rows.append(row)

    pos = {}
    nrow = len(rows)
    for r, rowitems in enumerate(rows):
        cx = 0
        for comp, sp in rowitems:
            H = G.subgraph(comp)
            if len(comp) == 1:
                sub = {next(iter(comp)): np.array([0.5, 0.5])}
            else:
                sub = nx.spring_layout(H, seed=0, k=1.0, iterations=300)
                xy = np.array(list(sub.values()))
                lo, hi = xy.min(0), xy.max(0)
                span = np.where(hi > lo, hi - lo, 1.0)
                sub = {k: (v - lo) / span for k, v in sub.items()}
            cy = nrow - 1 - r
            for k, v in sub.items():
                # leave a gutter inside each cell for the labels
                pos[k] = np.array([cx + 0.14 + (sp - 0.28) * v[0],
                                   cy + 0.18 + 0.64 * v[1]])
            cx += sp
    return pos


def draw(ax, G, pos, counts, title, nodelist=None, label_all=True):
    import networkx as nx
    colors = {1: C_BASE, 2: C_OURS_L, 3: C_OURS_G}
    for k in (1, 2, 3):
        es = [e for e in G.edges() if counts.get(frozenset(e)) == k]
        if not es:
            continue
        nx.draw_networkx_edges(G, pos, edgelist=es, ax=ax, width=0.6 + 0.5 * k,
                               edge_color=colors[k], alpha=0.75)
    deg = dict(G.degree())
    nodes = nodelist if nodelist is not None else list(G.nodes())
    sizes = [60 + 14 * deg.get(n, 0) for n in nodes]
    fill = [C_PAPER_G if n in TARGETS else '#ffffff' for n in nodes]
    edgec = [C_PAPER_G if n in TARGETS else INK_SOFT for n in nodes]
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_size=sizes,
                           node_color=fill, edgecolors=edgec, linewidths=1.0)
    if label_all:
        # nudged above the node so the label does not sit on the marker
        lp = {n: (x, y + 0.055) for n, (x, y) in pos.items()}
        nx.draw_networkx_labels(G, lp, ax=ax,
                                labels={n: n for n in nodes}, font_size=6.0,
                                font_color=INK)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
    ax.margins(0.14)


def main(prepared, out_dir, res_path=None, nrows=250000):
    import networkx as nx
    meta = pickle.load(open(os.path.join(prepared, 'features', 'meta.pkl'), 'rb'))
    cols = meta['feature_names']
    D = len(cols)
    f2f = feature_to_field(meta)
    fields = sorted(set(f2f[c] for c in cols))
    print(f'{D} feature columns -> {len(fields)} NCHS fields')

    lo = np.full(D, np.inf, dtype=np.float32)
    hi = np.full(D, -np.inf, dtype=np.float32)
    for c in CLIENTS:
        mn, mx = col_minmax(prepared, cols, D, c, nrows)
        lo, hi = np.minimum(lo, mn), np.maximum(hi, mx)
    rng = np.where(hi > lo, hi - lo, 1.0).astype('float32')

    As = {}
    for c in CLIENTS:
        Z = load_Z(prepared, cols, D, c, nrows, lo, rng)
        S = recover_graph(Z, 'pcorr')
        As[c] = collapse(S, cols, f2f, fields)
        print(f'  {c}: {int(S.sum() / 2)} feature edges '
              f'-> {int(As[c].sum() / 2)} field edges')
        del Z, S

    stack = np.stack([As[c] for c in CLIENTS])
    agree = stack.sum(0)                     # how many clients found each edge
    union = agree > 0
    print(f'  consensus: {int(union.sum() / 2)} field edges; '
          f'found by 1/2/3 clients: '
          f'{[int(((agree == k) & union).sum() / 2) for k in (1, 2, 3)]}')

    G = nx.Graph()
    G.add_nodes_from(fields)
    counts = {}
    for i, j in zip(*np.nonzero(np.triu(union, 1))):
        G.add_edge(fields[i], fields[j])
        counts[frozenset((fields[i], fields[j]))] = int(agree[i, j])

    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2))

    # Fields with no recovered dependency carry no structure to show, and
    # scattering them across the canvas pushes the connected part into
    # unreadable clumps. They are counted in the caption instead.
    linked = [n for n in G.nodes() if G.degree(n) > 0]
    GL = G.subgraph(linked).copy()
    pos = packed_layout(GL)
    draw(axes[0], GL, pos, counts,
         f'Consensus graph: {GL.number_of_nodes()} connected fields, '
         f'{GL.number_of_edges()} edges')

    # the neighbourhood of the prediction targets, which is what the models use
    keep = set(TARGETS)
    for t in TARGETS:
        if t in G:
            keep |= set(G.neighbors(t))
    H = G.subgraph(sorted(keep)).copy()
    posh = packed_layout(H, aspect=1.2)
    draw(axes[1], H, posh, counts,
         f'Neighbourhood of the prediction targets: '
         f'{H.number_of_nodes()} fields, {H.number_of_edges()} edges')

    handles = [plt.Line2D([], [], color=c, lw=2.2, label=f'found by {k} client'
                          + ('s' if k > 1 else ''))
               for k, c in [(1, C_BASE), (2, C_OURS_L), (3, C_OURS_G)]]
    handles.append(plt.Line2D([], [], marker='o', lw=0, markerfacecolor=C_PAPER_G,
                              markeredgecolor=C_PAPER_G, markersize=7,
                              label='prediction target'))
    fig.legend(handles=handles, loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Recovered dependency structure, collapsed to NCHS fields',
                 y=1.00)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, 'fig12_graph.png'))

    stats = {
        'fields': int(G.number_of_nodes()),
        'connected_fields': int(GL.number_of_nodes()),
        'field_edges': int(G.number_of_edges()),
        'by_agreement': {str(k): int(((agree == k) & union).sum() / 2)
                         for k in (1, 2, 3)},
        'target_nbrs': {t: int(G.degree(t)) for t in TARGETS if t in G},
    }
    if res_path:
        import json
        res = json.load(open(res_path))
        res['graph_fields'] = stats
        json.dump(res, open(res_path, 'w'), indent=1)
        print('wrote graph_fields into', res_path)
    return 0


if __name__ == '__main__':
    mpl.use('Agg')
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
