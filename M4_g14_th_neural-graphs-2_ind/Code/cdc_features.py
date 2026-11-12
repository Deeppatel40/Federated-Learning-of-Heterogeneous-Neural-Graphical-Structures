"""
Turn the CDC splits into the NGM-generic input matrix.

The paper (Section 3): "The categorical input was converted to its one-hot
vector representation and added to the real-valued features which gave us
roughly ~500 features as input."

Continuous columns are kept as-is. Categorical columns are one-hot encoded.
Missing values get their own indicator level for categoricals, and for
continuous columns are filled with the column median plus a separate
`<col>_isna` indicator, so missingness is modelled rather than silently imputed.

    python cdc_features.py <prepared_dir>

Writes <prepared_dir>/features/{C1,C2,C3,public}.parquet plus meta.pkl holding
the column order, the dtype map ('r' real / 'c' categorical) that the
NGM-generic code expects, and the fitted encoder.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

CONTINUOUS = ['mager', 'fagecomb', 'priorlive', 'priordead', 'illb_r',
              'precare', 'cig_0', 'cig_1', 'cig_2', 'cig_3', 'bmi', 'wtgain',
              'rf_cesarn', 'apgar5', 'combgest', 'brthwgt']
# `died` is binary and kept as a real 0/1 column so AUC is well defined.
BINARY = ['died']
SPLITS = ['C1', 'C2', 'C3', 'public']


def build(prepared_dir, public_cap=300000):
    # The public split holds ~1.9M rows; one-hot encoded at ~400 features that
    # is a 3 GB matrix, which does not fit here and is far more than the
    # evaluation needs. It is shuffled on disk, so a prefix is an unbiased
    # subsample. Client splits are kept whole.
    caps = {'public': public_cap}
    frames = {}
    for name in SPLITS:
        d = pd.read_parquet(os.path.join(prepared_dir, f'{name}.parquet'))
        cap = caps.get(name)
        if cap and len(d) > cap:
            print(f'  {name}: capping feature matrix at {cap:,} of {len(d):,} rows')
            d = d.iloc[:cap].reset_index(drop=True)
        frames[name] = d
    cols = list(frames['C1'].columns)
    categorical = [c for c in cols if c not in CONTINUOUS + BINARY]
    print(f'{len(CONTINUOUS)} continuous, {len(BINARY)} binary, '
          f'{len(categorical)} categorical columns')

    # Fit the encoding on the pooled data so every split shares one feature
    # space -- the clients must agree on what column k means. Built per split
    # and merged, rather than by concatenating all four frames at once.
    medians = pd.concat([frames[s][CONTINUOUS] for s in SPLITS],
                        ignore_index=True).median()
    # Which continuous columns get a missingness indicator is decided once, on
    # the pooled data, so every split ends up with the same feature space.
    has_na = [c for c in CONTINUOUS
              if any(frames[s][c].isna().any() for s in SPLITS)]
    print(f'missingness indicators for: {has_na}')
    levels = {}
    for c in categorical:
        seen = set()
        has_nan = False
        for name in SPLITS:
            col = frames[name][c]
            seen |= set(col.dropna().astype(str).unique())
            has_nan = has_nan or bool(col.isna().any())
        levels[c] = sorted(seen) + (['NA'] if has_nan else [])
    print('one-hot width:', sum(len(v) for v in levels.values()))

    out_dir = os.path.join(prepared_dir, 'features')
    os.makedirs(out_dir, exist_ok=True)

    feature_names, dtype_map = None, None
    for s in SPLITS:
        df = frames[s]
        parts = []

        cont = df[CONTINUOUS].astype('float32')
        for c in has_na:
            parts.append(cont[c].isna().astype('float32').rename(f'{c}_isna'))
        for c in CONTINUOUS:
            cont[c] = cont[c].fillna(medians[c])
        parts.insert(0, cont)
        parts.append(df[BINARY].astype('float32'))

        for c in categorical:
            v = df[c].astype(str).where(df[c].notna(), 'NA')
            d = pd.DataFrame(
                {f'{c}_{lev}': (v == lev).astype('float32') for lev in levels[c]},
                index=df.index)
            parts.append(d)

        X = pd.concat(parts, axis=1).reset_index(drop=True).astype('float32')
        if feature_names is None:
            feature_names = list(X.columns)
            dtype_map = {}
            for name in feature_names:
                base = name.rsplit('_', 1)[0]
                dtype_map[name] = 'c' if base in levels or name.endswith('_isna') else 'r'
        X = X[feature_names]
        X.to_parquet(os.path.join(out_dir, f'{s}.parquet'), index=False)
        print(f'  {s}: {X.shape[0]:,} x {X.shape[1]}')

    meta = {
        'feature_names': feature_names,
        'dtype': dtype_map,
        'continuous': CONTINUOUS,
        'binary': BINARY,
        'categorical': categorical,
        'levels': levels,
        'medians': medians.to_dict(),
        # column groups for the four prediction targets of Section 3.2
        'targets': {
            'gestational_age': ['combgest'],
            'birthweight': ['brthwgt'],
            'survival': ['died'],
            'cause_of_death': [f'ucod_cls_{l}' for l in levels['ucod_cls']],
        },
    }
    with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    print(f'\ntotal features: {len(feature_names)} (paper: ~500)')
    print('wrote', out_dir)
    return 0


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        sys.exit(2)
    cap = int(sys.argv[2]) if len(sys.argv) == 3 else 300000
    sys.exit(build(sys.argv[1], cap))
