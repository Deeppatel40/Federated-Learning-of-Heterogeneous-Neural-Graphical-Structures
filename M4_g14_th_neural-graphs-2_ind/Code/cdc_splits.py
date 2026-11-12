"""
Build the FedNGM federated splits on the CDC Infant Mortality table.

Reproduces Section 3.2 and Table 1 of the paper:

  * half the dataset is set aside as *public* data, the split stratified by
    infant survival, gestational age and payment source at birth;
  * three *client* subsets are drawn from the remaining half by oversampling a
    segment of the population, each over 600,000 patients:
        C1  overrepresentation of mothers on Medicaid (pay=1) and
            without insurance (pay=3)
        C2  overrepresentation of births via cesarean section (me_rout=4)
        C3  overrepresentation of mothers with a college degree (meduc 5-8)

Published sizes: C1 635,422 / C2 645,050 / C3 645,050 / public 1,925,521.

    python cdc_splits.py <prepared_dir> [oversample_factor]
"""

import os
import sys

import numpy as np
import pandas as pd

# Paper Table 1 target sizes
TARGET = {'C1': 635_422, 'C2': 645_050, 'C3': 645_050}
PUBLIC_TARGET = 1_925_521

# The four prediction targets of Section 3.2
TARGETS = ['combgest', 'brthwgt', 'died', 'ucod_cls']

SEED = 0


def stratified_half(df, rng):
    """Public half, stratified by survival, gestational age and payment."""
    gest_bin = pd.cut(df['combgest'], [0, 27, 33, 36, 38, 40, 99],
                      labels=False, include_lowest=True)
    strata = (df['died'].astype(str) + '|' +
              gest_bin.astype('Int64').astype(str) + '|' +
              df['pay'].astype(str))
    frac = PUBLIC_TARGET / len(df)
    idx = (df.assign(_s=strata.values)
             .groupby('_s', observed=True, group_keys=False)
             .apply(lambda g: g.sample(frac=frac, random_state=SEED)))
    return idx.index


def oversample(pool, mask, target_n, factor, rng):
    """Draw target_n rows from pool, giving masked rows `factor` times the weight."""
    w = np.where(mask.values, float(factor), 1.0)
    w /= w.sum()
    take = rng.choice(pool.index.values, size=target_n, replace=False, p=w)
    return take


def cause_of_death_classes(ucod, n_top=10):
    """Cause of death as 12 values: the 10 commonest causes, `other`, `alive`."""
    coded = ucod.where(ucod.str.len() > 0, np.nan)
    top = coded.value_counts().head(n_top).index
    out = pd.Series('alive', index=ucod.index, dtype=object)
    out[coded.notna()] = 'other'
    out[coded.isin(top)] = coded[coded.isin(top)]
    return out.astype('category'), list(top)


def main(prepared_dir, factor=3.0):
    src = os.path.join(prepared_dir, 'infant_mortality_2015.parquet')
    df = pd.read_parquet(src)
    print(f'loaded {len(df):,} records from {src}')

    df['ucod_cls'], top = cause_of_death_classes(df['ucod'])
    print(f'cause-of-death classes: {len(df["ucod_cls"].cat.categories)} '
          f'(10 commonest ICD-10 codes {top[:3]}... + other + alive)')
    df = df.drop(columns=['ucod', 'aged'])

    rng = np.random.default_rng(SEED)
    pub_idx = stratified_half(df, rng)
    public = df.loc[pub_idx]
    rest = df.drop(index=pub_idx)
    print(f'public {len(public):,} (paper 1,925,521), remaining pool {len(rest):,}')

    masks = {
        'C1': rest['pay'].isin(['1', '3']),
        'C2': rest['me_rout'] == '4',
        'C3': rest['meduc'].isin(['5', '6', '7', '8']),
    }

    os.makedirs(prepared_dir, exist_ok=True)
    # Shuffle before writing. The public split is built by concatenating
    # per-stratum samples, so on disk it is ordered by stratum; any downstream
    # `head(n)` subsample of it would be drawn from one corner of the domain.
    public = public.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    public.to_parquet(os.path.join(prepared_dir, 'public.parquet'), index=False)

    print('\nclient subsets (oversample factor %.1f):' % factor)
    for c, mask in masks.items():
        idx = oversample(rest, mask, TARGET[c], factor, rng)
        sub = rest.loc[idx].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        sub.to_parquet(os.path.join(prepared_dir, f'{c}.parquet'), index=False)
        base = mask.mean()
        got = mask.loc[idx].mean()
        print(f'  {c}: n={len(sub):,} (paper {TARGET[c]:,})  '
              f'segment share {base:.3f} -> {got:.3f}')

    print('\ntarget variables:', TARGETS)
    print(f'  combgest  mean {df["combgest"].mean():.2f} weeks')
    print(f'  brthwgt   mean {df["brthwgt"].mean():.0f} g')
    print(f'  died      rate {df["died"].mean():.5f}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0))
