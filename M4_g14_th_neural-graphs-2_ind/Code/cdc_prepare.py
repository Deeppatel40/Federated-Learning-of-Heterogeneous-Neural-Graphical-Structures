"""
Build the FedNGM Infant Mortality table from the CDC/NCHS 2015 cohort linked
birth--infant death file.

This is the dataset the FedNGM paper evaluates on (its Section 3.1): CDC Birth
Cohort Linked Birth -- Infant Death Data Files, 2015, ~3.99M live births.

    python cdc_prepare.py <LinkCO15US.zip> <out_dir>

The archive holds a fixed-width 1384-byte-per-record denominator file
(VS15LKBC.PublicUse.DUSDENOM, ~5.3 GB uncompressed). We stream it out of the
zip, slice only the columns we need, and write a compact parquet table, so the
5.3 GB is never materialized on disk.

Field positions come from the NCHS user guide (LinkCO15Guide.pdf) and are
1-indexed inclusive, exactly as the guide prints them.
"""

import os
import sys
import zipfile

import numpy as np
import pandas as pd

MEMBER = 'VS15LKBC.PublicUse.DUSDENOM'
RECLEN = 1384
TERM = 2                       # CRLF

# name -> (start, end) 1-indexed inclusive, per LinkCO15Guide.pdf
FIELDS = {
    # --- date of birth
    'dob_mm':    (13, 14),     'dob_wk':    (23, 23),
    # --- mother / father demographics
    'bfacil3':   (50, 50),     'restatus':  (104, 104),
    'mrace31':   (105, 106),   'mrace6':    (107, 107),
    'mbrace':    (110, 110),   'mhisp_r':   (115, 115),
    'mracehisp': (117, 117),   'mager':     (75, 76),
    'mager9':    (79, 79),     'dmar':      (120, 120),
    'meduc':     (124, 124),   'fagecomb':  (147, 148),
    'frace31':   (151, 152),   'frace6':    (153, 153),
    'fhisp_r':   (160, 160),   'fracehisp': (162, 162),
    'feduc':     (163, 163),
    # --- birth order / history
    'priorlive': (171, 172),   'priordead': (173, 174),
    'lbo_rec':   (179, 179),   'tbo_rec':   (182, 182),
    'illb_r':    (198, 200),
    # --- pregnancy care and complications
    'precare':   (224, 225),   'precare5':  (227, 227),
    'cig_0':     (253, 254),   'cig_1':     (255, 256),
    'cig_2':     (257, 258),   'cig_3':     (259, 260),
    'cig_rec':   (269, 269),   'bmi':       (283, 286),
    'wtgain':    (304, 305),   'rf_gdiab':  (314, 314),
    'rf_phype':  (315, 315),   'rf_ghype':  (316, 316),
    'rf_e':      (317, 317),   'rf_drg':    (326, 326),
    'rf_art':    (327, 327),   'rf_cesar':  (331, 331),
    'rf_cesarn': (332, 333),   'no_risks':  (337, 337),
    # --- labour and delivery
    'ld_indl':   (383, 383),   'ld_antb':   (386, 386),
    'ld_chor':   (387, 387),   'ld_anes':   (388, 388),
    'me_pres':   (401, 401),   'me_rout':   (402, 402),
    'me_trial':  (403, 403),   'dmeth_rec': (408, 408),
    'attend':    (433, 433),   'pay':       (435, 435),
    # --- newborn
    'apgar5':    (444, 445),   'dplural':   (454, 454),
    'sex':       (475, 475),   'combgest':  (490, 491),
    'brthwgt':   (512, 515),   'ab_aven1':  (517, 517),
    'ab_surf':   (520, 520),   'ab_anti':   (521, 521),
    'ab_seiz':   (522, 522),   'no_abnorm': (531, 531),
    # --- congenital anomalies
    'ca_anen':   (537, 537),   'ca_cdh':    (540, 540),
    'ca_omph':   (541, 541),   'ca_gast':   (542, 542),
    'ca_limb':   (549, 549),   'ca_cleft':  (550, 550),
    'ca_clpal':  (551, 551),   'ca_down':   (552, 552),
    'ca_disor':  (553, 553),   'ca_hypo':   (554, 554),
    # --- linked infant death (blank when the infant survived the first year)
    'aged':      (1356, 1358), 'ucod':      (1368, 1371),
}

# Numeric columns and the sentinel values the guide uses for "unknown".
NUMERIC = {
    'mager': (), 'fagecomb': (99,), 'priorlive': (99,), 'priordead': (99,),
    'illb_r': (888, 999), 'precare': (99,), 'bmi': (99.9,),
    'cig_0': (99, 98), 'cig_1': (99, 98), 'cig_2': (99, 98), 'cig_3': (99, 98),
    'wtgain': (99, 98), 'apgar5': (99,), 'combgest': (99,), 'brthwgt': (9999,),
    'rf_cesarn': (99,), 'aged': (),
}
CHUNK = 200_000


def parse_chunk(raw, names, starts, ends):
    """Slice a block of fixed-width records into a DataFrame of strings."""
    n = len(raw) // (RECLEN + TERM)
    arr = np.frombuffer(raw, dtype='S%d' % (RECLEN + TERM), count=n)
    flat = arr.tobytes().decode('latin-1')
    step = RECLEN + TERM
    out = {}
    for name, s, e in zip(names, starts, ends):
        # build the column by striding through the flat buffer
        col = [flat[i * step + s - 1: i * step + e] for i in range(n)]
        out[name] = col
    return pd.DataFrame(out)


def main(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    names = list(FIELDS)
    starts = [FIELDS[n][0] for n in names]
    ends = [FIELDS[n][1] for n in names]

    frames = []
    total = 0
    with zipfile.ZipFile(zip_path) as z:
        size = z.getinfo(MEMBER).file_size
        print(f'streaming {MEMBER} ({size / 2**30:.2f} GiB uncompressed)')
        with z.open(MEMBER) as f:
            buf = b''
            while True:
                block = f.read(CHUNK * (RECLEN + TERM))
                if not block:
                    break
                buf += block
                n = len(buf) // (RECLEN + TERM)
                if n:
                    usable = n * (RECLEN + TERM)
                    frames.append(parse_chunk(buf[:usable], names, starts, ends))
                    buf = buf[usable:]
                    total += n
                    if total % 1_000_000 < CHUNK:
                        print(f'  {total:,} records', flush=True)
            if buf.strip():
                print(f'  warning: {len(buf)} trailing bytes ignored')

    df = pd.concat(frames, ignore_index=True)
    print(f'parsed {len(df):,} records')

    # ---- typing and missing-value handling
    df['died'] = (df['aged'].str.strip() != '').astype(np.int8)
    df['ucod'] = df['ucod'].str.strip()

    for col, sentinels in NUMERIC.items():
        # BMI is stored with a literal decimal point ("27.9"); everything else
        # is a plain integer field. to_numeric handles both.
        v = pd.to_numeric(df[col].str.strip(), errors='coerce')
        for s in sentinels:
            v = v.mask(v == s)
        df[col] = v

    # Positions that turn out to be blank for every record carry no information.
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        print(f'dropping all-missing columns: {empty}')
        df = df.drop(columns=empty)

    cat = [c for c in df.columns if c not in NUMERIC and c not in ('ucod', 'died')]
    for c in cat:
        df[c] = df[c].str.strip().replace('', np.nan).astype('category')

    path = os.path.join(out_dir, 'infant_mortality_2015.parquet')
    df.to_parquet(path, index=False)
    print(f'wrote {path}  ({os.path.getsize(path) / 2**20:.0f} MiB)')

    # ---- sanity checks against published 2015 vital statistics
    print('\n--- sanity checks ---')
    print(f'records                 {len(df):,}   (NCHS 2015 births: 3,988,733)')
    print(f'linked infant deaths    {int(df["died"].sum()):,} '
          f'({df["died"].mean() * 1000:.2f} per 1,000; published IMR 2015: 5.90)')
    print(f'mean birthweight        {df["brthwgt"].mean():.0f} g')
    print(f'mean gestational age    {df["combgest"].mean():.2f} weeks')
    print(f'cesarean (me_rout=4)    {(df["me_rout"] == "4").mean():.3f}')
    print(f'medicaid/uninsured      {df["pay"].isin(["1", "3"]).mean():.3f}')
    print(f'college degree (meduc>=5) '
          f'{df["meduc"].isin(["5", "6", "7", "8"]).mean():.3f}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
