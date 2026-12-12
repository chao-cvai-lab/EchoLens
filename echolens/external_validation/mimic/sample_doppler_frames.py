"""Draw the spectral Doppler review set: a random pool of 200 stills, then 40 of them. Writes manifest.csv.

Spectral stills carry no view label to stratify on. The first 40 frames drawn were used in an earlier, unblinded review
and are excluded, so the review set is drawn from the remaining 160.
"""
import argparse
import os
import random

import duckdb
import numpy as np
import pandas as pd

from echolens.paths import PATHS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--excluded", type=int, default=40)
    ap.add_argument("--review", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    con = duckdb.connect(f"{PATHS.mimic_root}/cache/work/pull.duckdb", read_only=True)
    rows = con.execute("SELECT dicom_filepath, study_id FROM still_pulled "
                       "WHERE verdict = 'still_spectral' ORDER BY dicom_filepath").fetchall()
    rng = random.Random(a.seed)
    pool = rng.sample(rows, a.pool)
    excluded = set(rng.sample(range(a.pool), a.excluded))
    rest = [i for i in range(a.pool) if i not in excluded]
    review = set(np.random.default_rng(a.seed + 1).choice(rest, size=a.review, replace=False).tolist())

    df = pd.DataFrame([dict(image=os.path.basename(path)[:-4], study_id=study, in_review=int(i in review))
                       for i, (path, study) in enumerate(pool)])
    df.to_csv("manifest.csv", index=False)
    print(f"pool {len(df)} frames from {df.study_id.nunique()} studies; review set {df.in_review.sum()} frames")


if __name__ == "__main__":
    main()
