"""Read a user CSV without letting pandas turn a protein sequence into a missing value.

pandas treats the strings "NA", "N/A", "NULL", "NaN", "None" and a few others as missing by default, and "NA" is also the
valid two-residue sequence Asn-Ala. The sequence column is therefore read literally (only an empty cell is missing there);
every other column keeps pandas' default behaviour, so a missing property value is still dropped as before.
"""

from __future__ import annotations

import os

# pandas' default NA tokens (documented under `na_values` of read_csv).
PANDAS_DEFAULT_NA = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL",
    "NaN", "None", "n/a", "nan", "null",
]


def read_csv_keep_sequences(path: str | os.PathLike[str], sequence_column: str):
    """pandas.read_csv(path) with `sequence_column` read as text and NA tokens left alone in that column only."""
    import numpy as np
    import pandas as pd

    header = list(pd.read_csv(path, nrows=0).columns)
    if sequence_column not in header:
        return pd.read_csv(path)  # the caller reports the missing column with its own message
    na_values = {column: PANDAS_DEFAULT_NA for column in header if column != sequence_column}
    df = pd.read_csv(path, keep_default_na=False, na_values=na_values, dtype={sequence_column: str})
    df[sequence_column] = df[sequence_column].where(df[sequence_column] != "", np.nan)  # an empty cell is still missing
    return df
