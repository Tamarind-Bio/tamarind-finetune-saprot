"""Read a user CSV without letting pandas turn a protein sequence into a missing value.

pandas treats the strings "NA", "N/A", "NULL", "NaN", "None" and a few others as missing by default, and "NA" is also the
valid two-residue sequence Asn-Ala. The sequence column is therefore read literally (only an empty cell is missing there);
every other column keeps pandas' default behaviour, so a missing property value is still dropped as before.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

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


def rename_selected_columns(df, sequence_column: str, property_column: str | None = None, *, reserved: Iterable[str]):
    """Rename the selected columns to the names the rest of the port reads (`sequence`, and `label` for training).

    `reserved` lists every name the port reads or folds into those two. Any OTHER column that carries one of them
    (compared ignoring case, because both paths lower-case the headers afterwards) would sit beside the selected column
    under the same name. The built-in wrote the frame to a CSV and read it back, where pandas keeps the FIRST of two
    same-named columns and renames the later one `<name>.1`: right when the selected column came first, silently the
    wrong column when it did not. Here the selected column always wins and the other one is renamed `<name>.1` (the
    name the built-in gave it when it came later), so it is carried through and can never be read in its place.
    A column selected twice is refused. One simultaneous rename, so selecting `label` as the sequence column and
    `sequence` as the property column (a swap) works.
    """
    if property_column is not None and property_column == sequence_column:
        raise ValueError(
            f"sequenceColumn and propertyColumn both name the column {sequence_column!r}; they must differ"
        )
    selected = {sequence_column: "sequence"}
    if property_column is not None:
        selected[property_column] = "label"
    taken = {name.lower() for name in reserved}
    used = {str(c).lower() for c in df.columns}
    aside = {}
    for column in df.columns:
        if column in selected or str(column).lower() not in taken:
            continue
        n = 1
        while f"{column}.{n}".lower() in used:
            n += 1
        aside[column] = f"{column}.{n}"
        used.add(aside[column].lower())
        print(f"Column {column!r} is not a selected column but has a name this tool reads: "
              f"renamed {aside[column]!r}, not used as data.")
    return df.rename(columns={**aside, **selected})
