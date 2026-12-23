"""Dataset sintetis dan pemisahan berdasarkan ID pasangan."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "keterbacaan.csv"
MODEL_DIR = ROOT / "artifacts" / "indobert_readability"
BERT_NAME = "indobenchmark/indobert-base-p1"
SEED = 42


def split_dataset(path=DATA_PATH, seed=SEED):
    df = pd.read_csv(path)
    if set(df["label"]) != {0, 1} or df["teks"].duplicated().any():
        raise ValueError("Dataset harus memiliki dua label dan teks unik.")
    for _, group in df.groupby("pair_id"):
        if len(group) != 2 or set(group.label) != {0, 1} or group.domain.nunique() != 1:
            raise ValueError("Setiap pasangan harus memiliki satu kelas mudah dan satu kelas sulit.")
    pairs = df[["pair_id", "domain"]].drop_duplicates()
    train, remaining = train_test_split(
        pairs, test_size=0.30, random_state=seed, stratify=pairs.domain
    )
    valid, test = train_test_split(
        remaining, test_size=0.5, random_state=seed, stratify=remaining.domain
    )
    ids = [set(x.pair_id) for x in (train, valid, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    return tuple(df[df.pair_id.isin(split)].reset_index(drop=True) for split in ids)
