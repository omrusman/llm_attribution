import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
OUT = BASE / "cleaned"
HUMAN = "human"
SEED = 42
VAL_FRAC = 0.10

START = re.compile(r"^(?:@\w+\s+)*(?:[^\x00-\x7f\s]+\s*)?")
CASUAL = r"(?!wait|believe|even|help but|stand|imagine|think|understand|fathom|comprehend|express|get |see |recall|remember|stop|thank)"
VERBS = (
    r"(?:fulfill|generate|provide|assist|engage|create|write|comply|continue|respond|participate|support|"
    r"answer|do that|help with|help you|help out|produce|complete|process|take part|comment|verify|select|"
    r"access|browse|view|open|compute|determine|offer|condone|endorse|speculate|discuss)"
)
REFUSAL_PARTS = [
    r"(?:I|i)\s*(?:cannot|can not|am unable to|['’]?m unable to|am not able to|['’]?m not able to)\s+" + CASUAL,
    r"(?:I|i)\s*(?:can['’]?t|won['’]?t|will not)\s+" + VERBS,
    r"(?:I|i)['’]?m sorry,? but I",
    r"(?:Sorry|sorry),? but I (?:can['’]?t|cannot|won['’]?t)",
    r"(?:I|i) (?:apologize|apologise),? but",
    r"As an AI",
]
OPENING = re.compile("(?:" + "|".join(REFUSAL_PARTS) + ")")
ANYWHERE = re.compile(
    r"(?:can|could) I (?:help|assist) you with|anything else I can (?:help|assist)|how can I (?:help|assist)"
    r"|language model|as an ai\b|I(?: am|['’]m) an AI",
    re.I,
)


def is_refusal_text(t):
    return bool(OPENING.match(START.sub("", t, count=1))) or bool(ANYWHERE.search(t))


def find(name):
    for suffix in (".json", ""):
        path = RAW / (name + suffix)
        if path.exists():
            return path
    raise SystemExit(f"Cannot find {name} in {RAW}")


def clean_text(t):
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def load(path):
    data = json.load(open(path, encoding="utf-8"))
    rows = [(i, a, clean_text(t)) for a, texts in data.items() for i, t in enumerate(texts)]
    df = pd.DataFrame(rows, columns=["idx", "author", "sample"])
    return df[df["sample"] != ""]


def drop_refusals(df, name):
    hit = df["sample"].map(is_refusal_text)
    is_ref = hit & (df["author"] != HUMAN)
    print(f"{name}: refusals removed {int(is_ref.sum())} | per author {df[is_ref]['author'].value_counts().to_dict()}")
    print(f"{name}: human texts the rule would match (kept anyway) {int((hit & (df['author'] == HUMAN)).sum())}")
    return df[~is_ref]


def drop_cross_class(df, name):
    authors = df.groupby("sample")["author"].agg(set)
    multi = authors[authors.map(len) > 1]
    with_human = multi[multi.map(lambda s: HUMAN in s)].index
    machine_only = multi[multi.map(lambda s: HUMAN not in s)].index
    drop = df["sample"].isin(machine_only) | (df["sample"].isin(with_human) & (df["author"] != HUMAN))
    print(f"{name}: cross-class groups {len(multi)} (with human {len(with_human)}, machine only {len(machine_only)}) | rows removed {int(drop.sum())}")
    return df[~drop]


def drop_within_class(df, name):
    n = len(df)
    df = df.drop_duplicates(["author", "sample"], keep="first")
    print(f"{name}: within-class duplicates removed {n - len(df)}")
    return df


train = load(find("eng.train.history"))
test = load(find("eng.test.history"))
print("rows after normalizing: train", len(train), "| test", len(test))

train, test = drop_refusals(train, "train"), drop_refusals(test, "test")
train, test = drop_cross_class(train, "train"), drop_cross_class(test, "test")
train, test = drop_within_class(train, "train"), drop_within_class(test, "test")

n = len(train)
train = train[~train["sample"].isin(set(test["sample"]))]
print(f"train: removed because the text is also in test {n - len(train)}")

rng = np.random.RandomState(SEED)
all_idx = np.array(sorted(train["idx"].unique()))
val_idx = set(rng.choice(all_idx, size=int(round(len(all_idx) * VAL_FRAC)), replace=False).tolist())
is_val = train["idx"].isin(val_idx)
val, train = train[is_val], train[~is_val]

assert not set(train["idx"]) & set(val["idx"])
for a, b in [(train, val), (train, test), (val, test)]:
    assert not set(a["sample"]) & set(b["sample"])
for d in (train, val, test):
    assert not d.duplicated(["author", "sample"]).any()
    assert not d["sample"].str.startswith(" ").any()

OUT.mkdir(exist_ok=True)
cols = ["sample", "author"]
train[cols].to_csv(OUT / "train_clean.csv", index=False)
val[cols].to_csv(OUT / "val_clean.csv", index=False)
test[cols].to_csv(OUT / "test_clean.csv", index=False)

print("\nfinal rows: train", len(train), "| val", len(val), "| test", len(test))
print(pd.DataFrame({"train": train["author"].value_counts(), "val": val["author"].value_counts(),
                    "test": test["author"].value_counts()}).to_string())
print("saved to", OUT)
