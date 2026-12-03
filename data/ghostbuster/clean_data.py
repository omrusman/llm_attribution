import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parent
RAW_BASE_DIR = ROOT / "raw"
RAW_DATA_DIR = RAW_BASE_DIR / "ghostbuster-data-master"
CLEANED_DIR = ROOT / "cleaned"

REPO_ZIP_URL = "https://github.com/vivek3141/ghostbuster-data/archive/refs/heads/master.zip"

DOMAINS = ["essay", "wp", "reuter"]
AUTHORS = ["human", "gpt", "claude"]
COLUMNS = ["sample", "author", "domain", "pair_id"]
OUTPUT_COLUMNS = ["sample", "author", "domain"]
EXCLUDED = {"logprobs", "logprobs_babbage", "headlines", "prompts"}
CLAUDE_PER_DOMAIN = 200


def is_raw_data_available() -> bool:
    return RAW_DATA_DIR.is_dir() and all(
        (RAW_DATA_DIR / domain).is_dir() for domain in DOMAINS
    )


def download_and_extract_data() -> None:
    RAW_BASE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_BASE_DIR / "ghostbuster-data-master.zip"

    print(f"Downloading dataset from {REPO_ZIP_URL}...")
    urllib.request.urlretrieve(REPO_ZIP_URL, zip_path)

    print(f"Extracting archive into {RAW_BASE_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_BASE_DIR)

    zip_path.unlink(missing_ok=True)
    print("Download and extraction complete.\n")


def ensure_raw_data() -> None:
    if is_raw_data_available():
        return

    print(f"Raw dataset not found at: {RAW_DATA_DIR}")
    choice = input("Would you like to download it from GitHub now? [y/N]: ").strip().lower()

    if choice in {"y", "yes"}:
        try:
            download_and_extract_data()
        except Exception as exc:
            print(f"\nFailed to download dataset: {exc}", file=sys.stderr)
            sys.exit(1)

        if not is_raw_data_available():
            print(
                f"\nExtraction finished, but expected folders {DOMAINS} were not found in {RAW_DATA_DIR}.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        print(
            "\nDataset download skipped. Please place 'ghostbuster-data-master' inside:\n"
            f"  {RAW_BASE_DIR}"
        )
        sys.exit(0)


def read_documents(domain, author):
    folder = RAW_DATA_DIR / domain / author

    if domain == "reuter":
        files = [
            (f"reuter_{writer.name}_{file.stem}", file)
            for writer in sorted(folder.iterdir(), key=lambda p: p.name)
            if writer.is_dir() and writer.name not in EXCLUDED
            for file in sorted(writer.glob("*.txt"), key=lambda p: p.name)
        ]
    else:
        files = [
            (f"{domain}_{file.stem}", file)
            for file in sorted(folder.glob("*.txt"), key=lambda p: p.name)
        ]

    records = []

    for pair_id, file in files:
        source = file.read_text(encoding="utf-8").strip()

        if not source:
            continue

        records.append({
            "sample": source,
            "author": author,
            "domain": domain,
            "pair_id": pair_id
        })

    return pd.DataFrame(records, columns=COLUMNS)


def split_sizes(n):
    n_test = math.floor(0.20 * n + 0.5)
    n_val = math.floor(0.10 * (n - n_test) + 0.5)
    return n_test, n_val


def split_paired(human, gpt):
    ids = sorted(set(human["pair_id"]) & set(gpt["pair_id"]))
    n_test, n_val = split_sizes(len(ids))

    train_val_ids, test_ids = train_test_split(
        ids, test_size=n_test, random_state=SEED
    )
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=n_val, random_state=SEED
    )

    both = pd.concat([human, gpt])

    return [
        both[both["pair_id"].isin(split_ids)]
        for split_ids in (train_ids, val_ids, test_ids)
    ]


def split_reuters(df):
    df = df.reset_index(drop=True)
    writers = df["pair_id"].str.rsplit("_", n=1).str[0].to_numpy()
    idx = np.arange(len(df))
    n_test, n_val = split_sizes(len(df))

    train_val_idx, test_idx = train_test_split(
        idx, test_size=n_test, stratify=writers, random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=n_val,
        stratify=writers[train_val_idx],
        random_state=SEED
    )

    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]


def shuffle(df):
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    ensure_raw_data()
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {}

    for domain in DOMAINS:
        for author in AUTHORS:
            datasets[(domain, author)] = read_documents(domain, author)

    train_parts = []
    val_parts = []
    test_parts = []

    for domain in DOMAINS:
        human = datasets[(domain, "human")]
        gpt = datasets[(domain, "gpt")]

        if domain == "reuter":
            train_val_test = [split_reuters(human), split_reuters(gpt)]
        else:
            train_val_test = [split_paired(human, gpt)]

        for train, val, test in train_val_test:
            train_parts.append(train)
            val_parts.append(val)
            test_parts.append(test)

    train_df = shuffle(pd.concat(train_parts))
    val_df = shuffle(pd.concat(val_parts))
    test_df = shuffle(pd.concat(test_parts))

    claude_parts = []

    for domain in DOMAINS:
        human_test = test_df[
            (test_df["domain"] == domain) &
            (test_df["author"] == "human")
        ]
        claude = datasets[(domain, "claude")]

        n = min(CLAUDE_PER_DOMAIN, len(human_test), len(claude))

        claude_parts.extend([
            human_test.sample(n=n, random_state=SEED),
            claude.sample(n=n, random_state=SEED)
        ])

    claude_test_df = shuffle(pd.concat(claude_parts))

    outputs = {
        "train.csv": train_df,
        "val.csv": val_df,
        "test.csv": test_df,
        "claude_test.csv": claude_test_df
    }

    for name, df in outputs.items():
        df.to_csv(
            CLEANED_DIR / name,
            columns=OUTPUT_COLUMNS,
            index=False,
            encoding="utf-8",
            lineterminator="\n"
        )

    print("\nPREPROCESSING COMPLETED")
    print("-" * 40)

    for name, df in outputs.items():
        print(f"\n{name}: {len(df)} records")
        print(df["author"].value_counts().to_string())
        print(df.groupby(["domain", "author"]).size().to_string())

    print("\nFiles saved in:", CLEANED_DIR)


if __name__ == "__main__":
    main()