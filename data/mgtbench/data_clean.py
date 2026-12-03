#!/usr/bin/env python3
"""
Prepare a balanced seven-class MGTBench QA dataset directly from CSV files.

Expected input directory:
    old_datasets/
        SQuAD1_LLMs.csv
        TruthfulQA_LLMs.csv
        NarrativeQA_LLMs.csv

Outputs:
    all_dataset.csv
    train.csv
    val.csv
    test.csv
    dataset_audit.json

Output columns: sample, author, domain, group_id

BloomZ is excluded. Duplicate/conflicting text handling and balancing are
performed independently as documented in the audit JSON. Splitting is
group-aware: every answer belonging to the same question/document group is
kept in exactly one split.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


SEED = 42
AI_COLUMNS = {
    "ChatGPT_answer": "ChatGPT",
    "ChatGLM_answer": "ChatGLM",
    "Dolly_answer": "Dolly",
    "ChatGPT-turbo_answer": "ChatGPT-turbo",
    "GPT4_answer": "GPT4",
    "StableLM_answer": "StableLM",
}
DATASET_FILES = {
    "SQuAD1": "SQuAD1_LLMs.csv",
    "TruthfulQA": "TruthfulQA_LLMs.csv",
    "NarrativeQA": "NarrativeQA_LLMs.csv",
}
OUTPUT_COLUMNS = ["sample", "author", "domain", "group_id"]
NARRATIVE_GROUP_COLUMNS = (
    "document_id",
    "documentId",
    "document id",
    "documentID",
)


def clean_text(value: Any) -> str | None:
    """Normalize whitespace and reject missing/empty answer values."""
    if value is None:
        return None
    if not isinstance(value, (list, dict)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    text = str(value).replace("\ufeff", "").replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text or text.casefold() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def normalized_text(text: str) -> str:
    """Normalization used for duplicate detection only, not model input."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def parse_squad_human(value: Any) -> str | None:
    """Extract the first non-empty answer from SQuAD's answers.text field."""
    if isinstance(value, dict):
        payload = value
    else:
        raw = clean_text(value)
        if raw is None:
            return None
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            try:
                payload = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return None

    texts = payload.get("text", []) if isinstance(payload, dict) else []
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, (list, tuple)):
        return None
    for item in texts:
        answer = clean_text(item)
        if answer:
            return answer
    return None


def parse_narrativeqa_human(value: Any) -> str | None:
    """Extract the first non-empty semicolon-separated NarrativeQA answer."""
    raw = clean_text(value)
    if raw is None:
        return None
    for part in raw.split(";"):
        answer = clean_text(part)
        if answer:
            return answer
    return None


def read_source_csv(input_dir: Path, filename: str) -> pd.DataFrame:
    """Read one source CSV directly from the input directory."""
    path = input_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Check --input-dir and make sure the original CSV files are present."
        )
    return pd.read_csv(path, low_memory=False, encoding="utf-8-sig")


def find_narrative_group_column(df: pd.DataFrame) -> str | None:
    """Use an explicit NarrativeQA document ID column when one is available."""
    lookup = {str(column).strip().casefold(): column for column in df.columns}
    for candidate in NARRATIVE_GROUP_COLUMNS:
        actual = lookup.get(candidate.casefold())
        if actual is not None:
            return actual
    return None


def extract_dataset(df: pd.DataFrame, tag: str) -> tuple[pd.DataFrame, str]:
    """Convert source rows into answer-only examples with shared group IDs."""
    required_ai = set(AI_COLUMNS)
    missing_ai = required_ai - set(df.columns)
    if missing_ai:
        raise ValueError(
            f"{tag}: missing expected AI answer columns: {sorted(missing_ai)}"
        )

    if tag == "SQuAD1":
        if "answers" not in df.columns:
            raise ValueError("SQuAD1: missing required `answers` column")
        human_getter = parse_squad_human
        group_column = None
    elif tag == "TruthfulQA":
        if "Best Answer" not in df.columns:
            raise ValueError("TruthfulQA: missing required `Best Answer` column")
        human_getter = clean_text
        group_column = None
    elif tag == "NarrativeQA":
        if "answers" not in df.columns:
            raise ValueError("NarrativeQA: missing required `answers` column")
        human_getter = parse_narrativeqa_human
        group_column = find_narrative_group_column(df)
    else:
        raise ValueError(f"Unsupported dataset tag: {tag}")

    records: list[dict[str, str]] = []
    for row_index, row in df.iterrows():
        if tag == "NarrativeQA" and group_column is not None:
            raw_group = clean_text(row.get(group_column))
            group_value = raw_group if raw_group else str(row_index)
        else:
            group_value = str(row_index)

        # Prefix the tag to avoid accidental cross-domain group collisions.
        group_id = f"{tag}:{group_value}"
        human_value = (
            row.get("Best Answer") if tag == "TruthfulQA" else row.get("answers")
        )
        human_answer = human_getter(human_value)
        if human_answer:
            records.append({
                "sample": human_answer,
                "author": "human",
                "domain": tag,
                "group_id": group_id,
            })

        for source_column, author in AI_COLUMNS.items():
            answer = clean_text(row.get(source_column))
            if answer:
                records.append({
                    "sample": answer,
                    "author": author,
                    "domain": tag,
                    "group_id": group_id,
                })

    group_policy = (
        f"document ID column `{group_column}`"
        if tag == "NarrativeQA" and group_column is not None
        else "source CSV row index"
    )
    return pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS), group_policy


def remove_conflicting_texts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove every normalized text that is assigned to more than one author."""
    work = df.copy()
    work["_norm"] = work["sample"].map(normalized_text)
    author_counts = work.groupby("_norm")["author"].nunique()
    conflicting = set(author_counts[author_counts > 1].index)
    before = len(work)
    work = work[~work["_norm"].isin(conflicting)].copy()
    return work.drop(columns="_norm"), before - len(work)


def deduplicate_within_domain(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep one same-author copy of each normalized text within each domain."""
    work = df.copy()
    work["_norm"] = work["sample"].map(normalized_text)
    before = len(work)
    work = work.drop_duplicates(
        subset=["domain", "author", "_norm"], keep="first"
    )
    return work.drop(columns="_norm"), before - len(work)


def balance_within_each_tag(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Downsample each author to the smallest author count within each domain."""
    parts: list[pd.DataFrame] = []
    targets: dict[str, int] = {}
    rng = random.Random(seed)

    for tag in sorted(df["domain"].unique()):
        domain = df[df["domain"] == tag]
        counts = domain["author"].value_counts()
        if counts.empty:
            continue
        target = int(counts.min())
        targets[tag] = target

        for author in sorted(domain["author"].unique()):
            subset = domain[domain["author"] == author]
            # Use a local seed per tag/author so results are reproducible.
            sample_seed = rng.randrange(0, 2**32)
            parts.append(subset.sample(n=target, random_state=sample_seed))

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS), targets

    result = pd.concat(parts, ignore_index=True)
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    return result[OUTPUT_COLUMNS], targets


def split_one_domain(
    domain: pd.DataFrame,
    seed: int,
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split one domain by group_id, never separating rows from the same group.

    Groups are assigned greedily toward 80/10/10 row-count targets. Exact
    ratios are not guaranteed because groups are indivisible.
    """
    groups = list(domain.groupby("group_id", sort=False))
    if len(groups) < 3:
        raise ValueError(
            f"Domain {domain['domain'].iloc[0]} has only {len(groups)} groups; "
            "at least 3 are required for non-empty train/val/test splits. "
            "Check the NarrativeQA document grouping column or source data."
        )

    rng = random.Random(seed)
    rng.shuffle(groups)
    # Largest groups first; random order above breaks ties reproducibly.
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    total_rows = len(domain)
    targets = [total_rows * ratio for ratio in ratios]
    assigned_rows = [0, 0, 0]
    assigned_parts: list[list[pd.DataFrame]] = [[], [], []]

    for group_number, (_, group_frame) in enumerate(groups):
        group_size = len(group_frame)

        # Ensure every split receives at least one whole group.
        empty_splits = [i for i, parts in enumerate(assigned_parts) if not parts]
        if empty_splits:
            chosen = max(empty_splits, key=lambda i: targets[i])
        else:
            # Choose the split with the largest relative remaining deficit.
            deficits = [
                (targets[i] - assigned_rows[i]) / max(targets[i], 1.0)
                for i in range(3)
            ]
            chosen = max(range(3), key=lambda i: deficits[i])

        assigned_parts[chosen].append(group_frame)
        assigned_rows[chosen] += group_size

    split_frames = [
        pd.concat(parts, ignore_index=True) if parts
        else pd.DataFrame(columns=OUTPUT_COLUMNS)
        for parts in assigned_parts
    ]
    return tuple(split_frames)  # type: ignore[return-value]


def make_splits(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create independent group-aware train/validation/test splits per tag."""
    split_parts: list[list[pd.DataFrame]] = [[], [], []]
    for offset, tag in enumerate(sorted(df["domain"].unique())):
        domain = df[df["domain"] == tag].copy()
        parts = split_one_domain(domain, seed + offset)
        for index, part in enumerate(parts):
            split_parts[index].append(part)

    combined = []
    for parts in split_parts:
        frame = pd.concat(parts, ignore_index=True)
        frame = frame.sample(frac=1, random_state=seed).reset_index(drop=True)
        combined.append(frame[OUTPUT_COLUMNS])
    return tuple(combined)  # type: ignore[return-value]


def count_table(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return JSON-serializable counts by tag and author."""
    if df.empty:
        return {}
    table = pd.crosstab(df["domain"], df["author"])
    return {
        str(tag): {str(author): int(count) for author, count in row.items()}
        for tag, row in table.iterrows()
    }


def group_counts(df: pd.DataFrame) -> dict[str, int]:
    """Return the number of distinct groups per domain."""
    if df.empty:
        return {}
    return {
        str(tag): int(part["group_id"].nunique())
        for tag, part in df.groupby("domain")
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare balanced MGTBench QA CSVs directly from a directory."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("old_datasets"),
        help="Directory containing the three original MGTBench CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("processed_dataset"),
        help="Directory in which prepared CSV files and audit JSON are saved.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[pd.DataFrame] = []
    group_policies: dict[str, str] = {}

    for tag, filename in DATASET_FILES.items():
        print(f"Reading {args.input_dir / filename} ...")
        source = read_source_csv(args.input_dir, filename)
        print(f"  Source rows: {len(source):,}")
        dataset, policy = extract_dataset(source, tag)
        extracted.append(dataset)
        group_policies[tag] = policy
        print(f"  Extracted answer rows: {len(dataset):,}")
        print(f"  Grouping: {policy}")

    data = pd.concat(extracted, ignore_index=True)
    if data.empty:
        raise ValueError("No usable answer rows were extracted from the source files.")

    print(f"\nRows after answer extraction: {len(data):,}")
    print("BloomZ is excluded by design.")
    data, conflict_removed = remove_conflicting_texts(data)
    print(f"Rows removed due to cross-author text conflicts: {conflict_removed:,}")
    data, duplicate_removed = deduplicate_within_domain(data)
    print(f"Rows removed as same-author duplicates within a domain: {duplicate_removed:,}")

    data, targets = balance_within_each_tag(data, args.seed)
    if data.empty:
        raise ValueError("Dataset became empty after duplicate handling/balancing.")

    # Validate that every domain has the same seven author labels after balancing.
    expected_authors = set(["human", *AI_COLUMNS.values()])
    for tag, part in data.groupby("domain"):
        actual = set(part["author"].unique())
        missing = expected_authors - actual
        if missing:
            raise ValueError(
                f"{tag} is missing author classes after extraction/cleaning: "
                f"{sorted(missing)}. Cannot create a seven-class balanced dataset."
            )

    train, val, test = make_splits(data, args.seed)

    # Verify group isolation across all three splits.
    train_groups = set(train["group_id"])
    val_groups = set(val["group_id"])
    test_groups = set(test["group_id"])
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("Group leakage detected: a group appears in multiple splits.")

    outputs = {
        "all_dataset.csv": data[OUTPUT_COLUMNS],
        "train.csv": train,
        "val.csv": val,
        "test.csv": test,
    }
    for filename, frame in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False, encoding="utf-8")
        print(f"Saved {path} ({len(frame):,} rows)")

    metadata = {
        "seed": args.seed,
        "input_directory": str(args.input_dir),
        "excluded_model": "BloomZ",
        "classes": sorted(data["author"].unique().tolist()),
        "domains": sorted(data["domain"].unique().tolist()),
        "columns": OUTPUT_COLUMNS,
        "human_answer_policy": {
            "SQuAD1": "first non-empty item in answers.text",
            "TruthfulQA": "Best Answer",
            "NarrativeQA": "first non-empty semicolon-separated answers item",
        },
        "grouping_policy": group_policies,
        "duplicate_policy": (
            "remove all normalized texts assigned to multiple authors globally; "
            "then deduplicate same-author text within each tag"
        ),
        "balancing_policy": (
            "downsample every author to the minimum author count independently "
            "within each tag before splitting"
        ),
        "per_tag_target_per_author_before_split": targets,
        "split_policy": (
            "group-aware split independently within each tag, targeting "
            "80% train / 10% validation / 10% test by row count; groups remain "
            "intact, so exact ratios and per-split class balance are not guaranteed"
        ),
        "row_counts": {name: int(len(frame)) for name, frame in outputs.items()},
        "class_counts_by_tag": {
            name: count_table(frame) for name, frame in outputs.items()
        },
        "group_counts_by_tag": {
            name: group_counts(frame) for name, frame in outputs.items()
        },
        "group_overlap_check": {
            "train_val": len(train_groups & val_groups),
            "train_test": len(train_groups & test_groups),
            "val_test": len(val_groups & test_groups),
        },
    }
    audit_path = args.output_dir / "dataset_audit.json"
    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    print(f"Saved {audit_path}")

    print("\nFinal rows by split and domain:")
    for name, frame in outputs.items():
        print(f"\n{name}")
        if frame.empty:
            print("  No rows")
        else:
            print(pd.crosstab(frame["domain"], frame["author"]).to_string())

    print("\nDone. Use the `domain` column to select domains for each experiment.")


if __name__ == "__main__":
    main()