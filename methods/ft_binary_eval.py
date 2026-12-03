"""Transform to binary classification and evaluate from files."""

import argparse
from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import classification_report


def map_to_ai(row):
    return row if row == "human" else "ai"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("res_file", type=Path, help="File containing the raw results")
    parser.add_argument("gold_file", type=Path, help="Test file containing the ground truth")
    parser.add_argument("-c", "--column", default="author", help="Column name with ground truth")
    parser.add_argument("-t", "--tags", default=None, nargs="*", help="domains to test on")
    args = parser.parse_args()

    # FIXME: different for oliveira

    with args.res_file.open() as f:
        res = json.load(f)

    gold = pd.read_csv(args.gold_file)
    if args.tags is not None:
        gold = gold[gold["domain"].isin(args.tags)]
        gold.reset_index(inplace=True)
    gold = gold[args.column].map(map_to_ai)

    binary_res = {}
    for model, data in res.items():
        pred = [map_to_ai(el) for el in data["raw_results"]]
        print(model, ":\n", classification_report(gold, pred))
        binary_res[model] = classification_report(gold, pred, output_dict=True)

    with args.res_file.with_stem(args.res_file.stem + "_binary").open("w") as f:
        json.dump(binary_res, f)
