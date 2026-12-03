"""Evaluation code from the paper
MULTITuDE: Large-Scale Multilingual Machine-Generated Text Detection Benchmark

GitHub: https://github.com/kinit-sk/mgt-detection-benchmark

Adapted.
"""

import os
# import nvidia_smi
import time
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from tqdm import tqdm
from transformers import pipeline

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()


def report_gpu():
    pass
    # nvidia_smi.nvmlInit()
    # handle = nvidia_smi.nvmlDeviceGetHandleByIndex(0)
    # info = nvidia_smi.nvmlDeviceGetMemoryInfo(handle)
    # print("GPU [GB]:", f'{info.used / 1024 / 1024 / 1024:.2f}', "/",
    #       f'{info.total / 1024 / 1024 / 1024:.1f}')
    # nvidia_smi.nvmlShutdown()
    # print('RAM [GB]:', f'{psutil.virtual_memory()[3] / 1024 / 1024 /
    # 1024:.2f}',
    #       "/", f'{psutil.virtual_memory()[0] / 1024 / 1024 / 1024:.1f}')


def predict(df):
    preds = ['unknown'] * len(df)
    scores = [0] * len(df)
    for index, row in tqdm(df.iterrows(), total=len(df)):
        tokenizer_kwargs = {'truncation': True, 'max_length': 512}
        pred = classifier(row['sample'], **tokenizer_kwargs)
        preds[index] = pred[0]['label']
        scores[index] = pred[0]['score']
    return preds, scores


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("model", help="language model to use")
    parser.add_argument("testset", help="test dataset")
    parser.add_argument("--trainset", default=None,
                        help="train dataset to build model name - if None, you"
                             "need to provide the full model name")
    parser.add_argument("--datapath", default="data/")
    parser.add_argument("--source", default="finetuned_models/",
                        help="where finetuned models are saved")
    parser.add_argument("--cache", default="cache/",
                        help="huggingface cache folder")
    parser.add_argument("--res_file", type=Path,
                        default="results/res.json",
                        help="where to save raw results")
    parser.add_argument("--tags", default=None,
                        nargs="*", help="domains from Ghostbuster to test on")
    parser.add_argument("--column", default="author", 
                        help="target label column name")
    args = parser.parse_args()

    os.environ['HF_HOME'] = args.cache

    if args.trainset is None:
        output_model = args.source + args.model
    else:
        model_name = args.model.split("/")[-1]
        train_name = args.trainset.split("/")[-1].split(".")[0]
        output_model = f'{args.source}{model_name}-finetuned-{train_name}'
    balance = False
    if balance:
        output_model += "-balanced"

    testset = args.datapath + args.testset

    print(output_model)

    start = time.time()
    classifier = pipeline("text-classification", model=output_model,
                          device=device,
                          torch_dtype=torch.float16)
    end = time.time()
    print(
        f"{output_model.split('/')[-1]} loading took {(end - start) / 60} min")
    print(
        f"{output_model.split('/')[-1]} memory footprint "
        f"{classifier.model.get_memory_footprint() / 1024 / 1024 / 1024} GB")
    report_gpu()

    test = pd.read_csv(testset)
    if args.tags is not None:
        test = test[test["domain"].isin(args.tags)]
        test.reset_index(inplace=True)

    start = time.time()
    preds = predict(test)
    test['predictions'] = preds[0]
    print(test["predictions"])
    test['prediction_probs'] = preds[1]
    end = time.time()
    print(
        f"{output_model.split('/')[-1]} testing took {(end - start) / 60} min")
    print(
        f"{output_model.split('/')[-1]} memory footprint "
        f"{classifier.model.get_memory_footprint() / 1024 / 1024 / 1024} GB")
    report_gpu()

    save_path = Path(
        ".") / (f"results/{args.datapath.split('/')[-1]}/finetuned/"
                f"{output_model.split('/')[-1]}.csv.gz")
    if not save_path.parent.exists():
        save_path.parent.mkdir(parents=True)

    test.to_csv(save_path, compression='gzip', index=False)
    print(classification_report(test[args.column], test['predictions'], digits=4))

    if args.res_file:
        with args.res_file.open(mode='r') as f:
            results = json.load(f)

        results[args.model.split('-finetuned')[0]]["raw_results"] = preds[0]
        results[args.model.split('-finetuned')[0]]["report"] = classification_report(test[args.column], test['predictions'], digits=4, output_dict=True)
        with args.res_file.open(mode='w') as f:
            json.dump(results, f)

