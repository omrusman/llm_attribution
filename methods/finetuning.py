"""Finetuning code from the paper
MULTITuDE: Large-Scale Multilingual Machine-Generated Text Detection Benchmark

GitHub: https://github.com/kinit-sk/mgt-detection-benchmark

Adapted.
"""

from argparse import ArgumentParser
import os
# import nvidia_smi
import shutil
import sys
import time
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from transformers import AutoTokenizer, AutoModelForSequenceClassification, \
    TrainingArguments, Trainer, EarlyStoppingCallback
from transformers.optimization import Adafactor, AdafactorSchedule

# setup random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()

# configurations
METRIC_FOR_BEST_MODEL = 'MacroF1'


def tokenize_texts(examples):
    return tokenizer(examples["sample"], truncation=True, max_length=512)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {"ACC": accuracy_score(labels, predictions),
            "MacroF1": f1_score(labels, predictions, average='macro'),
            "MAE": mean_absolute_error(labels, predictions)}


class MyAdafactorSchedule(AdafactorSchedule):
    def get_lr(self):
        opt = self.optimizer
        if "step" in opt.state[opt.param_groups[0]["params"][0]]:
            lrs = [opt._get_lr(group, opt.state[p]) for group in
                   opt.param_groups for p in group["params"]]
        else:
            lrs = [
                args.learning_rate]  # just to prevent error in some models (
            # mdeberta), return fixed value according to set TrainingArguments
        return lrs  # [lrs]

def extract_domains(data: Dataset, domains: list[str]):
    data = data.to_pandas()
    data = data[data["domain"].isin(domains)]
    return Dataset.from_pandas(data)


if __name__ == "__main__":
    # TODO: clean this + document usages in README
    parser = ArgumentParser()
    parser.add_argument("model", help="language model to use")
    parser.add_argument("trainset", help="train dataset")
    parser.add_argument("--valset", help="validation dataset",
                        default=None)
    parser.add_argument("--datapath", default="data/")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default="2e-4")
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--save", default="finetuned_models/",
                        help="where to save finetuned models")
    parser.add_argument("--res_file", type=Path, default="results/res.json",
                        help="where to save model configuration and later raw results")
    parser.add_argument("--cache", default="cache/",
                        help="huggingface cache folder")
    parser.add_argument("--tags", default=None,
                         nargs="*", help="domains from Ghostbuster to train on")
    parser.add_argument("--column", default="author", 
                        help="target label column name")
    args = parser.parse_args()
    print(args.tags)

    os.environ['HF_HOME'] = args.cache

    model_name = args.model.split('/')[-1]
    train_name = args.trainset.split("/")[-1].split(".")[0]
    output_model = f'{args.save}{model_name}-finetuned-{train_name}'
    balance = False
    if balance:
        output_model = (f'{args.dave}{model_name}-finetuned-'
                        f'{train_name}-balanced')

    trainset = args.datapath + args.trainset
    train = Dataset.from_csv(trainset)
    if args.tags is not None:
        train = extract_domains(train, args.tags)

    # get labels
    label_names = train.unique(args.column)
    num_labels = len(label_names)
    id2label = {idx: label for idx, label in enumerate(label_names)}
    label2id = {v: k for k, v in id2label.items()}

    def map_labels(example):
        label_name = example[args.column]
        return {"label": label2id[label_name]}

    # prepare data
    train = train.map(lambda ex: {"label": label2id[ex[args.column]]})

    if args.valset:
        valset = args.datapath + args.valset
        valid = Dataset.from_csv(valset).map(map_labels)
        if args.tags is not None:
            valid = extract_domains(valid, args.tags)
    else:
        train = train.train_test_split(0.2)  # TODO
        valid = train["test"]
        train = train["train"]

    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    tokenized_train = train.map(tokenize_texts, batched=True)
    tokenized_valid = valid.map(tokenize_texts, batched=True)

    # load model
    start = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, cache_dir=args.cache, num_labels=num_labels,
        label2id=label2id, id2label=id2label, ignore_mismatched_sizes=True)
    model.resize_token_embeddings(len(tokenizer))

    try:
        model.config.pad_token_id = tokenizer.get_vocab()[tokenizer.pad_token]
    except:
        print("Warning: Exception occurred while setting pad_token_id")

    end = time.time()
    print(f'{model_name} loading took {(end - start) / 60} min')
    print(
        f'{model_name} memory footprint {model.get_memory_footprint() / 1024 /
                                         1024 / 1024}')


    logging_steps = len(tokenized_train) // (args.batch_size * args.num_train_epochs)
    # eval around each 2000
    logging_steps = round(2000 / (args.batch_size * args.gradient_accumulation_steps))
    # samples

    if "small" in model_name:
        # logging_steps //= 3
        logging_steps *= 5
        # learning_rate=2e-8
        METRIC_FOR_BEST_MODEL = 'ACC'

    # == "mdeberta" not in model_name (but this might be more readable)
    use_fp16 = True if "mdeberta" not in model_name else False

    train_args = TrainingArguments(
        output_dir=output_model,
        eval_strategy="epoch",
        logging_steps=logging_steps,  # 50,
        save_strategy="epoch", #"steps",
        save_steps=logging_steps,  # 50,
        save_total_limit=5,
        load_best_model_at_end=True,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        num_train_epochs=args.num_train_epochs,
        weight_decay=0.01,
        push_to_hub=False,
        report_to="none",
        metric_for_best_model=METRIC_FOR_BEST_MODEL,
        fp16=use_fp16  # mdeberta not working with fp16
    )

    optimizer = Adafactor(model.parameters(), scale_parameter=True,
                          relative_step=True, warmup_init=True, lr=None)

    lr_scheduler = MyAdafactorSchedule(optimizer)
    trainer = Trainer(
        model,
        train_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        optimizers=(optimizer, None)  # lr_scheduler)
    )

    start = time.time()
    trainer.train()
    end = time.time()
    print(f'{model_name} memory footprint '
          f'{model.get_memory_footprint() / 1024 / 1024 / 1024}')
    print(f'{model_name} fine-tuning took {(end - start) / 60} min')

    start = time.time()
    shutil.rmtree(output_model, ignore_errors=True)
    trainer.save_model()
    end = time.time()
    print(f'{output_model} saving took {(end - start) / 60} min')

    print(f"Configuration was:\nLearning rate {args.learning_rate}\n"
          f"Epochs {args.num_train_epochs}\n"
          f"Gradient accumulation steps {args.gradient_accumulation_steps}\n"
          f"Batch size {args.batch_size}")


    if not args.res_file.parent.exists():
        args.res_file.parent.mkdir(parents=True)
    if not args.res_file.exists():
        args.res_file.touch()

    with args.res_file.open(mode='r') as f:
        try:
            results = json.load(f)
        except Exception as e:
            print(e)
            results = {}

    config = {"learning rate": args.learning_rate,
              "epochs": args.num_train_epochs,
              "gradient accumulation steps": args.gradient_accumulation_steps,
              "batch size": args.batch_size}
    results[args.model] = {"model_name": args.model,
                           "config": config,
                           "raw_results": None}
    with args.res_file.open(mode="w") as f:
        json.dump(results, f)

