import argparse
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

FEATURES = {
    "log-likelihood": ["log_likelihood"],
    "rank": ["rank"],
    "log-rank": ["log_rank"],
    "entropy": ["entropy"],
    "gltr": ["gltr_top10", "gltr_top100", "gltr_top1000", "gltr_rest"],
    "combined": ["log_likelihood", "rank", "log_rank", "entropy",
                 "gltr_top10", "gltr_top100", "gltr_top1000", "gltr_rest"],
}

# Distribution statistics of the per-token scores (not only the mean).
STATS = ["mean", "std", "min", "max", "p10", "p25", "p50", "p75", "p90"]
for _name, _key in [("log-likelihood", "ll"), ("log-rank", "lr")]:
    # "-dist": all statistics of the per-token scores + text length (number of tokens)
    FEATURES[f"{_name}-dist"] = [f"{_key}_{s}" for s in STATS] + ["n_tokens"]


def dist_stats(x, key):
    """Mean, std, min, max and percentiles of a 1-D tensor of per-token scores."""
    q = torch.quantile(x, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90]))
    return {f"{key}_mean": x.mean().item(), f"{key}_std": x.std(unbiased=False).item(),
            f"{key}_min": x.min().item(), f"{key}_max": x.max().item(),
            f"{key}_p10": q[0].item(), f"{key}_p25": q[1].item(), f"{key}_p50": q[2].item(),
            f"{key}_p75": q[3].item(), f"{key}_p90": q[4].item()}


def load_split(path, strip, limit):
    """Read a JSON {label: [texts]} or a CSV (text,label / Sample,Author / sample,author) file."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame([{"text": t, "label": l} for l, ts in data.items() for t in ts])
    else:
        # The Oliveira CSVs are valid UTF-8 (latin-1 would break Portuguese characters).
        df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
        df = df.rename(columns={"Sample": "text", "Author": "label", "sample": "text", "author": "label"})
    df["label"] = df["label"].astype(str)
    if strip:
        df["text"] = df["text"].str.strip()
    if limit:
        df = df.groupby("label", sort=False).head(limit).reset_index(drop=True)
    return df[["text", "label"]]


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def extract_features(texts, tok, lm, device, batch_size, max_length):
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    win = max_length - 1
    chunks = []
    for i, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False).input_ids or [tok.eos_token_id]
        for s in range(0, len(ids), win):
            chunks.append((i, [bos] + ids[s:s + win]))
    chunks.sort(key=lambda c: len(c[1]))       # similar lengths per batch = faster

    stats = [{"lp": [], "r": [], "ent": []} for _ in texts]
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        n = max(len(c[1]) for c in batch)
        input_ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(batch), n), dtype=torch.long)
        for j, (_, ids) in enumerate(batch):
            input_ids[j, :len(ids)] = torch.tensor(ids)
            attn[j, :len(ids)] = 1
        input_ids, attn = input_ids.to(device), attn.to(device)

        logits = lm(input_ids=input_ids, attention_mask=attn).logits[:, :-1]
        target = input_ids[:, 1:]
        mask = attn[:, 1:].bool()
        # Save GPU memory: the vocabulary is large (~100k for mGPT), so the
        # full-vocabulary tensors are computed for one window at a time.
        tok_logp = torch.empty(target.shape, device=logits.device)
        rank = torch.empty(target.shape, dtype=torch.long, device=logits.device)
        entropy = torch.empty(target.shape, device=logits.device)
        for b in range(logits.shape[0]):
            logp = torch.log_softmax(logits[b].float(), dim=-1)
            tl = logp.gather(-1, target[b].unsqueeze(-1)).squeeze(-1)
            tok_logp[b] = tl
            rank[b] = (logp > tl.unsqueeze(-1)).sum(-1) + 1          # 1 = top prediction
            entropy[b] = -(logp.exp() * logp).sum(-1)                # entropy of the prediction
            del logp
        del logits

        for j, (i, _) in enumerate(batch):
            m = mask[j]
            stats[i]["lp"].append(tok_logp[j][m].cpu())
            stats[i]["r"].append(rank[j][m].float().cpu())
            stats[i]["ent"].append(entropy[j][m].cpu())

        done = min(start + batch_size, len(chunks))
        if (start // batch_size) % 50 == 0 or done == len(chunks):
            print(f"    {done}/{len(chunks)} windows", flush=True)

    feats = []
    for st in stats:
        lp, r, ent = torch.cat(st["lp"]), torch.cat(st["r"]), torch.cat(st["ent"])
        feats.append(dict(
            log_likelihood=lp.mean().item(),
            rank=r.mean().item(),
            log_rank=torch.log(r).mean().item(),
            entropy=ent.mean().item(),
            gltr_top10=(r <= 10).float().mean().item(),
            gltr_top100=((r > 10) & (r <= 100)).float().mean().item(),
            gltr_top1000=((r > 100) & (r <= 1000)).float().mean().item(),
            gltr_rest=(r > 1000).float().mean().item(),
            n_tokens=len(lp),
            n_windows=len(st["lp"]),
            **dist_stats(lp, "ll"),
            **dist_stats(torch.log(r), "lr"),
        ))
    return pd.DataFrame(feats)


def get_features(df, split, args, tok_lm_device):
    path = os.path.join(args.out_dir, f"features_{split}.csv")
    if os.path.exists(path):
        cached = pd.read_csv(path, keep_default_na=False, dtype={"label": str})
        if set(FEATURES[args.detector]).issubset(cached.columns):
            print(f"  using cached {path}")
            return cached, 0.0
        print(f"  cached {path} has no columns for '{args.detector}' (older version), recomputing")
    tok, lm, device = tok_lm_device()
    print(f"  extracting features for {split} ({len(df)} texts)...")
    t0 = time.time()
    feats = extract_features(df.text.tolist(), tok, lm, device,
                             args.batch_size, args.max_length)
    seconds = time.time() - t0
    feats.insert(0, "label", df.label.values)
    feats.to_csv(path, index=False)
    return feats, seconds


def evaluate(train, test, cols, binary, seed, classifier, balanced=False):
    y_tr, y_te = train.label.values, test.label.values
    if binary:
        y_tr = np.where(y_tr == "human", "human", "machine")
        y_te = np.where(y_te == "human", "human", "machine")
    if classifier == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                     class_weight="balanced" if balanced else None)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=5000, random_state=seed, class_weight="balanced" if balanced else None))
    clf.fit(train[cols].values, y_tr)
    pred = clf.predict(test[cols].values)
    return {
        "macro_f1": f1_score(y_te, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_te, pred, average="weighted", zero_division=0),
        "weighted_precision": precision_score(y_te, pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_te, pred, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y_te, pred),
        "n_predicted_classes": len(set(pred)),
    }, y_te, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train file (.json or .csv)")
    ap.add_argument("--test", required=True, help="test file (.json or .csv)")
    ap.add_argument("--name", default=None, help="dataset name for the output folder (default: from the file name)")
    ap.add_argument("--out_dir", default=None, help="default: results_statistical/<name>_<model>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--detector", required=True, choices=list(FEATURES),
                    help="the one detector to evaluate in this run")
    ap.add_argument("--balanced", action="store_true",
                    help="class_weight='balanced' (useful when classes are unequal, e.g. human vs machine)")
    ap.add_argument("--classifier", default="lr", choices=["lr", "rf"],
                    help="lr = Logistic Regression (default), rf = Random Forest")
    ap.add_argument("--model", default="ai-forever/mGPT",
                    help="scoring LM (default mGPT, as in MULTITuDE); e.g. gpt2-medium for English only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=2,
                    help="windows per batch (mGPT has a 100k vocabulary, so keep this small)")
    ap.add_argument("--max_length", type=int, default=1024,
                    help="window size in tokens (0 = the model's maximum); "
                         "longer texts are scored in several windows, nothing is cut")
    ap.add_argument("--limit", type=int, default=0, help="texts per class (0 = all)")
    ap.add_argument("--strip", action="store_true", help="strip whitespace from texts")
    ap.add_argument("--fp16", action="store_true",
                    help="load the scoring model in half precision (CUDA only): faster, less memory")
    args = ap.parse_args()
    if args.name is None:
        stem = os.path.splitext(os.path.basename(args.train))[0]
        args.name = re.sub(r"[._-]?[Tt]rain", "", stem).replace(".", "_").strip("_")
    if args.out_dir is None:
        run = f"{args.name}_{args.model.rstrip('/').split('/')[-1]}" + (f"_limit{args.limit}" if args.limit else "")
        args.out_dir = os.path.join("results_statistical", run)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    train_df = load_split(args.train, args.strip, args.limit)
    test_df = load_split(args.test, args.strip, args.limit)
    print(f"train={len(train_df)}  test={len(test_df)}  classes={train_df.label.nunique()}")

    loaded = {}

    def tok_lm_device():
        if not loaded:
            device = pick_device(args.device)
            print(f"  loading {args.model} on {device}...")
            tok = AutoTokenizer.from_pretrained(args.model)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dtype = torch.float16 if (args.fp16 and device == "cuda") else torch.float32
            lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
            if not args.max_length:
                args.max_length = getattr(lm.config, "n_positions", None) or \
                    getattr(lm.config, "max_position_embeddings", None) or 1024
            print(f"  max_length = {args.max_length} tokens")
            loaded.update(tok=tok, lm=lm, device=device)
        return loaded["tok"], loaded["lm"], loaded["device"]

    train_f, t_train = get_features(train_df, "train", args, tok_lm_device)
    test_f, t_test = get_features(test_df, "test", args, tok_lm_device)

    windows = {}
    if "n_windows" in train_f:
        windows = {sp: round(float((f.n_windows > 1).mean()), 4) for sp, f in [("train", train_f), ("test", test_f)]}
        print(f"  share of texts longer than one window (scored in several windows): {windows}")

    tag = args.classifier + ("_balanced" if args.balanced else "")
    labels = sorted(train_f.label.unique())
    tasks = [(f"{len(labels)}-class", False)]
    if "human" in labels:
        tasks.append(("human vs machine", True))
    results = []
    for method in [args.detector]:
        cols = FEATURES[method]
        for task, binary in tasks:
            t0 = time.time()
            scores, y_te, pred = evaluate(train_f, test_f, cols, binary, args.seed, args.classifier, args.balanced)
            results.append({"method": method, "classifier": args.classifier, "task": task, **scores,
                            "classifier_seconds": round(time.time() - t0, 2)})
            if not binary:
                cm = confusion_matrix(y_te, pred, labels=labels)
                pd.DataFrame(cm, index=labels, columns=labels).to_csv(
                    os.path.join(args.out_dir, f"confusion_{method}_{tag}.csv"))

    res = pd.DataFrame(results)
    res_path = os.path.join(args.out_dir, f"results_{args.detector}_{tag}.csv")
    res.to_csv(res_path, index=False)

    info = dict(balanced=args.balanced, fp16=args.fp16, multi_window_share=windows, detector=args.detector, classifier=args.classifier, dataset=args.name, train_file=args.train, test_file=args.test, seed=args.seed, model=args.model, device=loaded.get("device", "cached"),
                strip=args.strip, limit=args.limit, max_length=args.max_length,
                batch_size=args.batch_size, train_size=len(train_f), test_size=len(test_f),
                feature_seconds_train=round(t_train, 1), feature_seconds_test=round(t_test, 1))
    with open(os.path.join(args.out_dir, f"run_info_{args.detector}_{tag}.json"), "w") as f:
        json.dump(info, f, indent=2)

    print("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nfeature extraction: train {t_train:.0f}s, test {t_test:.0f}s on {info['device']}")
    print(f"results saved in {args.out_dir}/")
    print(f"Note: chance level for {len(labels)} balanced classes is accuracy ~{1/len(labels):.3f}.")


if __name__ == "__main__":
    main()
