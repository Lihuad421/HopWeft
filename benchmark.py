"""Rebuild the small ranker and measure pair recovery on HotpotQA distractor."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from hopweft import FEATURES, LOCAL, Passage, build

ROOT = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
    "1908d6afbbead072334abe2965f91bd2709910ab/distractor/"
)
SPLITS = {
    "train": (
        "train-00000-of-00002.parquet",
        "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    ),
    "dev": (
        "validation-00000-of-00001.parquet",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
}


def checked_file(cache, split):
    name, sha = SPLITS[split]
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / name
    path = file if file.exists() else file.with_suffix(".part")
    if not file.exists():
        print("Downloading", name, flush=True)
        with urlopen(ROOT + name, timeout=240) as src, path.open("wb") as out:
            while data := src.read(1024 * 1024):
                out.write(data)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {path}")
    if path != file:
        path.replace(file)
    return file


def examples(file, limit):
    import pyarrow.parquet as pq

    # No "answer" column, even in memory.
    fields = ["id", "question", "context", "supporting_facts", "type"]
    batches = pq.ParquetFile(file).iter_batches(batch_size=256, columns=fields)
    yield from islice((x for batch in batches for x in batch.to_pylist()), limit)


def featurize(row):
    ctx = row["context"]
    docs = [Passage(t, tuple(s)) for t, s in zip(ctx["title"], ctx["sentences"], strict=True)]
    grid = build(row["question"], docs)
    # Labels and question types are accessed only after building every row.
    gold = tuple(sorted(set(row["supporting_facts"]["title"])))
    pairs = [grid.titles(i) for i in range(len(grid.pairs))]
    if gold not in pairs:
        raise ValueError(f"Expected exactly two support titles in {row['id']}")
    target = pairs.index(gold)
    recovered = np.array([len(set(pair).intersection(gold)) for pair in pairs], dtype=np.uint8)
    return grid.rows, target, recovered, row["id"], row["type"]


def design(items):
    xs, y, recovered, keys, groups = zip(*items, strict=True)
    lengths = np.array([len(x) for x in xs])
    starts = np.cumsum(lengths) - lengths
    return (
        np.vstack(xs),
        starts,
        starts + y,
        np.concatenate(recovered),
        np.array(keys),
        np.array(groups),
    )


def objective(w, x, starts, labels, regularization=0.0005):
    """Listwise negative log-likelihood and its exact gradient for ragged groups."""
    counts = np.diff(np.append(starts, len(x)))
    logits = x @ w
    logits -= np.repeat(np.maximum.reduceat(logits, starts), counts)
    exp = np.exp(logits)
    denom = np.add.reduceat(exp, starts)
    loss = np.mean(np.log(denom) - logits[labels])
    residual = exp / np.repeat(denom, counts)
    residual[labels] -= 1.0
    grad = x.T @ residual / len(labels)
    return loss + 0.5 * regularization * (w @ w), grad + regularization * w


def fit(x, starts, labels):
    from scipy.optimize import minimize

    # Centering would add a query-constant term. Only rescale.
    scale = x.std(axis=0).clip(min=0.03)
    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        args=(x / scale, starts, labels),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "gtol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.round(result.x / scale, 7)


def choices(scores, starts):
    ends = list(starts[1:]) + [len(scores)]
    return starts + np.array([scores[i:j].argmax() for i, j in zip(starts, ends, strict=True)])


def paired_interval(diff, repetitions=2000):
    rng = np.random.default_rng(123)
    sample = np.array([rng.choice(diff, len(diff)).mean() for _ in range(repetitions)])
    return np.round(np.quantile(sample, [0.025, 0.975]), 6).tolist()


def evaluate(dev, local, binary, full):
    x, starts, labels, recovered, keys, groups = dev
    scores = {
        "BM25": x[:, 0],
        "text_only_refit": x[:, : len(LOCAL)] @ local,
        "simple_mention_refit": x[:, : len(LOCAL) + 1] @ binary,
        "HopWeft": x @ full,
    }
    results, hits = {}, {}
    for name, logits in scores.items():
        predictions = choices(logits, starts)
        correct = predictions == labels
        hits[name] = correct
        results[name] = {
            "exact": round(float(correct.mean()), 6),
            "both_found": int(correct.sum()),
            "doc_recall": round(float(recovered[predictions].mean() / 2), 6),
            "by_type": {
                str(t): {
                    "n": int(sum(groups == t)),
                    "exact": round(float(correct[groups == t].mean()), 6),
                }
                for t in sorted(set(groups))
            },
        }
    diff = hits["HopWeft"].astype(int) - hits["text_only_refit"].astype(int)
    results["paired_vs_refit"] = {
        "improved": int(sum(diff == 1)),
        "regressed": int(sum(diff == -1)),
        "delta": round(float(diff.mean()), 6),
        "bootstrap_95": paired_interval(diff),
        "example_win_ids": list(keys[diff == 1][:3]),
        "example_loss_ids": list(keys[diff == -1][:3]),
    }
    vs_binary = hits["HopWeft"].astype(int) - hits["simple_mention_refit"].astype(int)
    results["paired_vs_simple_mention"] = {
        "improved": int(sum(vs_binary == 1)),
        "regressed": int(sum(vs_binary == -1)),
        "delta": round(float(vs_binary.mean()), 6),
        "bootstrap_95": paired_interval(vs_binary),
    }
    return results


def run(cache, output, n_train, n_dev, workers):
    data = {}
    for split, limit in (("train", n_train), ("dev", n_dev)):
        records = examples(checked_file(cache, split), limit)
        print("Building", split, flush=True)
        if workers == 1:
            data[split] = design(map(featurize, records))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                data[split] = design(pool.map(featurize, records, chunksize=48))
    x, starts, y, _, train_ids, _ = data["train"]
    dev_ids = data["dev"][4]
    if set(train_ids).intersection(dev_ids):
        raise ValueError("Data contamination: shared IDs across splits")
    print("Fitting listwise models", flush=True)
    local = fit(x[:, : len(LOCAL)], starts, y)
    binary = fit(x[:, : len(LOCAL) + 1], starts, y)
    full = fit(x, starts, y)
    report = {
        "train": len(train_ids),
        "dev": len(dev_ids),
        "metrics": evaluate(data["dev"], local, binary, full),
        "features": FEATURES,
        "weights": full.tolist(),
        "ablation_weights": local.tolist(),
        "binary_weights": binary.tolist(),
    }
    payload = json.dumps(report, indent=2)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(".data"))
    cli.add_argument("--output", type=Path, default=Path("rerun.json"))
    cli.add_argument("--train", type=int, default=12000)
    cli.add_argument("--dev", type=int, default=None)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if any(k is not None and k < 1 for k in (args.train, args.dev, args.workers)):
        cli.error("Limits and worker count must be positive")
    run(args.cache, args.output, args.train, args.dev, args.workers)
