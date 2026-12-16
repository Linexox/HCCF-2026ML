#!/usr/bin/env python3
"""Summarize ReChorus logs or report sampled ranking metrics by training degree."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL_CLASSES = ("BPRMF", "LightGCN", "DirectAU", "HCCF", "SemHCCF")
MODEL_TOKEN = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(MODEL_CLASSES) + r")(?![A-Za-z0-9])", re.I)
MODEL_ARG = re.compile(r"\bmodel_name\s*(?:=|\|)\s*['\"]?([\w.]+)", re.I)
DATASET_ARG = re.compile(r"\bdataset\s*\|\s*([^\s|]+)", re.I)
BEST = re.compile(r"\bBest\s+Iter(?:\s*\(dev\))?\s*[:=]\s*(\d+)(?:.*?\bdev\s*=\s*\(([^)]*)\))?", re.I)
TEST = re.compile(r"\bTest After Training\s*:\s*\(([^)]*)\)", re.I)
METRIC = re.compile(r"([A-Za-z]+@\d+)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
SUMMARY_METRICS = [f"{metric}@{k}" for k in (5, 10, 20) for metric in ("HR", "NDCG")]


@dataclass
class Run:
    dataset: str
    model: str
    name: str
    best_epoch: int | None
    dev: dict
    test: dict


def number(value, signed=False):
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def markdown_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"

    print(line(headers))
    print(line(["---"] * len(headers)))
    for row in rows:
        print(line(row))
    print()


def filename_fields(stem, datasets):
    match = MODEL_TOKEN.search(stem)
    parts = stem.split("__")
    if len(parts) > 1 and MODEL_TOKEN.fullmatch(parts[0]):
        return parts[1], parts[0]
    if len(parts) > 1 and MODEL_TOKEN.fullmatch(parts[1]):
        return parts[0], parts[1]
    for dataset in datasets:
        location = re.search(r"(?<![^_-])" + re.escape(dataset) + r"(?=$|[_-])", stem)
        if location:
            match = MODEL_TOKEN.search(stem[:location.start()] + "_" + stem[location.end():])
            return dataset, match[0] if match else ""
    if match:
        prefix = stem[:match.start()].rstrip("_-. ")
        suffix = stem[match.end():].lstrip("_-. ")
        return prefix or suffix or "Unknown dataset", match[0]
    if len(parts) > 1:
        if len(parts) > 2 and parts[2].isdecimal():
            return parts[1], parts[0]
        return parts[0], ""
    return re.split(r"[_-]", stem, maxsplit=1)[0], ""


def parse_metrics(text):
    return {key.upper(): float(value) for key, value in METRIC.findall(text or "")}


def read_log(path, datasets):
    default_dataset, filename_model = filename_fields(path.stem, datasets)
    dataset, model = default_dataset, filename_model
    epoch, dev = None, {}
    runs = []
    with path.open(encoding="utf-8", errors="replace") as logfile:
        for line in logfile:
            if "BEGIN:" in line:
                dataset, epoch, dev = default_dataset, None, {}
            if match := MODEL_ARG.search(line):
                model = match[1]
            if match := DATASET_ARG.search(line):
                dataset = match[1]
            if match := BEST.search(line):
                epoch, dev = int(match[1]), parse_metrics(match[2])
            if match := TEST.search(line):
                metrics = parse_metrics(match[1])
                if metrics:
                    name = path.stem if not model or model.lower() == filename_model.lower() else f"{model} / {path.stem}"
                    runs.append(Run(dataset, model, name, epoch, dev, metrics))
                epoch, dev = None, {}
    if len(runs) > 1:
        for i, run in enumerate(runs, 1):
            run.name += f" #{i}"
    return runs


def summary(args):
    paths = set()
    for directory in args.log_dirs:
        if not directory.is_dir():
            raise ValueError(f"Not a log directory: {directory}")
        paths.update(path.resolve() for path in directory.rglob("*.log") if path.is_file())
    datasets = sorted((path.name for path in (ROOT / "data").glob("*/")), key=lambda key: (-len(key), key))
    groups = defaultdict(list)
    for path in sorted(paths):
        runs = read_log(path, datasets)
        if not runs:
            print(f"Skipping {path}: no completed test results", file=sys.stderr)
        for run in runs:
            groups[run.dataset].append(run)
    if not groups:
        print("No completed test runs found.")
        return

    for dataset, runs in sorted(groups.items()):
        print(f"## {dataset}\n")
        baselines = [run.test["NDCG@10"] for run in runs if run.model.lower() == "hccf" and "NDCG@10" in run.test]
        baselines = [value for value in baselines if math.isfinite(value)]
        baseline = fmean(baselines) if baselines else None
        headers = ["Model/Run", "Best Epoch", *SUMMARY_METRICS]
        if baseline is not None:
            headers.append("Delta NDCG@10 vs HCCF")
        rows = []
        for run in sorted(runs, key=lambda run: (run.model.lower() != "hccf", run.name.lower())):
            row = [run.name, run.best_epoch if run.best_epoch is not None else "—"]
            row.extend(number(run.test.get(metric)) for metric in SUMMARY_METRICS)
            if baseline is not None:
                ndcg = run.test.get("NDCG@10")
                row.append(number(ndcg - baseline if ndcg is not None else None, signed=True))
            rows.append(row)
        markdown_table(headers, rows)
        if len(baselines) > 1:
            print(f"HCCF baseline: mean NDCG@10 of {len(baselines)} runs ({baseline:.4f}).\n")


def model_spec(value):
    fields = value.split(":", 2)
    if len(fields) != 3 or not all(fields) or fields[1] not in MODEL_CLASSES:
        raise argparse.ArgumentTypeError(f"expected NAME:MODEL_CLASS:CKPT_PATH; supported: {', '.join(MODEL_CLASSES)}")
    return tuple(fields)


def json_object(value):
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return result


def degree_bins(value):
    try:
        bins = tuple(int(edge) for edge in value.split(","))
    except ValueError:
        bins = ()
    if not bins or bins[0] < 1 or any(left >= right for left, right in zip(bins, bins[1:])):
        raise argparse.ArgumentTypeError("expected strictly increasing positive cutoffs, e.g. 5,10,20")
    return bins


def model_configurations(specs, extra, runner_type):
    if len({name for name, _, _ in specs}) != len(specs):
        raise ValueError("Each --models entry needs a unique run name")
    parsers, classes, accepted = {}, {}, {}
    for _, model_class, _ in specs:
        if model_class not in parsers:
            cls = getattr(import_module(f"models.general.{model_class}"), model_class)
            parser = cls.parse_model_args(runner_type.parse_runner_args(argparse.ArgumentParser(add_help=False)))
            parser.set_defaults(buffer=0, num_workers=0)
            parsers[model_class], classes[model_class] = parser, cls
            accepted[model_class] = set(vars(parser.parse_args([]))) - {"model_path"}

    shared = {key: value for key, value in extra.items() if not isinstance(value, dict)}
    sections = extra.keys() - shared.keys()
    unknown = (shared.keys() - set().union(*accepted.values())) | (sections - {key for name, cls, _ in specs for key in (name, cls)})
    if unknown:
        raise ValueError(f"Unknown --extra_args_json keys: {', '.join(sorted(unknown))}")
    for name, model_class, checkpoint in specs:
        supported = accepted[model_class]
        overrides = {key: value for key, value in shared.items() if key in supported}
        for key in (model_class, name):
            if key in sections:
                overrides.update(extra[key])
        if overrides.keys() - supported:
            raise ValueError(f"{name}: unsupported settings: {', '.join(sorted(overrides.keys() - supported))}")
        cli = [f"--{key}={int(value) if isinstance(value, bool) else value}" for key, value in overrides.items()]
        config = parsers[model_class].parse_args(cli)
        if config.test_all != 0:
            raise ValueError(f"{name}: sparsity requires sampled evaluation (test_all=0)")
        if config.eval_batch_size < 1 or config.num_workers < 0:
            raise ValueError(f"{name}: eval_batch_size must be positive and num_workers nonnegative")
        yield name, classes[model_class], checkpoint, config


def cpu_lightgcn():
    from torch import nn
    from models.general.LightGCN import LGCNEncoder, LightGCN

    # Reuse the checkpoint layout and propagation; upstream's encoder constructor calls .cuda().
    class CPUEncoder(LGCNEncoder):
        def __init__(self, model):
            nn.Module.__init__(self)
            self.user_count, self.item_count = model.user_num, model.item_num
            self.emb_size = model.emb_size
            self.layers = [self.emb_size] * model.n_layers
            self.embedding_dict = self._init_model()
            self.sparse_norm_adj = self._convert_sp_mat_to_sp_tensor(model.norm_adj)

    class CPULightGCN(LightGCN):
        def _base_define_params(self):
            self.encoder = CPUEncoder(self)

    return CPULightGCN


def user_cohorts(degrees, distinct_user_degrees, bins):
    import numpy as np

    positive = distinct_user_degrees[distinct_user_degrees > 0]
    fallback = positive.size > 0 and np.unique(np.searchsorted(bins, positive)).size != len(bins) + 1
    if fallback:
        fractions = np.arange(1, len(bins) + 1) / (len(bins) + 1)
        edges = np.quantile(positive, fractions, method="inverted_cdf")
        bins = np.unique(edges[edges < positive.max()]).tolist()
    cohorts = [("0", degrees == 0)] if (degrees == 0).any() else []
    if positive.size > 0:
        lower = 0
        for upper in bins:
            cohorts.append((f"{lower + 1}–{upper}", (degrees > lower) & (degrees <= upper)))
            lower = upper
        cohorts.append((f">{lower}" if lower else "1+", degrees > lower))
    return cohorts, fallback


def item_cohorts(degrees, distinct_item_degrees):
    import numpy as np

    warm_degrees = distinct_item_degrees[distinct_item_degrees > 0]
    cohorts = [("Cold (0)", degrees == 0)]
    if warm_degrees.size:
        cutoff = int(np.quantile(warm_degrees, 0.5, method="inverted_cdf"))
        label = f"1–{cutoff}" if cutoff > 1 else "1"
        cohorts.extend([(f"Tail ({label})", (degrees > 0) & (degrees <= cutoff)), (f"Popular (>{cutoff})", degrees > cutoff)])
    return cohorts


def cohort_rows(name, cohorts, hit, gain):
    for label, mask in cohorts:
        count = int(mask.sum())
        yield name, label, count, number(hit.mean(where=mask) if count else None), number(gain.mean(where=mask) if count else None)


def sparsity(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner

    configs = list(model_configurations(args.models, args.extra_args_json, BaseRunner))
    data_args = BaseReader.parse_data_args(argparse.ArgumentParser(add_help=False)).parse_args(
        ["--dataset", args.dataset, "--path", str(args.path)],
    )
    corpus = BaseReader(data_args)
    train, test = corpus.data_df["train"], corpus.data_df["test"]
    if test.empty or "neg_items" not in test or any(len(items) != 99 for items in test["neg_items"]):
        raise ValueError("test.csv must contain test rows with 99 saved negatives each")
    users, items = test["user_id"].to_numpy(), test["item_id"].to_numpy()
    user_counts = np.bincount(train["user_id"], minlength=corpus.n_users)
    item_counts = np.bincount(train["item_id"], minlength=corpus.n_items)
    user_groups, fallback = user_cohorts(user_counts[users], user_counts[np.unique(users)], args.bins)
    item_groups = item_cohorts(item_counts[items], item_counts[np.unique(items)])

    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    user_rows, item_rows = [], []
    for name, cls, checkpoint, config in configs:
        if device.type == "cpu" and cls.__name__ == "LightGCN":
            cls = cpu_lightgcn()
        vars(config).update(vars(data_args), device=device, model_path=checkpoint, train=0, log_file="")
        model = cls(config, corpus).to(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            raise ValueError(f"{name}: checkpoint does not match model settings; check --extra_args_json\n{exc}") from exc
        del state
        dataset = model.Dataset(model, corpus, "test")
        dataset.prepare()
        with torch.inference_mode():
            predictions = BaseRunner(config).predict(dataset)
        if predictions.shape != (len(test), 100) or not np.isfinite(predictions).all():
            raise ValueError(f"{name}: expected 100 finite candidate scores per test row")
        # Same rank formula as BaseRunner.evaluate_method, including ties against the positive.
        ranks = (predictions >= predictions[:, :1]).sum(axis=1)
        del dataset, model, predictions
        hit = ranks <= 10
        gain = hit / np.log2(ranks + 1)
        user_rows.extend(cohort_rows(name, user_groups, hit, gain))
        item_rows.extend(cohort_rows(name, item_groups, hit, gain))

    print(f"## {args.dataset}: sampled test performance\n")
    print(f"{len(test):,} test rows; one positive and 99 saved negatives per row. Metrics are averaged per test row.\n")
    headers = ["Model/Run", "Train interactions", "Test rows", "HR@10", "NDCG@10"]
    print("### User training history\n")
    if fallback:
        print("Some requested user bins were empty; cutoffs use quantiles of distinct test users with training history.\n")
    markdown_table(headers, user_rows)
    print("### Test target item degree\n")
    print("Cold items have no training interactions. Tail and popular items split at the median positive training degree of distinct test targets.\n")
    markdown_table(headers, item_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    logs = commands.add_parser("summary", help="Summarize completed *.log runs (including nested directories)")
    logs.add_argument("--log_dirs", type=Path, nargs="+", required=True)
    logs.set_defaults(run=summary)
    report = commands.add_parser("sparsity", help="Evaluate checkpoints against saved test candidates")
    report.add_argument("--dataset", required=True)
    report.add_argument("--path", type=Path, default=Path("data/"))
    report.add_argument("--models", nargs="+", type=model_spec, required=True, metavar="NAME:MODEL_CLASS:CKPT_PATH")
    report.add_argument("--extra_args_json", type=json_object, default="{}",
                        help="Nondefault training/model settings: shared keys and optional objects keyed by class or run name")
    report.add_argument("--gpu", default="0", help='CUDA_VISIBLE_DEVICES; use "" to force CPU')
    report.add_argument("--bins", type=degree_bins, default="5,10,20", help="Inclusive user-count cutoffs (default: 5,10,20)")
    report.set_defaults(run=sparsity)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
