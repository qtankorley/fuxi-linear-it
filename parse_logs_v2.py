#!/usr/bin/env python3
"""Parse FuXi-Linear/SASRec training logs and produce comparison reports.

The parser deliberately keeps three concepts separate:
  * epoch evaluations (usually validation, but labelled as epoch evaluations);
  * explicitly selected checkpoints; and
  * explicitly logged held-out test metrics.

It never infers a FuXi checkpoint-selection rule from its best-looking epoch.
"""

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

METRICS = ("NDCG@10", "NDCG@50", "HR@10", "HR@50", "MRR")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"

EPOCH_PATTERN = re.compile(
    rf"rank\s+(\d+):\s+eval @ epoch\s+(\d+).*?"
    rf"NDCG@10\s+{NUMBER},\s*NDCG@50\s+{NUMBER},\s*"
    rf"HR@10\s+{NUMBER},\s*HR@50\s+{NUMBER},\s*MRR\s+{NUMBER}",
    re.I,
)
SEED_PATTERN = re.compile(r"random_seed\s*=\s*(\d+)", re.I)
FILENAME_SEED_PATTERN = re.compile(r"(?:^|[_-])(?:seed|s)[_-]?(\d+)(?:[_-]|$)", re.I)
MODEL_PATTERN = re.compile(r"model desc:\s*(.+)", re.I)
GIN_PATTERN = re.compile(r"(?:loading gin config from|gin config from)\s+([^\s]+\.gin)", re.I)
CACHE_PATTERN = re.compile(
    r"(?:cache(?:_file)?|processed dataset file|dataset file)[^:\n]*:\s*([^\s]+)",
    re.I,
)
PROGRESS_PATTERN = re.compile(r"(\d+)/(\d+)\s+\[([0-9:]+)<[^,\]]*,\s*([\d.]+)s/it\]")

# SASRec and other implementations may phrase checkpoint messages differently.
LOADED_BEST_PATTERN = re.compile(
    r"loaded best validation checkpoint from epoch\s+(\d+)"
    r"(?:\s*\(validation\s+([^)]*)\s+" + NUMBER + r"\))?",
    re.I,
)
TEST_PATTERN = re.compile(
    r"Test metrics using best validation checkpoint\s*\(epoch\s+(\d+)\):\s*"
    r"NDCG@10\s+" + NUMBER + r",\s*NDCG@50\s+" + NUMBER +
    r",\s*HR@10\s+" + NUMBER + r",\s*HR@50\s+" + NUMBER +
    r",\s*MRR\s+" + NUMBER,
    re.I,
)
BEST_MARKER_PATTERN = re.compile(
    r"new best validation\s+([A-Za-z@0-9]+)\s*[:=]?\s*" + NUMBER +
    r".*?(?:epoch\s+(\d+))?",
    re.I,
)
# Some loggers put the epoch before the metric.
BEST_MARKER_EPOCH_FIRST = re.compile(
    r"epoch\s+(\d+).*?new best validation\s+([A-Za-z@0-9]+)\s*[:=]?\s*" + NUMBER,
    re.I,
)

def fallback_model_name(filepath):
    name = FILENAME_SEED_PATTERN.sub("_", filepath.stem)
    name = re.sub(r"[_-]\d+$", "", name)
    return f"{filepath.parent.name}/{name}"

def architecture_name(model):
    descriptor = model.split("/", 1)[-1].lower()
    if "sasrec" in descriptor:
        return "SASRec"
    if "fuxi-linear" in descriptor:
        return "FuXi-Linear"
    return None

def dataset_and_length(model):
    dataset_config = model.split("/", 1)[0]
    match = re.fullmatch(r"(.+)-l(\d+)", dataset_config)
    if match:
        return match.group(1), int(match.group(2))
    return dataset_config, None

def parse_split_mode(cache_name, dataset, architecture):
    """Return a grounded split label; do not infer from architecture."""
    value = (cache_name or "").lower()
    if "leave_two_out" in value or "leave-two-out" in value or "leave2out" in value:
        return "leave_two_out"
    if "leave_one_out" in value or "leave-one-out" in value or "leave1out" in value:
        return "leave_one_out"
    # User-confirmed protocol for the KuaiRand FuXi runs discussed here.
    if dataset.lower().startswith("kuairand") and architecture == "FuXi-Linear":
        return "paper_split (user-confirmed)"
    return "Unknown"

def extract_cache_name(text):
    # Search the whole log because cache messages can occur before training.
    patterns = [
        re.compile(r"([A-Za-z0-9_./-]*(?:leave_two_out|leave_one_out|leave-two-out|leave-one-out|legacy)[A-Za-z0-9_./-]*\.(?:pt|pkl|npz|npy))", re.I),
        re.compile(r"([A-Za-z0-9_./-]*(?:leave2out|leave1out)[A-Za-z0-9_./-]*\.(?:pt|pkl|npz|npy))", re.I),
    ]
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match.group(1)
    for line in text.splitlines():
        match = CACHE_PATTERN.search(line)
        if match:
            return match.group(1)
    return None

def parse_log_file(filepath):
    epochs_by_rank = defaultdict(dict)
    duplicate_epochs = []
    seed = None
    model_desc = None
    gin_config = None
    lines = filepath.read_text(encoding="utf-8", errors="ignore").splitlines()
    full_text = "\n".join(lines)

    for line in lines:
        if seed is None:
            match = SEED_PATTERN.search(line)
            if match:
                seed = int(match.group(1))
        if model_desc is None:
            match = MODEL_PATTERN.search(line)
            if match:
                model_desc = match.group(1).strip()
        if gin_config is None:
            match = GIN_PATTERN.search(line)
            if match:
                gin_config = match.group(1).strip()

        match = EPOCH_PATTERN.search(line)
        if match:
            rank, epoch = int(match.group(1)), int(match.group(2))
            record = {"Epoch": epoch}
            record.update({metric: float(match.group(i + 3)) for i, metric in enumerate(METRICS)})
            if epoch in epochs_by_rank[rank]:
                duplicate_epochs.append(f"rank {rank}, epoch {epoch}")
            epochs_by_rank[rank][epoch] = record

    if seed is None:
        match = FILENAME_SEED_PATTERN.search(filepath.stem)
        if match:
            seed = int(match.group(1))
    seed_source = "log" if SEED_PATTERN.search(full_text) else ("filename" if seed is not None else "unknown")

    # Rank 0 is canonical; distributed ranks generally duplicate the same global evaluation.
    selected_rank = 0 if epochs_by_rank.get(0) else (min(epochs_by_rank) if epochs_by_rank else None)
    if selected_rank is None:
        return None
    epoch_metrics = epochs_by_rank[selected_rank]
    epochs = sorted(epoch_metrics)
    # Proposed checkpoint criterion: maximize validation NDCG@10.
    # Assumes the "eval @ epoch" records represent validation evaluations.
    # In case of a tie, choose the earliest epoch.
    best_ndcg10_epoch = max(
        epochs,
        key=lambda e: epoch_metrics[e]["NDCG@10"]
    )
    best_ndcg10_value = epoch_metrics[best_ndcg10_epoch]["NDCG@10"]
    model = model_desc or fallback_model_name(filepath)
    architecture = architecture_name(model)
    dataset, model_length = dataset_and_length(model)
    cache_name = extract_cache_name(full_text)
    split_mode = parse_split_mode(cache_name, dataset, architecture)

    # Selection metadata is populated only from explicit messages.
    selected_epoch = None
    selection_metric = None
    selection_value = None
    selection_source = None
    loaded = LOADED_BEST_PATTERN.search(full_text)
    if loaded:
        selected_epoch = int(loaded.group(1))
        selection_source = "explicit loaded-best-checkpoint message"
        if loaded.group(2):
            selection_metric = loaded.group(2).strip()
            selection_value = float(loaded.group(3))

    # Collect explicit "new best validation" markers. These can establish a
    # selected epoch only if the epoch is unambiguous in the marker itself.
    marker_records = []
    for line in lines:
        m = BEST_MARKER_EPOCH_FIRST.search(line)
        if m:
            marker_records.append((int(m.group(1)), m.group(2), float(m.group(3))))
            continue
        m = BEST_MARKER_PATTERN.search(line)
        if m and m.group(3) is not None:
            marker_records.append((int(m.group(3)), m.group(1), float(m.group(2))))
    if selected_epoch is None and marker_records:
        # The final "new best" marker is the last checkpoint improvement.
        selected_epoch, selection_metric, selection_value = marker_records[-1]
        selection_source = "derived from explicit new-best validation markers"

    test_metrics = None
    test_checkpoint_epoch = None
    test_matches = list(TEST_PATTERN.finditer(full_text))
    if test_matches:
        test = test_matches[-1]
        test_checkpoint_epoch = int(test.group(1))
        test_metrics = {metric: float(test.group(i + 2)) for i, metric in enumerate(METRICS)}
        if selected_epoch is None:
            selected_epoch = test_checkpoint_epoch
            selection_source = "test message identifies best-validation checkpoint"
        elif selected_epoch != test_checkpoint_epoch:
            selection_source = (selection_source or "") + "; WARNING: test checkpoint epoch differs"

    warnings = []
    if duplicate_epochs:
        warnings.append("duplicate epoch records: " + ", ".join(duplicate_epochs[:5]))
    if selected_epoch is not None and selected_epoch not in epoch_metrics:
        warnings.append(f"selected checkpoint epoch {selected_epoch} absent from rank-{selected_rank} epoch history")
    if test_checkpoint_epoch is not None and selected_epoch is not None and test_checkpoint_epoch != selected_epoch:
        warnings.append("test metrics refer to a different checkpoint epoch")
    if cache_name is None:
        warnings.append("cache filename not found; split protocol may be unknown")
    if architecture == "FuXi-Linear" and selected_epoch is None:
        warnings.append("no explicit FuXi checkpoint-selection message found")
    if test_metrics is None:
        warnings.append("no explicit held-out test metrics found")
    
    if selected_epoch is not None and selected_epoch != best_ndcg10_epoch:
        warnings.append(
            f"logged selected checkpoint epoch {selected_epoch} differs "
            f"from best NDCG@10 epoch {best_ndcg10_epoch}"
        )

    if test_checkpoint_epoch is not None and test_checkpoint_epoch != best_ndcg10_epoch:
        warnings.append(
            f"test checkpoint epoch {test_checkpoint_epoch} differs "
            f"from best NDCG@10 epoch {best_ndcg10_epoch}"
        )

    # A model description is not proof of completion. Keep the old heuristic
    # for compatibility, but expose it as a heuristic flag.
    result = {
        "File": str(filepath.resolve()),
        "Seed": seed,
        "SeedSource": seed_source,
        "Model": model,
        "Architecture": architecture or "Other",
        "Dataset": dataset,
        "SequenceLength": model_length,
        "GinConfig": gin_config,
        "CacheFile": cache_name,
        "SplitMode": split_mode,
        "EpochsCompleted": len(epochs),
        "LastEpoch": epochs[-1],
        "EpochMetrics": epoch_metrics,
        "SelectedEpoch": selected_epoch,
        "SelectionMetric": selection_metric,
        "SelectionValue": selection_value,
        "SelectionSource": selection_source,
        "TestCheckpointEpoch": test_checkpoint_epoch,
        "TestMetrics": test_metrics,
        "Warnings": warnings,
        "TrainingComplete": model_desc is not None,
        "SelectedRank": selected_rank,
        "BestNDCG10Epoch": best_ndcg10_epoch,
        "BestNDCG10Value": best_ndcg10_value,
    }
    result.update(epoch_metrics[epochs[-1]])
    return result

def duration_seconds(value):
    seconds = 0
    for part in value.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds

def parse_err_runtime(filepath, expected_epochs):
    if not filepath.exists():
        return None
    candidates = []
    with filepath.open("r", encoding="utf-8", errors="ignore") as err_file:
        for line in err_file:
            for match in PROGRESS_PATTERN.finditer(line):
                completed, total = int(match.group(1)), int(match.group(2))
                if completed == total and completed in (expected_epochs, expected_epochs - 1):
                    candidates.append({
                        "ElapsedSeconds": duration_seconds(match.group(3)),
                        "SecondsPerEpoch": float(match.group(4)),
                    })
    return max(candidates, key=lambda x: x["ElapsedSeconds"]) if candidates else None

def find_log_files(paths):
    files = set()
    for path in paths:
        if path.is_file() and path.suffix == ".log":
            files.add(path.resolve())
        elif path.is_dir():
            if path.resolve() == Path.cwd().resolve():
                # Search the running directory shallowly for newer runs
                files.update(p.resolve() for p in path.glob("*.log"))
            else:
                # Search designated directories recursively for older runs
                files.update(p.resolve() for p in path.rglob("*.log"))
    return sorted(files)

def common_epoch_for_pair(sasrec_runs, fuxi_runs):
    """Highest epoch present in every included run in this dataset/length pair."""
    all_runs = sasrec_runs + fuxi_runs
    if not all_runs:
        return None
    common = set(all_runs[0]["EpochMetrics"])
    for run in all_runs[1:]:
        common.intersection_update(run["EpochMetrics"])
    return max(common) if common else None

def add_run_table(report, results, minimum_epochs):
    report.write("# Completed training-log comparison\n\n")
    report.write(
        f"Included runs have at least **{minimum_epochs} distinct epoch evaluations** "
        "and a model-description completion heuristic. Metrics below are from the last "
        "logged epoch evaluation, not necessarily the selected checkpoint or held-out test set.\n\n"
    )
    report.write("| Dataset | Length | Model | Seed | Split | Epochs | Last epoch | NDCG@10 | NDCG@50 | HR@10 | HR@50 | MRR | Log |\n")
    report.write("|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for r in results:
        report.write(
            f"| {r['Dataset']} | {r['SequenceLength'] or '—'} | {r['Architecture']} | "
            f"{r['Seed'] if r['Seed'] is not None else 'unknown'} | {r['SplitMode']} | "
            f"{r['EpochsCompleted']} | {r['LastEpoch']} | "
            + " | ".join(f"{r[m]:.4f}" for m in METRICS)
            + f" | `{r['File']}` |\n"
        )
    report.write("\n")

def add_architecture_comparison(report, results):
    groups = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r["Architecture"] in ("SASRec", "FuXi-Linear"):
            groups[(r["Dataset"], r["SequenceLength"], r["SplitMode"])][r["Architecture"]].append(r)

    report.write("## SASRec vs FuXi-Linear at the highest common epoch\n\n")
    report.write(
        "For each dataset/sequence-length/split group, the comparison epoch is the "
        "**highest epoch index present in every included SASRec and FuXi-Linear run**. "
        "This is the highest common epoch, not an average or a model-specific endpoint. "
        "The `--epochs` option controls run inclusion; it does not force the comparison "
        "to a fixed epoch. These are epoch-evaluation diagnostics, not held-out test results.\n\n"
    )
    report.write("| Dataset | Length | Split | Common epoch | SASRec runs | FuXi runs | Metric | SASRec mean | FuXi mean | Difference |\n")
    report.write("|---|---:|---|---:|---:|---:|---|---:|---:|---:|\n")
    for (dataset, length, split), arch in sorted(groups.items()):
        sas, fux = arch.get("SASRec", []), arch.get("FuXi-Linear", [])
        if not sas or not fux:
            report.write(f"| {dataset} | {length or '—'} | {split} | — | {len(sas)} | {len(fux)} | Missing architecture | — | — | — |\n")
            continue
        epoch = common_epoch_for_pair(sas, fux)
        if epoch is None:
            report.write(f"| {dataset} | {length or '—'} | {split} | — | {len(sas)} | {len(fux)} | No common epoch | — | — | — |\n")
            continue
        for metric in METRICS:
            sm = mean(r["EpochMetrics"][epoch][metric] for r in sas)
            fm = mean(r["EpochMetrics"][epoch][metric] for r in fux)
            diff = "n/a (SASRec=0)" if sm == 0 else f"{(fm-sm)/sm*100:+.2f}%"
            report.write(f"| {dataset} | {length or '—'} | {split} | {epoch} | {len(sas)} | {len(fux)} | {metric} | {sm:.4f} | {fm:.4f} | {diff} |\n")
    report.write("\n")

def add_checkpoint_test_report(report, results):
    report.write("## NDCG@10 checkpoint selection and held-out test results\n\n")
    report.write(
        "BestNDCG10Epoch is calculated from the maximum logged epoch-evaluation "
        "NDCG@10. This is the proposed checkpoint-selection criterion, assuming "
        "epoch evaluations are validation evaluations. LoggedSelectedEpoch and "
        "TestCheckpointEpoch reflect what the training log actually reports. "
        "The parser does not claim that a newly calculated checkpoint was tested.\n\n"
    )

    report.write(
        "| Dataset | Model | Seed | Split | Best NDCG@10 epoch | "
        "Best NDCG@10 | Logged selected epoch | Selection metric/value | "
        "Test checkpoint | Test NDCG@10 | Test HR@10 | Status |\n"
    )
    report.write(
        "|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|\n"
    )

    for r in results:
        tm = r["TestMetrics"] or {}

        selection = "Unknown"
        if r["SelectionMetric"] and r["SelectionValue"] is not None:
            selection = (
                f"{r['SelectionMetric']}={r['SelectionValue']:.4f}"
            )
        elif r["SelectionSource"]:
            selection = r["SelectionSource"]

        test_ndcg = f"{tm['NDCG@10']:.4f}" if "NDCG@10" in tm else "—"
        test_hr = f"{tm['HR@10']:.4f}" if "HR@10" in tm else "—"

        status = "; ".join(r["Warnings"]) or "OK"

        report.write(
            f"| {r['Dataset']} | {r['Architecture']} | "
            f"{r['Seed'] if r['Seed'] is not None else 'unknown'} | "
            f"{r['SplitMode']} | {r['BestNDCG10Epoch']} | "
            f"{r['BestNDCG10Value']:.4f} | "
            f"{r['SelectedEpoch'] if r['SelectedEpoch'] is not None else '—'} | "
            f"{selection} | "
            f"{r['TestCheckpointEpoch'] if r['TestCheckpointEpoch'] is not None else '—'} | "
            f"{test_ndcg} | {test_hr} | {status} |\n"
        )

    report.write("\n")

def add_seed_report(report, results):
    groups = defaultdict(list)
    for r in results:
        if r["Seed"] is not None:
            model_group = re.sub(r"-\\d{4}-\\d{2}-\\d{2}$", "", r["Model"])
            groups[(model_group, r["Dataset"], r["SplitMode"])].append(r)
    report.write("## Multi-seed summary\n\n")
    report.write("Mean ± sample standard deviation across explicitly logged held-out test metrics. Runs without test metrics are excluded.\n\n")
    report.write("| Model group | Dataset | Split | Test runs | Metric | Mean ± sample SD |\n|---|---|---|---:|---|---:|\n")
    found = False
    for (model, dataset, split), runs in sorted(groups.items()):
        test_runs = [r for r in runs if r["TestMetrics"]]
        if len({r["Seed"] for r in test_runs}) < 2:
            continue
        found = True
        for metric in METRICS:
            vals = [r["TestMetrics"][metric] for r in test_runs]
            spread = stdev(vals) if len(vals) > 1 else 0.0
            report.write(f"| {model} | {dataset} | {split} | {len(vals)} | {metric} | {mean(vals):.4f} ± {spread:.4f} |\n")
    if not found:
        report.write("| — | — | — | 0 | No multi-seed group with at least two explicit test results | — |\n")
    report.write("\n")

def add_gin_parameter_table(report):
    # Retained from the existing report as a reminder for controlled reruns.
    report.write("## Gin settings for a controlled rerun\n\n")
    report.write(
        "For a controlled SASRec/FuXi-Linear pair, match dataset, sequence length, "
        "epoch budget, batch/accumulation settings, seed, optimizer, loss, sampling, "
        "and split mode. Keep architecture-specific encoder bindings separate. "
        "The current KuaiRand log excerpt uses a Gin filename containing `l1024`, "
        "while its output/model description identifies `l512`; inspect the effective "
        "Gin binding before treating it as a 1024-length run.\n\n"
    )
    report.write("| Parameter | Suggested paired setting | Note |\n|---|---|---|\n")
    rows = [
        ("train_fn.max_sequence_length", "same for both", "Verify effective value, not filename"),
        ("train_fn.num_epochs", "same for both", "Same epoch budget"),
        ("train_fn.local_batch_size / accumulation_steps", "same effective batch", "Match effective batch size"),
        ("train_fn.random_seed", "same seed per pair", "Repeat seeds where feasible"),
        ("train_fn.item_embedding_dim", "128", "Shared"),
        ("train_fn.learning_rate / weight_decay", "same", "Shared optimizer settings"),
        ("train_fn.split_mode", "same", "Never compare different split protocols as controlled"),
        ("SASRec encoder", "architecture-specific", "Do not force FuXi bindings"),
        ("FuXi-Linear encoder", "architecture-specific", "Do not force SASRec bindings"),
    ]
    for a, b, c in rows:
        report.write(f"| `{a}` | {b} | {c} |\n")
    report.write("\n")

def add_training_time_report(report, results):
    timed, missing = [], 0
    for r in results:
        runtime = parse_err_runtime(Path(r["File"]).with_suffix(".err"), r["EpochsCompleted"])
        if runtime is None:
            missing += 1
        else:
            timed.append({**r, **runtime})
    report.write("# End-to-end training runtime from `.err` files\n\n")
    report.write("Elapsed time is taken from the completed tqdm epoch bar; it includes the training loop and epoch evaluation. Distributed runs use the slowest rank's elapsed time.\n\n")
    report.write("| Dataset | Length | Model | Seed | Epochs | Total elapsed (s) | Seconds/epoch | `.err` file |\n|---|---:|---|---:|---:|---:|---:|---|\n")
    for r in timed:
        report.write(f"| {r['Dataset']} | {r['SequenceLength'] or '—'} | {r['Architecture']} | {r['Seed'] or 'unknown'} | {r['EpochsCompleted']} | {r['ElapsedSeconds']} | {r['SecondsPerEpoch']:.2f} | `{Path(r['File']).with_suffix('.err')}` |\n")
    report.write(f"\nMatched {len(timed)} run(s); {missing} had no matching completed epoch bar.\n")

def write_csvs(results, summary_path, history_path):
    summary_fields = [
        "File", "Dataset", "SequenceLength", "Architecture", "Model", "Seed", "SeedSource",
        "GinConfig", "CacheFile", "SplitMode", "EpochsCompleted", "LastEpoch",
        "SelectedEpoch", "SelectionMetric", "SelectionValue", "SelectionSource",
        "TestCheckpointEpoch", *[f"Test_{m}" for m in METRICS], *[f"LastEpoch_{m}" for m in METRICS],
        "TrainingComplete", "Warnings","BestNDCG10Epoch", "BestNDCG10Value",
    ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for r in results:
            row = {k: r.get(k) for k in summary_fields}
            for m in METRICS:
                row[f"Test_{m}"] = (r["TestMetrics"] or {}).get(m)
                row[f"LastEpoch_{m}"] = r[m]
            row["Warnings"] = "; ".join(r["Warnings"])
            writer.writerow(row)

    history_fields = ["File", "Dataset", "Architecture", "Model", "Seed", "SplitMode", "Epoch", *METRICS]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        for r in results:
            for epoch, metrics in sorted(r["EpochMetrics"].items()):
                writer.writerow({
                    "File": r["File"], "Dataset": r["Dataset"], "Architecture": r["Architecture"],
                    "Model": r["Model"], "Seed": r["Seed"], "SplitMode": r["SplitMode"],
                    **metrics,
                })

def main():
    parser = argparse.ArgumentParser(description="Summarize FuXi-Linear and SASRec training logs.")
    parser.add_argument("paths", nargs="*", type=Path, help="Directories or .log files to scan.")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Minimum number of distinct epoch evaluations required (default: 100).")
    parser.add_argument("--output", type=Path, default=Path("kuai_comparison_report.md"))
    parser.add_argument("--time-output", type=Path, default=Path("training_time_report.md"))
    parser.add_argument("--summary-csv", type=Path, default=Path("run_summary.csv"))
    parser.add_argument("--history-csv", type=Path, default=Path("epoch_history.csv"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    paths = args.paths or [Path.cwd(), Path.cwd() / "logs"]
    log_files = find_log_files(paths)
    if not log_files:
        parser.error("No .log files found in: " + ", ".join(str(p.resolve()) for p in paths))

    parsed, excluded = [], 0
    for path in log_files:
        result = parse_log_file(path)
        if result is None or result["EpochsCompleted"] < args.epochs or not result["TrainingComplete"]:
            excluded += 1
            continue
        parsed.append(result)

    report = io.StringIO()
    add_run_table(report, parsed, args.epochs)
    report.write(f"Scanned **{len(log_files)}** logs; excluded **{excluded}** unparseable, incomplete-heuristic, or below-threshold logs.\n\n")
    add_architecture_comparison(report, parsed)
    add_checkpoint_test_report(report, parsed)
    add_seed_report(report, parsed)
    add_gin_parameter_table(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.getvalue(), encoding="utf-8")

    time_report = io.StringIO()
    add_training_time_report(time_report, parsed)
    args.time_output.parent.mkdir(parents=True, exist_ok=True)
    args.time_output.write_text(time_report.getvalue(), encoding="utf-8")

    write_csvs(parsed, args.summary_csv, args.history_csv)
    print("Reports written:")
    print(f"  Markdown: {args.output.resolve()}")
    print(f"  Runtime:  {args.time_output.resolve()}")
    print(f"  Summary:  {args.summary_csv.resolve()}")
    print(f"  History:  {args.history_csv.resolve()}")

if __name__ == "__main__":
    main()