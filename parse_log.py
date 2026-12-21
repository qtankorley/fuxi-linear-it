import argparse
import glob
import io
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


METRICS = ("NDCG@10", "NDCG@50", "HR@10", "HR@50", "MRR")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
EPOCH_PATTERN = re.compile(
    rf"rank\s+(\d+):\s+eval @ epoch (\d+).*?"
    rf"NDCG@10 {NUMBER}, NDCG@50 {NUMBER}, HR@10 {NUMBER}, "
    rf"HR@50 {NUMBER}, MRR {NUMBER}"
)
SEED_PATTERN = re.compile(r"random_seed\s*=\s*(\d+)", re.IGNORECASE)
FILENAME_SEED_PATTERN = re.compile(r"(?:^|[_-])(?:seed|s)[_-]?(\d+)(?:[_-]|$)", re.I)
MODEL_PATTERN = re.compile(r"model desc:\s*(.+)")
PROGRESS_PATTERN = re.compile(
    r"(\d+)/(\d+)\s+\[([0-9:]+)<[^,\]]*,\s*([\d.]+)s/it\]"
)


def parse_log_file(filepath):
    epochs_by_rank = defaultdict(dict)
    seed = None
    model_desc = None

    with filepath.open("r", encoding="utf-8", errors="ignore") as log:
        for line in log:
            if seed is None:
                match = SEED_PATTERN.search(line)
                if match:
                    seed = int(match.group(1))

            match = MODEL_PATTERN.search(line)
            if match and model_desc is None:
                model_desc = match.group(1).strip()

            match = EPOCH_PATTERN.search(line)
            if match:
                rank, epoch = int(match.group(1)), int(match.group(2))
                epochs_by_rank[rank][epoch] = {
                    "Epoch": epoch,
                    **{
                        metric: float(match.group(index + 3))
                        for index, metric in enumerate(METRICS)
                    },
                }

    if seed is None:
        match = FILENAME_SEED_PATTERN.search(filepath.stem)
        if match:
            seed = int(match.group(1))

    # Prefer rank 0 to avoid counting the same distributed evaluation per rank.
    # Fall back to the first rank for older logs without rank 0 output.
    rank_epochs = epochs_by_rank.get(0)
    if not rank_epochs and epochs_by_rank:
        rank_epochs = epochs_by_rank[min(epochs_by_rank)]
    if not rank_epochs:
        return None

    epochs = sorted(rank_epochs)
    result = rank_epochs[epochs[-1]].copy()
    result.update(
        {
            "File": str(filepath),
            "Seed": seed,
            "Model": model_desc or fallback_model_name(filepath),
            "EpochsCompleted": len(epochs),
            "LastEpoch": epochs[-1],
            "EpochMetrics": rank_epochs,
            "TrainingComplete": model_desc is not None,
        }
    )
    return result


def duration_seconds(value):
    parts = [int(part) for part in value.split(":")]
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def parse_err_runtime(filepath, expected_epochs):
    if not filepath.exists():
        return None

    candidates = []
    with filepath.open("r", encoding="utf-8", errors="ignore") as err_file:
        for line in err_file:
            for match in PROGRESS_PATTERN.finditer(line):
                completed, total = int(match.group(1)), int(match.group(2))
                if completed == total == expected_epochs:
                    candidates.append(
                        {
                            "ElapsedSeconds": duration_seconds(match.group(3)),
                            "SecondsPerEpoch": float(match.group(4)),
                        }
                    )

    # Distributed runs may write one complete epoch bar per rank. Overall
    # elapsed time is governed by the slowest rank, so retain its final bar.
    if not candidates:
        return None
    return max(candidates, key=lambda item: item["ElapsedSeconds"])


def fallback_model_name(filepath):
    name = FILENAME_SEED_PATTERN.sub("_", filepath.stem)
    name = re.sub(r"[_-]\d+$", "", name)
    return f"{filepath.parent.name}/{name}"


def model_group_name(name):
    # Run directories include the date, which should not split seed groups.
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)


def find_log_files(paths):
    files = set()
    for path in paths:
        if path.is_file() and path.suffix == ".log":
            files.add(path.resolve())
        elif path.is_dir():
            files.update(
                Path(name).resolve()
                for name in glob.glob(
                    str(path / "**" / "*.log"), recursive=True
                )
            )
    return sorted(files)


def add_seed_report(report, results):
    groups = defaultdict(list)
    for result in results:
        if result["Seed"] is not None:
            groups[model_group_name(result["Model"])].append(result)

    multi_seed_groups = {
        model: runs
        for model, runs in groups.items()
        if len({run["Seed"] for run in runs}) > 1
    }

    report.write("\n## Multi-seed summary\n\n")
    report.write(
        "Mean ± sample standard deviation of each run's final logged epoch.\n\n"
    )
    if not multi_seed_groups:
        report.write(
            "No model has completed runs with more than one identifiable seed.\n"
        )
        return

    report.write("| Model | Runs | Seeds | Metric | Mean ± sample SD |\n")
    report.write("|---|---:|---|---|---:|\n")
    for model, runs in sorted(multi_seed_groups.items()):
        seeds = sorted({run["Seed"] for run in runs})
        for metric in METRICS:
            values = [run[metric] for run in runs]
            spread = stdev(values) if len(values) > 1 else 0.0
            report.write(
                f"| {model} | {len(runs)} | {', '.join(map(str, seeds))} | "
                f"{metric} | {mean(values):.4f} ± {spread:.4f} |\n"
            )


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


def add_architecture_comparison(report, results):
    groups = defaultdict(lambda: defaultdict(list))
    for result in results:
        architecture = architecture_name(result["Model"])
        if architecture is None:
            continue
        dataset, sequence_length = dataset_and_length(result["Model"])
        groups[(dataset, sequence_length)][architecture].append(result)

    report.write("## SASRec vs FuXi-Linear at a shared epoch\n\n")
    report.write(
        "Each pair uses the greatest epoch index available in every run in that "
        "dataset/sequence-length group. Percentage difference is "
        "`(FuXi-Linear - SASRec) / SASRec × 100`; positive favors FuXi-Linear. "
        "Historical settings and seeds may differ, so use this as a diagnostic, "
        "not a controlled result.\n\n"
    )
    report.write(
        "| Dataset | Length | Epoch | SASRec runs | FuXi runs | Metric | "
        "SASRec mean | FuXi mean | Difference |\n"
    )
    report.write(
        "|---|---:|---:|---:|---:|---|---:|---:|---:|\n"
    )
    dataset_groups = 0
    for (dataset, sequence_length), architectures in sorted(
        groups.items(), key=lambda entry: (entry[0][0], entry[0][1] or 0)
    ):
        sasrec_runs = architectures.get("SASRec", [])
        fuxi_runs = architectures.get("FuXi-Linear", [])

        dataset_groups += 1
        if not sasrec_runs or not fuxi_runs:
            missing = "SASRec" if not sasrec_runs else "FuXi-Linear"
            report.write(
                f"| {dataset} | {sequence_length or '—'} | — | "
                f"{len(sasrec_runs)} | {len(fuxi_runs)} | "
                f"Unavailable (no {missing} run) | — | — | — |\n"
            )
            continue

        common_epoch = min(
            min(run["LastEpoch"] for run in sasrec_runs),
            min(run["LastEpoch"] for run in fuxi_runs),
        )
        sasrec_at_epoch = [
            run["EpochMetrics"][common_epoch]
            for run in sasrec_runs
            if common_epoch in run["EpochMetrics"]
        ]
        fuxi_at_epoch = [
            run["EpochMetrics"][common_epoch]
            for run in fuxi_runs
            if common_epoch in run["EpochMetrics"]
        ]

        for metric in METRICS:
            sasrec_mean = mean(run[metric] for run in sasrec_at_epoch)
            fuxi_mean = mean(run[metric] for run in fuxi_at_epoch)
            if sasrec_mean == 0:
                difference = "n/a (SASRec value is zero)"
            else:
                percent = (fuxi_mean - sasrec_mean) / sasrec_mean * 100
                difference = f"{percent:+.2f}%"
            report.write(
                f"| {dataset} | {sequence_length or '—'} | {common_epoch} | "
                f"{len(sasrec_at_epoch)} | {len(fuxi_at_epoch)} | {metric} | "
                f"{sasrec_mean:.4f} | {fuxi_mean:.4f} | {difference} |\n"
            )

    if dataset_groups == 0:
        report.write(
            "| — | — | — | 0 | 0 | No completed runs | — | — | — |\n"
        )


def add_run_table(report, results, minimum_epochs):
    report.write("# Completed training-log comparison\n\n")
    report.write(
        f"A run is included when it has at least {minimum_epochs} distinct epoch evaluations "
        "and a training-completion marker. Epoch count means distinct epoch "
        "evaluations (epoch indices start at 0, so 101 evaluations reach epoch 100).\n\n"
    )
    report.write(
        "| Dataset | Length | Model | Seed | Epochs | Last epoch | "
        "NDCG@10 | NDCG@50 | HR@10 | HR@50 | MRR | Log |\n"
    )
    report.write(
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
    )
    for result in results:
        dataset, length = dataset_and_length(result["Model"])
        architecture = architecture_name(result["Model"]) or "Other"
        seed = result["Seed"] if result["Seed"] is not None else "unknown"
        report.write(
            f"| {dataset} | {length or '—'} | {architecture} | {seed} | "
            f"{result['EpochsCompleted']} | {result['LastEpoch']} | "
            + " | ".join(f"{result[metric]:.4f}" for metric in METRICS)
            + f" | `{result['File']}` |\n"
        )
    report.write("\n")


def add_gin_parameter_table(report):
    report.write("## Gin settings for a controlled rerun\n\n")
    report.write(
        "Use the same values for SASRec and FuXi-Linear except for "
        "architecture-specific parameters. The existing SASRec comparison "
        "configs use 151 epochs (indices 0–150); set both architectures to "
        "151 to compare the same endpoint. For a clean held-out test protocol, "
        "set `split_mode` identically on both (recommended: `leave_two_out`) "
        "and rerun both models; do not compare a legacy run against a "
        "leave-two-out run.\n\n"
    )
    report.write(
        "| Gin parameter | KuaiRand-27K | KuaiRec | Notes |\n"
        "|---|---|---|---|\n"
        "| `train_fn.dataset_name` | `\"kuairand-27k\"` | `\"kuairec\"` | Match within each pair |\n"
        "| `train_fn.max_sequence_length` | `1024` | `1024` | Both architectures; existing KuaiRand linear config was set to 512 despite its filename |\n"
        "| `train_fn.num_epochs` | `151` | `151` | Gives 151 epoch evaluations (0–150); existing FuXi logs stopped at 101 evaluations |\n"
        "| `train_fn.local_batch_size` | `8` | `8` | Match effective batch size too |\n"
        "| `train_fn.accumulation_steps` | `8` | `8` | Keep paired with local batch size |\n"
        "| `train_fn.random_seed` | `7`, `42`, `100` | `7`, `42`, `100` | Run both architectures with the same seed; one seed per run |\n"
        "| `train_fn.item_embedding_dim` | `128` | `128` | Shared |\n"
        "| `train_fn.dropout_rate` | `0.5` | `0.5` | Shared top-level dropout |\n"
        "| `train_fn.user_embedding_norm` | `\"l2_norm\"` | `\"l2_norm\"` | Shared |\n"
        "| `train_fn.learning_rate` | `1e-3` | `1e-3` | Shared |\n"
        "| `train_fn.weight_decay` / `num_warmup_steps` | `0` / `0` | `0` / `0` | Shared |\n"
        "| `train_fn.interaction_module_type` | `\"DotProduct\"` | `\"DotProduct\"` | Shared |\n"
        "| `train_fn.loss_module` / `num_negatives` | `\"SampledSoftmaxLoss\"` / `128` | same | Shared |\n"
        "| `train_fn.sampling_strategy` / `temperature` | `\"local\"` / `0.05` | same | Shared |\n"
        "| `train_fn.item_l2_norm` / `l2_norm_eps` | `True` / `1e-6` | same | Shared |\n"
        "| `train_fn.enable_tf32` | `True` | `True` | Shared |\n"
        "| `train_fn.split_mode` | `\"leave_two_out\"` | `\"leave_two_out\"` | Set identically on both; rerun both models |\n"
        "| SASRec encoder | 4 blocks, 4 heads, FFN 512, ReLU, FFN dropout 0.5 | same | `sasrec_encoder.*` |\n"
        "| FuXi encoder | 4 blocks, 4 heads, dqk/dv 32, chunk 128, linear dropout 0.5 | same | `fuxi_linear_encoder.*` |\n\n"
    )
    report.write(
        "Recommended shared Gin bindings to add/verify in **both** configs:\n\n"
        "```gin\n"
        "train_fn.max_sequence_length = 1024\n"
        "train_fn.num_epochs = 151\n"
        "train_fn.local_batch_size = 8\n"
        "train_fn.accumulation_steps = 8\n"
        "train_fn.item_embedding_dim = 128\n"
        "train_fn.dropout_rate = 0.5\n"
        "train_fn.user_embedding_norm = \"l2_norm\"\n"
        "train_fn.learning_rate = 1e-3\n"
        "train_fn.weight_decay = 0\n"
        "train_fn.num_warmup_steps = 0\n"
        "train_fn.interaction_module_type = \"DotProduct\"\n"
        "train_fn.loss_module = \"SampledSoftmaxLoss\"\n"
        "train_fn.num_negatives = 128\n"
        "train_fn.sampling_strategy = \"local\"\n"
        "train_fn.temperature = 0.05\n"
        "train_fn.item_l2_norm = True\n"
        "train_fn.l2_norm_eps = 1e-6\n"
        "train_fn.enable_tf32 = True\n"
        "train_fn.split_mode = \"leave_two_out\"\n"
        "```\n\n"
        "Then set `train_fn.random_seed` to the same value in each model pair "
        "(repeat with 7, 42, and 100). Keep `train_fn.main_module` and encoder "
        "bindings architecture-specific: SASRec uses `sasrec_encoder.*`; "
        "FuXi-Linear uses `fuxi_linear_encoder.*`. The existing "
        "`configs/kuairand-27k/linear-4b-l1024-b64x2.gin` currently says "
        "`max_sequence_length = 512` and `num_epochs = 101`; correct those "
        "before using it for the 1024-length, 151-epoch comparison. The "
        "KuaiRec linear config already has length 1024 but uses 101 epochs.\n"
    )


def add_training_time_report(report, results):
    timed_runs = []
    missing_err = 0
    for result in results:
        log_path = Path(result["File"])
        runtime = parse_err_runtime(
            log_path.with_suffix(".err"), result["EpochsCompleted"]
        )
        if runtime is None:
            missing_err += 1
            continue
        timed_runs.append({**result, **runtime})

    report.write("# End-to-end training runtime from `.err` files\n\n")
    report.write(
        "Elapsed time is read from the completed tqdm epoch bar in the matching "
        "`.err` file. It covers the training loop plus epoch evaluation; it is "
        "not training-only GPU time. Seconds/epoch is tqdm's average over the "
        "run. Hardware contention, worker count, and other system load can "
        "affect these measurements.\n\n"
    )
    report.write(
        "| Dataset | Length | Model | Seed | Epochs | Total elapsed | "
        "Seconds/epoch | `.err` file |\n"
    )
    report.write("|---|---:|---|---:|---:|---:|---:|---|\n")
    for result in timed_runs:
        dataset, length = dataset_and_length(result["Model"])
        architecture = architecture_name(result["Model"]) or "Other"
        seed = result["Seed"] if result["Seed"] is not None else "unknown"
        elapsed = format_duration(result["ElapsedSeconds"])
        err_path = Path(result["File"]).with_suffix(".err")
        report.write(
            f"| {dataset} | {length or '—'} | {architecture} | {seed} | "
            f"{result['EpochsCompleted']} | {elapsed} | "
            f"{result['SecondsPerEpoch']:.2f} | `{err_path}` |\n"
        )

    report.write(
        f"\nMatched {len(timed_runs)} completed run(s) to `.err` timing; "
        f"{missing_err} had no matching complete epoch bar.\n\n"
    )
    report.write("## SASRec vs FuXi-Linear runtime by dataset\n\n")
    report.write(
        "Runtime difference uses mean seconds/epoch: "
        "`(FuXi-Linear - SASRec) / SASRec × 100`; negative means FuXi-Linear "
        "was faster. Total elapsed is included for context and may reflect "
        "different epoch counts.\n\n"
    )
    report.write(
        "| Dataset | Length | SASRec runs | FuXi runs | "
        "SASRec mean total | FuXi mean total | "
        "SASRec sec/epoch | FuXi sec/epoch | Difference |\n"
    )
    report.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")

    groups = defaultdict(lambda: defaultdict(list))
    for result in timed_runs:
        architecture = architecture_name(result["Model"])
        if architecture is None:
            continue
        dataset, length = dataset_and_length(result["Model"])
        groups[(dataset, length)][architecture].append(result)

    for (dataset, length), architectures in sorted(
        groups.items(), key=lambda entry: (entry[0][0], entry[0][1] or 0)
    ):
        sasrec_runs = architectures.get("SASRec", [])
        fuxi_runs = architectures.get("FuXi-Linear", [])
        if not sasrec_runs or not fuxi_runs:
            report.write(
                f"| {dataset} | {length or '—'} | {len(sasrec_runs)} | "
                f"{len(fuxi_runs)} | — | — | — | — | "
                "Not comparable (missing architecture) |\n"
            )
            continue

        sasrec_seconds = mean(run["SecondsPerEpoch"] for run in sasrec_runs)
        fuxi_seconds = mean(run["SecondsPerEpoch"] for run in fuxi_runs)
        difference = (
            (fuxi_seconds - sasrec_seconds) / sasrec_seconds * 100
            if sasrec_seconds
            else None
        )
        difference_text = f"{difference:+.2f}%" if difference is not None else "n/a"
        report.write(
            f"| {dataset} | {length or '—'} | {len(sasrec_runs)} | "
            f"{len(fuxi_runs)} | "
            f"{format_duration(mean(run['ElapsedSeconds'] for run in sasrec_runs))} | "
            f"{format_duration(mean(run['ElapsedSeconds'] for run in fuxi_runs))} | "
            f"{sasrec_seconds:.2f} | {fuxi_seconds:.2f} | {difference_text} |\n"
        )


def format_duration(seconds):
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Tabulate completed training logs from the current directory and logs/."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=(
            "Directories or .log files to scan "
            "(default: current directory and ./logs)."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Minimum number of distinct epoch evaluations required (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("kuai_comparison_report.md"),
        help="Markdown report output path (default: ./kuai_comparison_report.md).",
    )
    parser.add_argument(
        "--time-output",
        type=Path,
        default=Path("training_time_report.md"),
        help="Runtime report path (default: ./training_time_report.md).",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    paths = args.paths or [Path.cwd(), Path.cwd() / "logs"]
    log_files = find_log_files(paths)
    if not log_files:
        parser.error(
            "No .log files found in: "
            + ", ".join(str(path.resolve()) for path in paths)
        )
        return

    results = []
    incomplete_count = 0
    for log_file in log_files:
        result = parse_log_file(log_file)
        if (
            result is None
            or result["EpochsCompleted"] < args.epochs
            or not result["TrainingComplete"]
        ):
            incomplete_count += 1
            continue
        results.append(result)

    report = io.StringIO()
    add_run_table(report, results, args.epochs)
    report.write(
        f"Scanned **{len(log_files)}** logs; excluded **{incomplete_count}** "
        "incomplete, unparseable, or below-threshold logs.\n\n"
    )
    if not results:
        report.write("No completed runs found.\n")

    add_architecture_comparison(report, results)
    add_gin_parameter_table(report)
    add_seed_report(report, results)

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.getvalue(), encoding="utf-8")
    time_report = io.StringIO()
    add_training_time_report(time_report, results)
    time_output_path = args.time_output.resolve()
    time_output_path.parent.mkdir(parents=True, exist_ok=True)
    time_output_path.write_text(time_report.getvalue(), encoding="utf-8")
    print(f"Reports written to {output_path} and {time_output_path}")


if __name__ == "__main__":
    main()
