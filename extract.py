#!/usr/bin/env python3
"""Audit FuXi-Linear / SASRec experiment logs with conservative inference.

Scans ROOT/*.log and ROOT/logs/*.log, plus matching .err files.

Outputs under ROOT/audit_output_v2/:
  runs.csv             one row per log, including provenance/confidence flags
  metrics.csv          selected epoch/final-test summary metrics only
  metric_candidates.csv metric-bearing lines that need manual classification
  configs.json         extracted config assignments, commands and evidence
  report.txt           concise human-readable summary

Important: this is a log auditor, not a SLURM job-history or source-version
forensics tool. A log cannot prove which source tree a job executed unless the
job records a commit/hash or effective runtime configuration. See the report
flags and KNOWN_RUN_OVERRIDES below.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path('/home/quaye/fuxi-linear-it')
OUTPUT = ROOT / 'audit_output_v2'
DEFAULT_SEED = 42  # repository convention; only an assumption if not logged
DEFAULT_SPLIT_MODE = 'legacy'
DEFAULT_EVALUATION_IMPLEMENTATION = 'FuXi-Linear default'

# Corrections established by the user from job-submission/source-version history.
# This run was intended to use seed 42, but the submitted job executed the code
# version containing seed 7. Keep intended and effective seeds separate.
KNOWN_RUN_OVERRIDES = {
    'sas_amzn_bty_334467': {
        'intended_seed': 42,
        'effective_seed': 7,
        'run_validity': 'invalid_wrong_code_version',
        'user_note': 'Seed-42 job executed code configured with seed 7 due to SLURM source-versioning workflow.',
    },
}

DATASET_ALIASES = {
    'Amazon Beauty': ['amazon beauty', 'amzn_bty', 'amzn-bty', 'amazon_beauty', 'amzn-beauty'],
    'Amazon Books': ['amazon books', 'amzn_books', 'amzn-books'],
    'KuaiRand-27K': ['kuairand-27k', 'kuairand_27k', 'kuairand-pure', 'kuairand_pure'],
    'KuaiRand-1K': ['kuairand-1k', 'kuairand_1k'],
    'KuaiRec': ['kuairec', 'kuai_rec'],
    'MovieLens-20M': ['ml-20m', 'ml_20m', 'movielens'],
}
MODEL_ALIASES = {
    'FuXi-Linear': ['fuxi-linear', 'fuxi_linear', 'fuxilinear'],
    'SASRec': ['sasrec'],
    'LinRec': ['linrec'],
}
METRIC_PATTERNS = {
    'ndcg10': r'NDCG@10\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'ndcg50': r'NDCG@50\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'hr10': r'HR@10\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'hr50': r'HR@50\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'mrr': r'\bMRR\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'recall10': r'Recall@10\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'recall50': r'Recall@50\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'precision10': r'Precision@10\s*[:=]?\s*([0-9]*\.?[0-9]+)',
    'auc': r'\bAUC\s*[:=]?\s*([0-9]*\.?[0-9]+)',
}
INTERESTING_CONFIG_TERMS = (
    'max_sequence_length', 'sequence_length', 'max_seq_len', 'max_history_length',
    'embedding_dim', 'item_embedding_dim', 'hidden_size', 'num_layers', 'num_heads',
    'dropout', 'learning_rate', 'weight_decay', 'batch_size', 'eval_batch_size',
    'num_epochs', 'random_seed', 'seed', 'eval_interval', 'full_eval_every_n',
    'num_negatives', 'temperature', 'loss_module', 'sampling_strategy', 'main_module',
    'split_mode', 'chronological', 'ignore_last_n', 'top_k_method', 'gr_output_length',
    'eval_user_max_batch_size',
)


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors='replace')
    except OSError:
        return ''


def unique(values):
    out, seen = [], set()
    for value in values:
        value = str(value).strip()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def write_csv(path: Path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def discover_logs(root: Path):
    paths = list(root.glob('*.log')) + list((root / 'logs').glob('*.log'))
    return sorted(set(p.resolve() for p in paths))


def find_matching_err(log_path: Path, root: Path):
    for path in (log_path.with_suffix('.err'), root / 'logs' / (log_path.stem + '.err'), root / (log_path.stem + '.err')):
        if path.exists():
            return path
    return None


def infer_entity(text: str, filename: str, aliases: dict):
    combined = (filename + '\n' + text).lower()
    matches = [name for name, patterns in aliases.items() if any(p in combined for p in patterns)]
    if len(matches) == 1:
        return matches[0], 'inferred_from_name_or_log'
    if len(matches) > 1:
        return '; '.join(matches), 'ambiguous'
    return 'unknown', 'not_found'


def infer_seed(text: str):
    # Prefer runtime/config-style values. This does not identify a submitted job's
    # intended seed if the source/config was changed before the job started.
    patterns = [
        r'\brandom_seed\s*[:=]\s*[\'\"]?(\d+)',
        r'\bmanual_seed\s*\(?\s*(\d+)',
        r'\bseed\s*[:=]\s*[\'\"]?(\d+)',
        r'--seed(?:=|\s+)(\d+)',
    ]
    found = []
    for pattern in patterns:
        found.extend(re.findall(pattern, text, flags=re.IGNORECASE))
    found = unique(found)
    if len(found) == 1:
        return int(found[0]), 'explicit_log_value'
    if len(found) > 1:
        return '', 'conflicting_log_values:' + ';'.join(found)
    return DEFAULT_SEED, 'assumed_repository_default_not_verified_in_log'


def infer_split_configuration(text: str):
    explicit = unique(re.findall(r'\bsplit_mode\s*[:=]\s*[\'\"]?([a-zA-Z0-9_-]+)', text, re.I))
    cache_lto = bool(re.search(r'leave_two_out', text, re.I))
    checkpoint_reload = bool(re.search(r'loaded best validation checkpoint', text, re.I))
    final_test_marker = bool(re.search(r'test metrics using best validation checkpoint|test_best_valid_epoch', text, re.I))
    paired_test_evidence = checkpoint_reload and final_test_marker

    if len(explicit) == 1:
        mode, source = explicit[0].lower(), 'explicit_log'
    elif len(explicit) > 1:
        mode, source = ';'.join(explicit), 'ambiguous_explicit_log'
    elif cache_lto:
        mode, source = 'leave_two_out', 'inferred_from_cache_path_or_log_marker'
    elif paired_test_evidence:
        # In the user's supplied train.py, this final-test block is guarded by
        # split_mode == leave_two_out. The paired markers are therefore strong evidence.
        mode, source = 'leave_two_out', 'inferred_from_validation_checkpoint_and_final_test_block'
    else:
        mode, source = DEFAULT_SPLIT_MODE, 'assumed_repository_default_not_confirmed_in_log'

    if mode == 'legacy':
        split_type, train_n, valid_n, test_n, eval_part = 'legacy_single_holdout', 1, None, None, 'heldout_eval'
    elif mode == 'leave_two_out':
        split_type, train_n, valid_n, test_n, eval_part = 'three_way_train_validation_test', 2, 1, 0, 'validation'
    else:
        split_type, train_n, valid_n, test_n, eval_part = 'unknown_or_other', None, None, None, 'unknown'

    chrono = unique(re.findall(r'\bchronological\s*[:=]\s*(True|False)', text, re.I))
    if len(chrono) == 1:
        chronological, chrono_source = chrono[0].lower() == 'true', 'explicit_log'
    elif len(chrono) > 1:
        chronological, chrono_source = 'ambiguous', 'conflicting_log_values'
    else:
        chronological, chrono_source = 'unknown', 'not_logged'

    evidence = []
    for n, line in enumerate(text.splitlines(), 1):
        if re.search(r'split_mode|leave_two_out|ignore_last_n|loaded best validation checkpoint|test metrics using best validation checkpoint|test_best_valid_epoch', line, re.I):
            evidence.append({'line': n, 'text': line.strip()})
    return {
        'split_mode': mode, 'split_mode_source': source, 'split_type': split_type,
        'train_ignore_last_n': train_n, 'valid_ignore_last_n': valid_n,
        'test_ignore_last_n': test_n, 'evaluation_partition': eval_part,
        'chronological': chronological, 'chronological_source': chrono_source,
        'cache_leave_two_out_marker': cache_lto,
        'checkpoint_reload_marker': checkpoint_reload,
        'final_test_marker': final_test_marker,
        'split_evidence': evidence[:100],
    }


def infer_evaluation_implementation(text: str):
    # Broad words such as "custom evaluation" can be false positives. Keep this
    # conservative: only explicit named evidence changes the default classification.
    patterns = [r'evaluation implementation\s*[:=]\s*([\w -]+)', r'evaluator\s*[:=]\s*([\w.]+)']
    vals = []
    for p in patterns:
        vals.extend(re.findall(p, text, re.I))
    vals = unique(vals)
    if len(vals) == 1:
        return vals[0].strip(), 'explicit_log'
    if len(vals) > 1:
        return 'ambiguous', 'conflicting_log_values'
    return DEFAULT_EVALUATION_IMPLEMENTATION, 'assumed_repository_default_not_verified_in_log'


def strip_log_prefix(line: str):
    # Remove common logging prefixes before attempting to parse Gin assignments.
    return re.sub(r'^\s*(?:(?:INFO|DEBUG|WARNING|ERROR):[^:]*:\s*|\[[^]]+\]\s*)+', '', line).strip()


def extract_config_assignments(text: str, source='log'):
    assignments = []
    # Gin keys are usually dotted selectors. Requiring a dotted key avoids parsing
    # timestamps, INFO:root, and arbitrary prose as configuration assignments.
    gin_re = re.compile(r'^([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+)\s*=\s*(.*?)\s*$')
    cli_re = re.compile(r'(--(?:gin_file|gin_config|gin_bindings|seed|config)[\w.-]*)(?:=|\s+)(\S.*)$')
    simple_re = re.compile(r'^(split_mode|chronological|random_seed|seed|batch_size|learning_rate|weight_decay|max_sequence_length)\s*=\s*(.*?)\s*$')
    for n, raw in enumerate(text.splitlines(), 1):
        line = strip_log_prefix(raw)
        if not line or line.startswith('#'):
            continue
        m = gin_re.match(line) or simple_re.match(line) or cli_re.match(line)
        if m:
            assignments.append({'source': source, 'line': n, 'key': m.group(1).strip(), 'value': m.group(2).strip(), 'raw': raw.strip()})
    return assignments



def referenced_gin_files(text: str, root: Path):
    """Find Gin files explicitly referenced by a logged command/config message."""
    refs = []
    patterns = [
        r'--gin_file(?:=|\s+)([^\s,;]+)',
        r'(?:gin|config) file\s*[:=]\s*[\'\"]?([^\'\"\s,;]+\.gin)',
        r'parse_config_file\s*\(\s*[\'\"]([^\'\"]+\.gin)',
    ]
    for pattern in patterns:
        refs.extend(re.findall(pattern, text, re.I))
    resolved = []
    for ref in unique(refs):
        candidate = Path(ref).expanduser()
        options = [candidate] if candidate.is_absolute() else [root / candidate, root / 'configs' / candidate.name]
        for option in options:
            if option.is_file():
                resolved.append(option.resolve())
                break
    return unique(resolved)


def interesting_config(assignments):
    out = {}
    for a in assignments:
        key = a['key'].split('.')[-1]
        if any(term in key.lower() for term in INTERESTING_CONFIG_TERMS):
            out.setdefault(key, []).append({'line': a['line'], 'value': a['value']})
    return out


def extract_commands(text: str):
    cmds = []
    for line in text.splitlines():
        s = strip_log_prefix(line)
        if s.startswith(('python ', 'python3 ', 'sbatch ', 'srun ', 'CUDA_VISIBLE_DEVICES')):
            cmds.append(s)
    return unique(cmds)


def infer_epoch(line: str):
    for p in (r'\bepoch\s*[:=]?\s*(\d+)', r'\bep\s*(\d+)\b'):
        m = re.search(p, line, re.I)
        if m:
            return int(m.group(1))
    return None


def parse_metric_values(line: str):
    vals = {}
    for name, pattern in METRIC_PATTERNS.items():
        m = re.search(pattern, line, re.I)
        if m:
            try:
                vals[name] = float(m.group(1))
            except ValueError:
                pass
    return vals


def classify_metric_line(line: str, split_mode: str):
    low = line.lower()
    if 'test metrics using best validation checkpoint' in low or 'test_best_valid_epoch' in low:
        return 'test_final', 'strong_final_test_marker'
    if 'test' in low and ('metric' in low or 'ndcg' in low or 'hr@' in low):
        return 'test_candidate', 'test_word_without_checkpoint_marker'
    if any(x in low for x in ('batch', 'batch_idx', 'batch_id', 'user_id', 'per-user', 'per user', 'step=')):
        return 'candidate_excluded_batch_or_instance', 'batch_or_instance_context'
    epoch = infer_epoch(line)
    has_eval_context = any(x in low for x in ('validation', 'valid', 'evaluation', 'eval'))
    summary_context = any(x in low for x in ('average', 'overall', 'summary', 'results', 'metrics using', 'evaluation at'))
    if epoch is not None and has_eval_context and (summary_context or len(parse_metric_values(line)) >= 3):
        if split_mode == 'legacy':
            return 'legacy_heldout_eval', 'epoch_evaluation_summary_legacy_assumption'
        return 'validation', 'epoch_validation_summary'
    return 'unclassified_candidate', 'metric_line_lacks_reliable_summary_context'


def extract_metrics(text: str, run_id: str, split_mode: str):
    selected, candidates, seen = [], [], set()
    for n, line in enumerate(text.splitlines(), 1):
        vals = parse_metric_values(line)
        if not vals:
            continue
        part, reason = classify_metric_line(line, split_mode)
        row = {'run_id': run_id, 'line': n, 'epoch': infer_epoch(line), 'partition': part,
               'classification_reason': reason, **vals, 'raw_line': line.strip()}
        # Avoid duplicated distributed-rank copies of the same summary.
        fingerprint = (part, row['epoch'], tuple(sorted(vals.items())))
        if part in ('test_final', 'validation', 'legacy_heldout_eval'):
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            selected.append(row)
        else:
            candidates.append(row)
    return selected, candidates


def checkpoint_evidence(text: str):
    best = unique(re.findall(r'best_validation_epoch\s*[:=]\s*(\d+)', text, re.I))
    if not best:
        best = unique(re.findall(r'best validation checkpoint from epoch\s+(\d+)', text, re.I))
    best_epoch = int(best[0]) if len(best) == 1 else (';'.join(best) if best else '')
    reload = bool(re.search(r'loaded best validation checkpoint', text, re.I))
    final_marker = bool(re.search(r'test metrics using best validation checkpoint', text, re.I))
    test_marker = final_marker or bool(re.search(r'test_best_valid_epoch', text, re.I))
    selection_metric = 'HR@10' if re.search(r'best.*validation.*HR@10|best_validation_hr_10', text, re.I) else ''
    evidence = [{'line': n, 'text': line.strip()} for n, line in enumerate(text.splitlines(), 1)
                if any(k in line.lower() for k in ('best validation', 'best_validation', 'loaded best', 'test metrics', 'test_best_valid_epoch'))]
    return {'best_validation_epoch': best_epoch, 'checkpoint_selection_metric': selection_metric,
            'best_checkpoint_reload_detected': reload, 'final_test_marker_detected': final_marker,
            'test_evaluation_detected': reload and test_marker, 'checkpoint_test_evidence': evidence[:100]}


def epoch_range(text: str):
    es = [e for line in text.splitlines() if (e := infer_epoch(line)) is not None]
    return (min(es), max(es)) if es else ('', '')


def inspect_err(path):
    if not path:
        return {'error_file': '', 'error_clues': []}
    txt = read_text(path)
    keys = ('traceback', 'exception', 'out of memory', 'oom-kill', 'killed', 'cancelled', 'failed')
    clues = [x.strip() for x in txt.splitlines() if any(k in x.lower() for k in keys)]
    return {'error_file': str(path), 'error_clues': clues[-30:]}


def classify_run_type(text: str, first_epoch, last_epoch, model: str, dataset: str):
    low = text.lower()
    training_markers = ('training started', 'start training', 'train epoch', 'training epoch', 'optimizer', 'loss:')
    if first_epoch != '' and last_epoch != '' and any(k in low for k in training_markers):
        return 'training_run'
    if first_epoch != '' and last_epoch != '':
        return 'probable_training_run'
    if any(k in low for k in ('dataset diagnostic', 'datasetdiag', 'preparing dataset', 'exp_parse', 'dry run')):
        return 'diagnostic_or_preparation'
    if model != 'unknown' or dataset != 'unknown':
        return 'experiment_log_unconfirmed'
    return 'unknown_log'


def audit_one(path: Path, root: Path):
    text = read_text(path)
    run_id = path.stem
    dataset, ds_source = infer_entity(text, path.name, DATASET_ALIASES)
    model, model_source = infer_entity(text, path.name, MODEL_ALIASES)
    seed, seed_source = infer_seed(text)
    split = infer_split_configuration(text)
    evaluation_impl, evaluation_source = infer_evaluation_implementation(text)
    ckpt = checkpoint_evidence(text)
    assignments = extract_config_assignments(text, source=str(path))
    gin_paths = referenced_gin_files(text, root)
    for gin_path in gin_paths:
        assignments.extend(extract_config_assignments(read_text(gin_path), source=str(gin_path)))
    first_epoch, last_epoch = epoch_range(text)
    run_type = classify_run_type(text, first_epoch, last_epoch, model, dataset)
    metrics, metric_candidates = extract_metrics(text, run_id, split['split_mode'])
    err = inspect_err(find_matching_err(path, root))

    override = KNOWN_RUN_OVERRIDES.get(run_id, {})
    intended_seed = override.get('intended_seed', '')
    effective_seed = override.get('effective_seed', seed)
    validity = override.get('run_validity', 'needs_review')
    if not override and seed_source == 'explicit_log_value':
        validity = 'seed_logged_but_source_version_not_verified'
    elif not override and seed_source.startswith('conflicting'):
        validity = 'invalid_or_ambiguous_seed'
    elif not override:
        validity = 'seed_not_verified_from_log'

    # A test evaluation is only marked as LTO when the paired checkpoint-reload
    # and final-test evidence exists, or an explicit cache marker is present.
    if split['split_mode'] == 'leave_two_out' and not ckpt['test_evaluation_detected']:
        validity += ';check_lto_test_completion'

    run = {
        'run_id': run_id, 'log_file': str(path), 'log_size_bytes': path.stat().st_size,
        'run_type': run_type, 'model': model, 'model_source': model_source,
        'dataset': dataset, 'dataset_source': ds_source,
        'intended_seed': intended_seed, 'effective_seed': effective_seed,
        'seed_source': seed_source, 'run_validity': validity,
        'split_mode': split['split_mode'], 'split_mode_source': split['split_mode_source'],
        'split_type': split['split_type'], 'train_ignore_last_n': split['train_ignore_last_n'],
        'valid_ignore_last_n': split['valid_ignore_last_n'], 'test_ignore_last_n': split['test_ignore_last_n'],
        'evaluation_partition': split['evaluation_partition'], 'chronological': split['chronological'],
        'chronological_source': split['chronological_source'],
        'evaluation_implementation': evaluation_impl, 'evaluation_implementation_source': evaluation_source,
        'checkpoint_selection_metric': ckpt['checkpoint_selection_metric'],
        'best_validation_epoch': ckpt['best_validation_epoch'],
        'best_checkpoint_reload_detected': ckpt['best_checkpoint_reload_detected'],
        'test_evaluation_detected': ckpt['test_evaluation_detected'],
        'first_epoch': first_epoch, 'last_epoch': last_epoch,
        'config_assignment_count': len(assignments), 'error_clue_count': len(err['error_clues']),
        'error_file': err['error_file'],
    }
    details = {
        'run': run, 'config_assignments': assignments,
        'config_values_of_interest': interesting_config(assignments),
        'split_configuration': split, 'checkpoint_and_test_evidence': ckpt,
        'commands': extract_commands(text), 'referenced_gin_files': [str(p) for p in gin_paths], 'error_info': err,
        'user_override': override,
    }
    return run, details, metrics, metric_candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.output or (root / 'audit_output_v2')).resolve()
    out.mkdir(parents=True, exist_ok=True)

    paths = discover_logs(root)
    runs, details, metrics, candidates = [], {}, [], []
    for path in paths:
        run, detail, selected, maybe = audit_one(path, root)
        runs.append(run)
        details[run['run_id']] = detail
        metrics.extend(selected)
        candidates.extend(maybe)

    run_fields = list(runs[0].keys()) if runs else ['run_id']
    metric_fields = ['run_id', 'line', 'epoch', 'partition', 'classification_reason',
                     'ndcg10', 'ndcg50', 'hr10', 'hr50', 'mrr', 'recall10', 'recall50',
                     'precision10', 'auc', 'raw_line']
    write_csv(out / 'runs.csv', runs, run_fields)
    write_csv(out / 'metrics.csv', metrics, metric_fields)
    write_csv(out / 'metric_candidates.csv', candidates, metric_fields)
    (out / 'configs.json').write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')

    train_runs = [r for r in runs if r['run_type'] in ('training_run', 'probable_training_run')]
    lines = ['EXPERIMENT LOG AUDIT V2', '=' * 72,
             f'Repository: {root}', f'Log files found: {len(paths)}',
             f'Probable/training logs: {len(train_runs)}',
             f'Diagnostic/preparation/unknown logs: {len(runs) - len(train_runs)}', '',
             'SPLIT MODE COUNTS (all logs)', '-' * 72]
    for k, v in Counter(r['split_mode'] + ' [' + r['split_mode_source'] + ']' for r in runs).items():
        lines.append(f'{k}: {v}')
    lines += ['', 'MODEL / DATASET COUNTS (probable/training logs only)', '-' * 72]
    for (m, d), n in Counter((r['model'], r['dataset']) for r in train_runs).items():
        lines.append(f'{m} | {d}: {n}')
    lines += ['', 'RUN REVIEW FLAGS', '-' * 72]
    for r in runs:
        flags = []
        if r['run_type'] not in ('training_run', 'probable_training_run'):
            flags.append(r['run_type'])
        if r['model'] == 'unknown': flags.append('model unknown')
        if r['dataset'] == 'unknown': flags.append('dataset unknown')
        if r['seed_source'] != 'explicit_log_value': flags.append('effective seed not explicitly verified')
        if r['split_mode_source'].startswith('assumed'): flags.append('split mode assumed default')
        if r['chronological'] == 'unknown': flags.append('chronological setting not logged')
        if 'invalid' in r['run_validity']: flags.append(r['run_validity'])
        if r['error_clue_count']: flags.append('inspect .err clues (not automatically a failed run)')
        if flags: lines.append(f"{r['run_id']}: " + '; '.join(flags))
    lines += ['', 'METRIC EXTRACTION', '-' * 72,
              f'Selected summary metric rows: {len(metrics)}',
              f'Unclassified/test-candidate metric rows for review: {len(candidates)}',
              'Only selected epoch summaries and explicit final-test markers are in metrics.csv.',
              'Inspect metric_candidates.csv before deciding whether any omitted format is a valid summary.',
              '', 'IMPORTANT LIMITATIONS', '-' * 72,
              '1. A log cannot prove which source-code version a SLURM job executed unless it records a commit/hash or equivalent provenance.',
              '2. Missing seed is shown as the repository default assumption, not as verified runtime evidence.',
              '3. An explicit final-test marker plus checkpoint reload is treated as strong LTO evidence because the supplied train.py guards that block on leave_two_out.',
              '4. Metric-line filtering is conservative; review metric_candidates.csv against any unusual epoch-summary format.',
              '5. Error clues are review flags, not proof that a run failed.']
    (out / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nWrote audit outputs to: {out}')

if __name__ == '__main__':
    main()
