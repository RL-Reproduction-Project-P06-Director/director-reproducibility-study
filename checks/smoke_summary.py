"""The summary of a smoke run (smoke.sh): one line per fact, read from the run folder.

Usage: python3 smoke_summary.py <run folder> <perfcheck status> <train status> <eval status>

Prints (smoke.sh writes it to <run folder>/summary.txt):
  the exit status of the three steps;
  minutes_to_training   from the start of the trainer until the GPU stays busy training:
                        the prefill and the XLA compilation, at the one-minute resolution
                        of gpu_health.csv;
  fps_first, fps_settled  the first fps the trainer logged and the median of the last three
                        (it logs one every 10k steps, so the last three cover about five
                        minutes on an RTX 3090);
  gpu_peak_memory_mib   the largest memory.used in gpu_health.csv;
  the machine numbers of perf.txt, and whether Walker rendered on the GPU: libEGL warnings
  in the machine check mean MuJoCo fell back to a slow renderer.

Runs under the image's Python 3.8, standard library only.
"""

import csv
import datetime
import json
import pathlib
import re
import statistics
import sys

BUSY_PERCENT = 50  # GPU utilization from which a sample counts as training
BUSY_SAMPLES = 3  # in a row: the prefill shows single busy samples before the compilation
PERF_KEYS = [
    'cpu_model',
    'cpu_single_mops',
    'cpu_matmul_gflops',
    'env_pinpad_sps',
    'env_dmlab_sps',
    'env_walker_sps',
    'gpu_fp16_tflops',
    'disk_write_mbs',
]


def number(text):
    """The leading number of a csv field such as ' 92 %' or ' 8412 MiB'."""
    return float(text.split()[0])


def gpu_samples(run):
    """(time, utilization percent, memory MiB) per row of gpu_health.csv; unreadable rows
    (a failed query) are left out."""
    samples = []
    with (run / 'gpu_health.csv').open() as file:
        for row in csv.DictReader(file):
            try:
                time = datetime.datetime.strptime(row['timestamp'], '%Y/%m/%d %H:%M:%S.%f')
                samples.append((time, number(row['utilization.gpu']), number(row['memory.used'])))
            except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                continue
    return samples


def minutes_to_training(samples):
    """Minutes from the first sample to the first of BUSY_SAMPLES busy ones in a row; None if
    the GPU never stayed busy."""
    busy_in_a_row = 0
    for index, (_, utilization, _) in enumerate(samples):
        busy_in_a_row = busy_in_a_row + 1 if utilization >= BUSY_PERCENT else 0
        if busy_in_a_row == BUSY_SAMPLES:
            first_busy_time = samples[index - BUSY_SAMPLES + 1][0]
            return (first_busy_time - samples[0][0]).total_seconds() / 60
    return None


def logged_fps(run):
    """The fps values of metrics.jsonl, in order."""
    values = []
    with (run / 'metrics.jsonl').open() as file:
        for line in file:
            row = json.loads(line)
            if 'fps' in row:
                values.append(row['fps'])
    return values


def perf_values(run):
    """The values of PERF_KEYS in perf.txt, as text; a missing one is absent."""
    text = (run / 'perf.txt').read_text()
    values = {}
    for key in PERF_KEYS:
        pattern = rf'^{key}=(.*)$' if key == 'cpu_model' else rf'\b{key}=([0-9.]+)'
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            values[key] = match.group(1).strip()
    return values


def walker_renders_on_gpu(run):
    errors = run / 'stderr.log'
    return not (errors.exists() and 'libEGL warning' in errors.read_text())


def formatted(value, digits=1):
    return 'none' if value is None else f'{value:.{digits}f}'


def main(run, perfcheck_status, train_status, eval_status):
    run = pathlib.Path(run)
    print(f'smoke {run.name}')
    print(f'perfcheck_exit={perfcheck_status} train_exit={train_status} eval_exit={eval_status}')
    if (run / 'gpu_health.csv').exists():
        samples = gpu_samples(run)
        print(f'minutes_to_training={formatted(minutes_to_training(samples), 0)}')
        peak = max((memory for _, _, memory in samples), default=None)
        print(f'gpu_peak_memory_mib={formatted(peak, 0)}')
    if (run / 'metrics.jsonl').exists():
        fps = logged_fps(run)
        first = fps[0] if fps else None
        settled = statistics.median(fps[-3:]) if len(fps) >= 3 else None
        print(
            f'fps_first={formatted(first)} fps_settled={formatted(settled)} fps_points={len(fps)}'
        )
    if (run / 'perf.txt').exists():
        for key, value in perf_values(run).items():
            print(f'{key}={value}')
        print(f'walker_renders_on_gpu={"yes" if walker_renders_on_gpu(run) else "no"}')


if __name__ == '__main__':
    main(*sys.argv[1:5])
