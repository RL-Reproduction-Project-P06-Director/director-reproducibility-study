"""One measurement per invocation, so a crash in one (MuJoCo, DMLab, CUDA)
cannot take the others down. Prints a single key=value line. Used by perfcheck.sh.
  perfbench.py cpu                 numpy fp32 matmul GFLOPS on the visible cores
  perfbench.py single              pure-Python single-thread speed, million loop ops/s (graph
                                   tracing and XLA compilation run on one core)
  perfbench.py env <name> <task> <steps> [repeat]   environment steps/s, random actions
  perfbench.py gpu                 TensorFlow fp16 matmul TFLOPS on GPU:0
  perfbench.py host                what the rest of the host is doing, over 2 s, before any bench
                                   loads it: busy, low-priority (nice) and steal share of all
                                   CPUs, physical cores fully idle / half busy / fully busy,
                                   current against maximum clock, our CPU quota, host uptime
"""

import glob
import os
import sys
import time

# The key each measurement prints, also used to report a measurement that raised.
RESULT_KEYS = {
    'cpu': 'cpu_matmul_gflops',
    'single': 'cpu_single_mops',
    'gpu': 'gpu_fp16_tflops',
    'host': 'host_busy_pct',
}


def cpu():
    import numpy as np

    size, repeats = 2048, 5
    left = np.random.rand(size, size).astype(np.float32)
    right = np.random.rand(size, size).astype(np.float32)
    left @ right  # warm-up
    start = time.time()
    for _ in range(repeats):
        left @ right
    flops = 2 * size**3 * repeats / (time.time() - start)
    print(f'cpu_matmul_gflops={flops / 1e9:.0f}')


def single():
    table, operations, start = {}, 0, time.time()
    while time.time() - start < 2.0:
        for i in range(20000):
            table[i & 1023] = (i * i) % 7
        operations += 20000
    print(f'cpu_single_mops={operations / (time.time() - start) / 1e6:.2f}')


def env(name, task, steps, repeat=1):
    sys.path.insert(0, '/work/embodied')
    from embodied import envs

    environment = envs.load_single_env(task, size=(64, 64), repeat=repeat)

    def random_action(reset):
        action = {key: space.sample() for key, space in environment.act_space.items()}
        action['reset'] = reset
        return action

    environment.step(random_action(True))
    start = time.time()
    for _ in range(steps):
        observation = environment.step(random_action(False))
        if observation['is_last']:
            environment.step(random_action(True))
    seconds = time.time() - start
    environment.close()
    print(f'env_{name}_sps={steps / seconds:.0f}')


def gpu():
    import tensorflow as tf

    devices = tf.config.list_physical_devices('GPU')
    if not devices:
        print('gpu_tf_devices=0 gpu_fp16_tflops=0')
        return
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    size, repeats = 8192, 10
    with tf.device('/GPU:0'):
        left = tf.random.normal([size, size], dtype=tf.float16)
        right = tf.random.normal([size, size], dtype=tf.float16)
        product = tf.matmul(left, right)
        product.numpy()  # warm-up, and wait for it
        start = time.time()
        for _ in range(repeats):
            product = tf.matmul(left, right)
        product.numpy()
    flops = 2 * size**3 * repeats / (time.time() - start)
    print(f'gpu_tf_devices={len(devices)} gpu_fp16_tflops={flops / 1e12:.1f}')


def cpu_ticks():
    """{cpu index: (busy, nice, steal, total)} from /proc/stat, plus 'all'."""
    ticks = {}
    with open('/proc/stat') as file:
        for line in file:
            if not line.startswith('cpu'):
                break
            name, *fields = line.split()
            fields = [int(field) for field in fields] + [0] * 10
            user, nice, system, idle, iowait, irq, softirq, steal = fields[:8]
            total = sum(fields[:8])
            cpu_index = 'all' if name == 'cpu' else int(name[3:])
            ticks[cpu_index] = (total - idle - iowait, nice, steal, total)
    return ticks


def read_text(path):
    with open(path) as file:
        return file.read().strip()


def physical_cores():
    """The cpu indices of each physical core: hyperthreads share the same core_id in the
    same package."""
    cores = {}
    for topology in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/topology'):
        cpu_index = int(topology.split('/')[-2][3:])
        try:
            core = (read_text(f'{topology}/physical_package_id'), read_text(f'{topology}/core_id'))
        except OSError:
            continue
        cores.setdefault(core, []).append(cpu_index)
    return list(cores.values())


def clock_mhz():
    """The current clock of every cpu, in MHz."""
    clocks = []
    for path in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq'):
        try:
            clocks.append(int(read_text(path)) / 1000)
        except (OSError, ValueError):
            pass
    if not clocks:
        with open('/proc/cpuinfo') as file:
            clocks = [float(line.split(':')[1]) for line in file if line.startswith('cpu MHz')]
    return clocks


def host():
    before = cpu_ticks()
    time.sleep(2.0)
    after = cpu_ticks()

    def share(cpu_index, column):
        """The share of the two seconds a cpu spent in a column of cpu_ticks()."""
        total = max(after[cpu_index][3] - before[cpu_index][3], 1)
        return (after[cpu_index][column] - before[cpu_index][column]) / total

    result = {
        'host_busy_pct': round(100 * share('all', 0), 1),
        'host_nice_pct': round(100 * share('all', 1), 1),
        'host_steal_pct': round(100 * share('all', 2), 2),
    }
    # per physical core: which of its threads were busy more than half of the time
    threads_busy = [
        [
            share(cpu_index, 0) > 0.5
            for cpu_index in core
            if cpu_index in before and cpu_index in after
        ]
        for core in physical_cores()
    ]
    result['phys_cores'] = len(threads_busy)
    result['phys_idle'] = sum(not any(busy) for busy in threads_busy)  # a free core
    # one sibling busy: our thread would share the core
    result['phys_half'] = sum(any(busy) and not all(busy) for busy in threads_busy)
    result['phys_full'] = sum(all(busy) and len(busy) > 0 for busy in threads_busy)
    clocks = clock_mhz()
    if clocks:
        result['mhz_avg'] = round(sum(clocks) / len(clocks))
    try:
        maximum = read_text('/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq')
        result['mhz_max'] = round(int(maximum) / 1000)
    except (OSError, ValueError):
        pass
    try:  # cgroup v2 quota: "<quota> <period>" or "max <period>"
        quota, period = read_text('/sys/fs/cgroup/cpu.max').split()
        result['quota_cores'] = 'none' if quota == 'max' else round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        pass
    result['host_uptime_h'] = round(float(read_text('/proc/uptime').split()[0]) / 3600, 1)
    result['load1'] = os.getloadavg()[0]
    print(' '.join(f'{key}={value}' for key, value in result.items()))


def main():
    measurement = sys.argv[1]
    try:
        if measurement == 'cpu':
            cpu()
        elif measurement == 'single':
            single()
        elif measurement == 'env':
            repeat = int(sys.argv[5]) if len(sys.argv) > 5 else 1
            env(sys.argv[2], sys.argv[3], int(sys.argv[4]), repeat)
        elif measurement == 'gpu':
            gpu()
        elif measurement == 'host':
            host()
    except Exception as error:  # a crash below Python (segfault) is reported by perfcheck.sh
        key = RESULT_KEYS.get(measurement, f'env_{sys.argv[2]}_sps')
        print(f'{key}=0 error={type(error).__name__}: {str(error)[:120]!r}')


if __name__ == '__main__':
    main()
