# Hardware: what the jobs need

The numbers are those of the study's workstation: i5-12600K (16 threads), 62 GB of RAM, one RTX 3090 with 24 GB at a 230 W power cap, NVMe. On other hardware `checks/perfcheck.sh` and `checks/smoke.sh` take the same measurements.

## The jobs

Everything that touches the agent runs inside the image. Nothing runs on a bare host.

| Job | Compute | Duration | Writes | Reads |
|---|---|---|---|---|
| Training (`study/jobs/train.sh`) | 1 GPU, GPU-bound. 4 environment processes on the CPU (DMLab renders in software, so DMLab runs are CPU-heavy too) | 17 to 25 h for a 6M-step Pin Pad run, 40 h for DMLab, 44 h for Walker. Not resumable | a run folder of 27 to 29 GB for Pin Pad, 51 GB for Walker, 55 GB for DMLab: kept checkpoints of 0.2 GB each, goal logs of 12 to 14 GB (26 GB for Walker and DMLab), tfevents of 2 GB (13 GB for Walker, 18 GB for DMLab) | the image and the code |
| Experiment A (`study/jobs/eval_a.sh`) | 1 GPU, one job per kept checkpoint. A Pin Pad job holds about 7.4 GB of GPU memory, so three run at a time on 24 GB (four fill it). RAM per job: Pin Pad 12 GB, Walker 16 GB, DMLab 20 GB | per checkpoint: Pin Pad 4 min alone and 7 min three at a time, Walker 11 min, DMLab 17 min | tables and goal arrays, 60 to 250 MB per checkpoint. The arrays grow with the number of goal switches in an episode | one kept checkpoint, `args.txt`, the goal logs up to the checkpoint |
| Experiment B (`study/jobs/eval_b.sh`) | goal log metrics: CPU. DMLab position rollouts: 1 GPU | rollouts: 7 s per episode | tables, and rollout episodes of 1.4 GB for the 48 checkpoints of a DMLab run | goal logs, and for rollouts the kept checkpoints |

One training run per GPU: the trainer uses exactly one GPU, and two runs on one card contend for compute and memory. Experiment A jobs are the exception and run side by side.

## Floor per training run

| Resource | Per run | Why |
|---|---|---|
| GPU memory | 24 GB cards were used. Nine of the study's runs peaked at 8.2 to 8.7 GiB, two on rented machines at 18.6 and 19.1 GiB | the agent takes what it needs (`tf.growth` is on) |
| GPU architecture | compute capability 7.0 to 8.x | the image's TensorFlow 2.9 carries kernels up to sm_75 and PTX for compute_80. cuDNN 8.1 predates newer generations. `checks/smoke.sh` tells whether a newer card works |
| Driver | 450 or newer on the host | CUDA 11.2 in the image |
| GPU rendering | Walker needs EGL on the GPU. A GPU slice without graphics support (MIG) cannot run it | MuJoCo renders through EGL |
| RAM | every machine used had 62 GB or more. On the rented machines the memory in use rose by 31 to 41 GB during a run, and by 63 GB in one run | the replay holds up to 1e6 steps in memory, plus TensorFlow and the environment processes |
| Disk | the run folder above plus the replay buffers, at most 12 GB of images | the replay is written to the run folder while the run trains |
| Network | the image pull (about 8 GB) at start, results out at the end | a run reads nothing while it trains |

## Reference values of the machine check

`checks/perfcheck.sh` inside the image. With `PERF_MIN_*` set it fails below a minimum. Without, it records.

| Measurement | Workstation | Suggested minimum (about half) |
|---|---|---|
| `env_pinpad_sps` (Pin Pad Three, one process) | 4839 | 2500 |
| `env_dmlab_sps` (DMLab Goals Small, software renderer) | 509 | 250 |
| `env_walker_sps` (Walker Walk, MuJoCo EGL) | 602 | 300 |
| `gpu_fp16_tflops` (8192x8192 fp16 matmul) | 52.9 | 30 |
| `disk_write_mbs` (1 GB, fsync) | 2400 | 300 |
| `cpu_matmul_gflops` (2048x2048 fp32, all cores) | 656 | informational |
| `cpu_single_mops` (pure-Python loop, one core) | 23.6 | informational. XLA compiles on one core |

The machine check does not predict the training `fps`, which is what counts. The smoke measures it.

## Reference values of the smoke

`checks/smoke.sh` (`summary.txt` of the run):

| Value | Workstation |
|---|---|
| `minutes_to_training` (prefill and XLA compilation) | 19 |
| `fps_first` | 86.8 |
| `fps_settled` (median of the last three log points) | 93.1 |
| `gpu_peak_memory_mib` | 8448 |
| whole smoke | 38 minutes |

The four Pin Pad runs on rented machines with an uncapped RTX 3090 trained at 69, 93, 100 and 103 fps (median of a run's log points). The smoke's episodes are 100 steps long, so its fps compares machines. A full run has longer episodes. Hours per run are the minutes to training plus steps divided by fps.
