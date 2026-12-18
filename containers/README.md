# Images

Two images. `director-tf` is the environment, and a workstation mounts the code into it. `director-study` is `director-tf` plus the code, for machines that have nothing but the image.

## `director-tf`

`localhost/director-tf` is the authors' TensorFlow 2.9 environment, rebuilt from their `embodied/Dockerfile` with every package pinned, plus DeepMind Lab. `./build.sh` builds it. The build ends with a self-check on CPU that imports the agent's dependencies and steps a DeepMind Lab level. The image carries only dependencies: `study/run_local.sh` mounts the authors' package at `/work/embodied`, the study code at `/work/study` and the checks at `/work/checks`, and `PYTHONPATH` makes `embodied`, `director` and `wrapper` importable.

- **Base** `tensorflow/tensorflow:2.9.0rc1-gpu`, upstream's image, pinned by digest (TF 2.9.0-rc1, Python 3.8.10, numpy 1.22.3). Ubuntu 20.04 is end of life, so apt falls back to old-releases when the archive no longer serves focal.
- **Python packages** from `locks/requirements.lock`, installed with `--no-deps --require-hashes`: the lock is the complete resolution, and a changed upstream file fails the build instead of drifting. `locks/README.md` says how to regenerate it.
- **mujoco 2.1.5** from `vendor/`: PyPI no longer carries any 2.1.x release, and dm_control 1.0.2, the release of the authors' era, binds to 2.1.x. `vendor/README.md` records how the wheel was recovered and checked.
- **DeepMind Lab** has no wheel on PyPI, so stage 1 builds one from the Lab commit `b1db91a` with Bazel against the image's own Python and numpy, after `patch_lab.py` pins the Lab's unpinned dependencies to releases of the commit's date and fixes EGL display teardown. At run time the Lab renders with its software renderer, as the authors' wrapper does.
- **Not installed:** Atari, crafter, robodesk, dm-sonnet. None is a study task, and nothing the study runs imports them.

## `director-study`

`./build_study.sh` builds it from `director-tf` (`Containerfile.study`, seconds): it copies the authors' package, `study/` and `checks/` to the paths above, records the commit in `/work/VERSION`, and puts the job scripts (`train.sh`, `eval_a.sh`, `eval_b.sh`, `start_cell.sh`, `same_maze_shuffle.sh`, `export.sh`, `train_and_export.sh`) and the machine checks on the `PATH`. It also installs rclone, which `export.sh` uses to copy a run folder to a store, and sshd, rsync and tmux for platforms that reach a container over SSH. sshd is not started and has no host keys. The image holds no credentials.

`./publish.sh` pushes it to Docker Hub as `docker.io/<user>/director-study:<tag>` after `podman login docker.io`. `docs/renku.md` describes a training job that runs from it. On a workstation `IMAGE=docker.io/<user>/director-study:<tag> study/run_local.sh ...` uses it without the long build of `director-tf`.
