# Running a training job on renkulab.io

A renku *job* runs one container from an image and ends. It cannot mount a checkout, so it runs the published image, which carries the code (`containers/README.md`). The job trains and then copies its run folder to a store. Evaluation happens afterwards, wherever the run folder is (`study/jobs/eval_a.sh`, `eval_b.sh`). No run of the study was trained on renkulab.io. One Pin Pad job was started and crashed shortly after its start, from a bug of the platform in this job type. The bug is fixed since and the job was not started again. So the procedure below is untested from start to end.

## What the checks showed

- **GPU**: the class used is a 20 GB slice of an A100. It matches the workstation's RTX 3090 on the GPU benchmark of `checks/perfcheck.sh`.
- **Pin Pad and DMLab**: neither needs rendering on the GPU, so the slice is enough for them. DMLab was not started here.
- **Walker**: no. The GPU is a MIG slice without graphics support, so EGL does not initialize and MuJoCo cannot render.
- **CPU**: single-thread speed and Pin Pad environment speed were 0.44 of the workstation's.

## The launcher

A job launcher with an external environment:

- **Image**: the published image, `docker.io/<user>/director-study:<tag>`.
- **User**: UID 1000, GID 1000. The image runs as non-root.
- **Mount directory**: `/workspace`. The image writes runs to `/workspace/runs` (`RUNS_ROOT`).
- **Disk**: the run folder plus the replay buffers (`docs/hardware.md`). 60 GB covers a Pin Pad run.
- **Job command**, for a Pin Pad run:

      ["bash", "-c", "export RCLONE_CONFIG_ONEDRIVE_TOKEN=\"$(cat /secrets/onedrive.token)\"; train_and_export.sh pinpad-three-k8-s3 pinpad pinpad_three --seed 3 --keep_every 100000 --train.steps 6e6"]

## Getting the run out

`train_and_export.sh` ends with `export.sh`, which copies the run folder with rclone to `$EXPORT_DEST/<run>/`. The destination is defined by environment variables alone. For a OneDrive folder:

    EXPORT_DEST=onedrive:<folder>
    RCLONE_CONFIG=/tmp/rclone.conf
    RCLONE_CONFIG_ONEDRIVE_TYPE=onedrive
    RCLONE_CONFIG_ONEDRIVE_DRIVE_ID=<drive id>
    RCLONE_CONFIG_ONEDRIVE_DRIVE_TYPE=personal
    RCLONE_BWLIMIT=30M

- **The token** is the JSON printed by `rclone authorize "onedrive"`. It is a session secret of the renku project, mounted at `/secrets/onedrive.token`, and reaches rclone through the job command above. It is never part of the image or of this repository.
- **`RCLONE_CONFIG`** points at a writable path because rclone saves the refreshed token to its config file.
- **`RCLONE_BWLIMIT=30M`**: OneDrive throttles sustained uploads above about 30 MiB/s. At that cap a run folder of 25 to 41 GiB takes 17 to 36 minutes.

Any other rclone destination works the same way. `study/jobs/export.sh` shows the variables for a Google Cloud Storage bucket.

renku keeps a job's log for about 24 hours, so everything worth keeping must be in the run folder: `console.log` and `remote.txt` are, and they go out with the export.
