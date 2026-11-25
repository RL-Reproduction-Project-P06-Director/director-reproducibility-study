"""Kept checkpoints. Upstream overwrites its single checkpoint.pkl, once
after the prefill and then every eval_every steps. The evaluations need
the agent at many points of training, so the first checkpoint at or after
each multiple of --keep_every steps is copied to checkpoint-<step>.pkl. The
pickle itself is upstream's (agent variables and step), unchanged.
"""

import pathlib
import shutil

import embodied


class StudyCheckpoint(embodied.Checkpoint):
    keep_every = 0

    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        self._kept = set()

    def save(self):
        super().save()
        self._keep()

    def _keep(self):
        if not self.keep_every:
            return
        step = int(self._values['step'])
        mark = (step // self.keep_every) * self.keep_every
        if mark == 0 or mark in self._kept:
            return
        self._kept.add(mark)
        saved = pathlib.Path(str(self._filename))
        shutil.copy2(saved, saved.with_name(f'{saved.stem}-{step}{saved.suffix}'))
        print(f'Kept checkpoint at step {step} (mark {mark}).')


def install(keep_every):
    StudyCheckpoint.keep_every = keep_every
    embodied.Checkpoint = StudyCheckpoint
