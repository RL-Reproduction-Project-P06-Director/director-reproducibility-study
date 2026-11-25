"""Goal-space similarities, in Director's convention (hierarchy.py,
`goal_reward`): norms get 1e-12 added before use. Inputs broadcast over
the last axis (the 1024-d deterministic state).

  cosine      plain cosine similarity
  cosine_max  the worker's goal reward: dot / max(|g|, |f|)^2, which is the
              cosine scaled down when the magnitudes differ
"""

import numpy as np


def _norm(x):
    return np.linalg.norm(x, axis=-1) + 1e-12


def cosine(a, b):
    return (a * b).sum(-1) / (_norm(a) * _norm(b))


def cosine_max(goal, feat):
    norm = np.maximum(_norm(goal), _norm(feat))
    return (goal * feat).sum(-1) / norm**2


def cosine_max_matrix(goals, feats):
    """cosine_max of every goal (G, D) against every feature (F, D), as (G, F);
    a matmul instead of broadcasting, which would allocate (G, F, D)."""
    norm = np.maximum(_norm(goals)[:, None], _norm(feats)[None, :])
    return goals @ feats.T / norm**2
