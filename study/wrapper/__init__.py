"""The study's additions to the authors' code, applied from the outside.

Inside the container the authors' package is mounted at /work/embodied and
this folder at /work/study; PYTHONPATH in the image makes `embodied`,
`director` (= embodied/agents/director) and `wrapper` importable.
`director/agent.py` reads configs.yaml next to sys.argv[0], so that is set
to the original trainer here, once, before anything imports it.
"""

import sys

sys.argv[0] = '/work/embodied/agents/director/train.py'

from director import agent as _agent  # noqa: E402,F401  (import cycle: agent first)
