# Vendored wheel

One wheel that uv cannot take from PyPI as published. Checksum in SHA256SUMS, verified by the Containerfile. Everything else comes from `../locks/`.

## mujoco-2.1.5-cp38-cp38-manylinux2014_x86_64.manylinux_2_17_x86_64.whl

PyPI no longer serves any mujoco 2.1.x release, and the GitHub release 2.1.5 carries only the C library tarballs, no Python wheel.

Repacked from a mujoco 2.1.5 installation that pip made from PyPI while the release was still there: every file listed in the original wheel's RECORD matches its RECORD hash and size. The content is the PyPI wheel's. Only the zip container, and so the file hash, is new.

The version is required: dm_control 1.0.2, the release of the authors' era, binds to mujoco 2.1.x. The next published mujoco, 2.2.0, needs dm_control 1.0.5, a physics change.
