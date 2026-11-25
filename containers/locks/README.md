# Dependency lock for the environment image

`requirements.lock` is installed by the Containerfile with `uv pip install --system --no-deps --require-hashes`. It was taken from `pip freeze` of a working build of the authors' environment, so the lock is the resolution and uv only adds the hashes of every file PyPI offers for each pinned version. The TF base image, pinned by digest, supplies everything else (TensorFlow, numpy 1.22.3, six, ...). mujoco comes from `../vendor`.

Regenerate after changing `requirements.in` (host uv, any Python):

```sh
cd containers/locks
uv pip compile --python-version 3.8 --no-deps --generate-hashes --no-header --no-annotate requirements.in -o requirements.lock
```

`--no-deps` because the input is already a complete resolution.
