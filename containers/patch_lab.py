"""Patches DeepMind Lab's sources so the January 2023 tree builds today
(run inside the labbuild stage of the Containerfile).

- WORKSPACE: the Lab fetches `master`/`main` of abseil, googletest,
  bazel-skylib, abseil-py, dm_env, tree and pybind11. Today's abseil needs
  a rules_cc and Bazel newer than the Lab's own BUILD files support, so the
  archives are pinned to releases from the Lab commit's date.
- headless_egl_glimp.c: GLimp_Shutdown no longer terminates the EGL display.
  Every Lab instance loads its own copy of the engine, so each keeps its own
  display reference count, but the display handle is shared by the process:
  closing one instance terminated it under the others, whose close then died
  in GLimp_MakeCurrent (EGL ERROR 0x3001, exit code 3). The display now
  stays initialized until the process exits.
"""

import pathlib

root = pathlib.Path('/lab')

PINS = {  # (archive url fragment on master/main) -> (release tag, extracted directory)
    'google/googletest/archive/main.zip': ('refs/tags/v1.13.0.zip', 'googletest-1.13.0'),
    'bazelbuild/bazel-skylib/archive/main.zip': ('refs/tags/1.4.0.zip', 'bazel-skylib-1.4.0'),
    'abseil/abseil-cpp/archive/master.zip': ('refs/tags/20230125.3.zip', 'abseil-cpp-20230125.3'),
    'abseil/abseil-py/archive/main.zip': ('refs/tags/v1.4.0.zip', 'abseil-py-1.4.0'),
    'deepmind/dm_env/archive/master.zip': ('refs/tags/v1.6.zip', 'dm_env-1.6'),
    'deepmind/tree/archive/master.zip': ('refs/tags/0.1.8.zip', 'tree-0.1.8'),
    'pybind/pybind11/archive/master.zip': ('refs/tags/v2.10.3.zip', 'pybind11-2.10.3'),
}
workspace = root / 'WORKSPACE'
text = workspace.read_text()
for fragment, (tag, directory) in PINS.items():
    owner_repo = fragment.split('/archive/')[0]
    old_prefix = f'strip_prefix = "{owner_repo.split("/")[1]}-{fragment.rsplit("/", 1)[1][:-4]}"'
    assert fragment in text, fragment
    assert old_prefix in text, old_prefix
    text = text.replace(fragment, f'{owner_repo}/archive/{tag}')
    text = text.replace(old_prefix, f'strip_prefix = "{directory}"')
workspace.write_text(text)
print('pinned', len(PINS), 'archives')

glimp = root / 'engine' / 'code' / 'deepmind' / 'headless_egl_glimp.c'
text = glimp.read_text()
old = """  RETURN_IF_EGL_ERROR(TerminateInitializedEGLDisplay(egl_display));
  ShutDownEGLSubsystem();
"""
assert old in text, glimp
glimp.write_text(
    text.replace(old, '  // Display left initialized: shared by all instances in the process.\n')
)
print('patched', glimp)
