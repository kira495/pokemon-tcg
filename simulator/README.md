# Local CABT simulator

The extracted competition engine is stored at `simulator/ptcg_engine/`. Its
files are supplied material and ignored by Git. Read its `README.md` and
`LICENSES/` before using it. One small project-owned exporter divergence is
recorded as `simulator/patches/cabt_identity_export_flags.patch`; it exposes
existing CardMaster flags to the compact identity snapshot without
redistributing the supplied source.

Project-owned files:

- `scripts/development/build_simulator.sh` compiles the C++20 engine and
  installs the resulting native library into the selected Python environment.
- `simulator/build/` contains ignored build output.
- `scripts/development/smoke_simulator.py` runs a complete CABT match without Docker.

Apply the exporter patch once after extracting a fresh engine:

```bash
git apply --check simulator/patches/cabt_identity_export_flags.patch
git apply simulator/patches/cabt_identity_export_flags.patch
```

The vendored `Api.h` baseline used here already contained undocumented
`megaEx`, `tera`, and `aceSpec` `AllCard` export lines before Job E. This patch
does not introduce or claim provenance for those pre-existing edits; its
context deliberately targets that exact mixed-line-ending baseline.

By default the build script uses `.venv/bin/python` and `clang++`. Override
those paths when needed:

```bash
PYTHON_BIN=/path/to/python CXX=/path/to/clang++ \
  scripts/development/build_simulator.sh
```
