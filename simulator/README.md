# Local CABT simulator

The extracted competition engine is stored at `simulator/ptcg_engine/`. Its
files are supplied material and are intentionally kept unchanged and ignored by
Git. Read its `README.md` and `LICENSES/` before using it.

Project-owned files:

- `scripts/build_local_simulator.sh` compiles the C++20 engine and installs the
  resulting native library into the selected Python environment.
- `simulator/build/` contains ignored build output.
- `scripts/smoke_simulator.py` runs a complete CABT match without Docker.

By default the build script uses `.venv/bin/python` and `clang++`. Override
those paths when needed:

```bash
PYTHON_BIN=/path/to/python CXX=/path/to/clang++ \
  scripts/build_local_simulator.sh
```
