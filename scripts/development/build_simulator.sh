#!/bin/sh

set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
engine_dir="$repo_root/simulator/ptcg_engine"
build_dir="$repo_root/simulator/build"
python_bin=${PYTHON_BIN:-"$repo_root/.venv/bin/python"}
cxx=${CXX:-clang++}

if [ ! -f "$engine_dir/Export.cpp" ]; then
  echo "Missing $engine_dir/Export.cpp" >&2
  echo "Extract the supplied ptcg_engine.zip into simulator/ptcg_engine first." >&2
  exit 1
fi

if [ ! -x "$python_bin" ]; then
  echo "Python environment not found at $python_bin" >&2
  echo "Set PYTHON_BIN to the interpreter containing kaggle_environments." >&2
  exit 1
fi

mkdir -p "$build_dir"

case "$(uname -s)" in
  Darwin)
    "$cxx" -std=c++20 -O2 -fPIC -dynamiclib \
      "$engine_dir/Export.cpp" \
      -o "$build_dir/libcg.so"
    ;;
  Linux)
    "$cxx" -std=c++20 -O2 -fPIC -shared \
      "$engine_dir/Export.cpp" \
      -o "$build_dir/libcg.so"
    ;;
  *)
    echo "Unsupported platform: $(uname -s)" >&2
    exit 1
    ;;
esac

site_packages=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cabt_cg_dir="$site_packages/kaggle_environments/envs/cabt/cg"
target="$cabt_cg_dir/libcg.so"

if [ ! -d "$cabt_cg_dir" ]; then
  echo "CABT runtime not found at $cabt_cg_dir" >&2
  exit 1
fi

if [ -f "$target" ] && file "$target" | grep -q 'ELF' && [ ! -f "$cabt_cg_dir/libcg.linux-x86_64.so" ]; then
  mv "$target" "$cabt_cg_dir/libcg.linux-x86_64.so"
fi

cp "$build_dir/libcg.so" "$target"

echo "Built $build_dir/libcg.so"
echo "Installed $target"
file "$target"
