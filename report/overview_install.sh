#!/bin/sh
# Measure a clean install of the committed source for report/ltpred_overview.tex.
# Builds two fresh virtual environments from `git archive HEAD` (core, and
# [fast,test] with no pip cache), runs the fast test leg from the clean
# install, and writes report/evidence/overview_install.json.
#
#   sh report/overview_install.sh /path/to/python3 [scratch-parent]
set -eu
PY=${1:?usage: overview_install.sh PYTHON [SCRATCH_PARENT]}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SCRATCH_PARENT=$(cd "${2:-${TMPDIR:-/tmp}}" && pwd -P)
WORK=$(mktemp -d "$SCRATCH_PARENT/ltpred-install.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
trap 'exit 1' HUP INT TERM
OUT="$REPO/report/evidence/overview_install.json"
mkdir -p "$WORK/src" "$REPO/report/evidence"
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)
git -C "$REPO" archive HEAD | tar -x -C "$WORK/src"

secs() { "$PY" -c 'import time; print(time.time())'; }

"$PY" -m venv "$WORK/venv-core"
t0=$(secs); "$WORK/venv-core/bin/python" -m pip install -q "$WORK/src"; t1=$(secs)
"$PY" -m venv "$WORK/venv-fast"
t2=$(secs); "$WORK/venv-fast/bin/python" -m pip install -q --no-cache-dir "$WORK/src[fast,test]"; t3=$(secs)

# Exercise the installed distribution without adding the source to sys.path.
"$WORK/venv-core/bin/python" -I -c 'import ltpred; print(ltpred.__version__)'

cd "$WORK/src"
t4=$(secs)
if ! OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$WORK/venv-fast/bin/python" -m pytest -q -m "not slow" tests -p no:cacheprovider > "$WORK/pytest.txt" 2>&1; then
  cat "$WORK/pytest.txt" >&2
  exit 1
fi
t5=$(secs)
SUMMARY=$(tail -1 "$WORK/pytest.txt")

"$PY" - "$WORK" "$OUT" "$COMMIT" "$t0" "$t1" "$t2" "$t3" "$t4" "$t5" "$SUMMARY" <<'EOF'
import json, os, platform, subprocess, sys
work, out, commit, t0, t1, t2, t3, t4, t5, summary = sys.argv[1:]
t0, t1, t2, t3, t4, t5 = map(float, (t0, t1, t2, t3, t4, t5))

def pkgs(env):
    txt = subprocess.run([f"{work}/{env}/bin/python", "-m", "pip", "list", "--format=json"],
                         capture_output=True, text=True, check=True).stdout
    return {p["name"]: p["version"] for p in json.loads(txt) if p["name"] != "pip"}

def size_mib(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total / 2**20

def site(env):
    lib = os.path.join(work, env, "lib")
    return os.path.join(lib, os.listdir(lib)[0], "site-packages")

res = {
    "git_commit": commit, "python": platform.python_version(),
    "machine": f"{platform.system()} {platform.machine()}",
    "core": {"seconds": t1 - t0, "pip_cache": "warm", "packages": pkgs("venv-core"),
             "site_packages_mib": size_mib(site("venv-core")),
             "ltpred_mib": size_mib(os.path.join(site("venv-core"), "ltpred"))},
    "fast": {"seconds": t3 - t2, "pip_cache": "none", "extras": "fast,test",
             "packages": pkgs("venv-fast"), "site_packages_mib": size_mib(site("venv-fast"))},
    "tests": {"command": 'pytest -q -m "not slow" tests', "seconds": t5 - t4, "summary": summary},
    "load_avg_1min": os.getloadavg()[0],
}
open(out, "w").write(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
EOF
