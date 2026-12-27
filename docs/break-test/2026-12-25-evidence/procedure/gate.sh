#!/bin/bash
# The gate for TrainBarbaricWay (no CI: README and requirements.txt are the source). Run at the top of a clone, with L set.
[ "$(cat .git/break-test-clone 2> /dev/null)" = "$(pwd -P)" ] || { echo "NOT IN A CLONE of this run: nothing was run" >&2; exit 2; }
: "${L:?set it to a directory under \$S/logs that is not there yet}"
mkdir "$L" || exit 2
mkdir "$L/tmp" && TMPDIR=$(CDPATH= cd "$L/tmp" && pwd) || exit 2; export TMPDIR
export CI="${CI:-true}" PYTHONPYCACHEPREFIX="$L/pycache"   # no __pycache__ written into the clone
PY=${GATE_PYTHON:-python3}
GATE=0
say() { (printf '%s\n' "$1") 2> /dev/null; printf '%s\n' "$1" >> "$L/gate.log" || { GATE=1; echo "gate.log NOT WRITTEN" >&2; }; }
step() { name=$1; shift; say "### $name: $*"
  rc=0; "$@" > "$L/$name.log" 2>&1 || rc=$?; say "### $name rc=$rc"; [ "$rc" = 0 ] || GATE=1; }
say "### commit $(git rev-parse HEAD), $(git status --porcelain | wc -l) files changed, in $PWD"
m=.git/break-test-ran; { [ ! -e $m ] && [ ! -e $m.gate ]; } || say "### NOT A NEW CLONE: a gate or tests ran here before; a pass can rest on what they left"
true > $m.gate || { GATE=1; say "### $m.gate could not be made"; }
step toolchain $PY -c "import sys, torch, numpy, pytest; print(sys.version); print('torch', torch.__version__, 'numpy', numpy.__version__, 'pytest', pytest.__version__)"
if [ -n "${GATE_VENV:-}" ]; then  # a toolchain prepared under $S for a probe: its own interpreter and packages
  ln -s "$GATE_VENV" "$L/venv" || exit 2
  step install "$L/venv/bin/python" -m pip install -q --no-input --disable-pip-version-check --no-index -r requirements.txt
else
  step install bash -c "$PY -m venv --system-site-packages '$L/venv' && '$L/venv/bin/python' -m pip install -q --no-input --disable-pip-version-check -r requirements.txt"
fi
step toolchain2 "$L/venv/bin/python" -c "import sys, torch, pytest; print(sys.version); print('torch', torch.__version__, 'pytest', pytest.__version__)"
step compile   "$L/venv/bin/python" -m compileall -q model tasks train tests experiments
[ -e $m ] || { true > $m && sleep 1; } || { GATE=1; say "### $m could not be made"; }
step test      "$L/venv/bin/python" -m pytest tests -q -p no:cacheprovider -rfEs ${GATE_PYTEST_ARGS:-} --basetemp="$L/tmp/pytest" --junitxml="$L/junit.xml"
say "### gate rc=$GATE"
exit "$GATE"
