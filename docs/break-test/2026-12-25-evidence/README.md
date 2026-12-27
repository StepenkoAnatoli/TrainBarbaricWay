# Evidence for the break test of 2026-12-25

The raw output of each run cited in `../2026-12-25.md`, copied unchanged. Paths inside the logs are the
session's scratch directory (`/root/bt`) and are not meaningful elsewhere. Each folder holds what that run
produced: `gate.log` (each gate step and its exit status), `test.log` (pytest's output), `junit.xml`
(one entry per test, with its time and any failure), the toolchain logs, and `exit.txt`
(the gate's exit status and the UTC time it ended). The install step's own log is not here: it was empty in every run
(pip, run with `-q`, prints nothing on success), and the step's exit status is in `gate.log` (`### install rc=0`).

| Folder | Run | Commit | Report row |
|--------|-----|--------|------------|
| `base1` | baseline run 1: fresh clone, empty home and caches | d21bbcf | Overview: baseline; probe 1 |
| `base2` | baseline run 2, cut short by an environment restart (no exit status, no junit.xml) | d21bbcf | R1 (the `F` in `test.log`) |
| `base2b` | baseline run 2, rerun from the start | d21bbcf | Overview: baseline |
| `base3` | baseline run 3 | d21bbcf | Overview: baseline |
| `p-old` | Python 3.11, torch 2.2.0, numpy 2.4.6 | d21bbcf | F2; probe 4 |
| `p-old-np1` | control: Python 3.11, torch 2.2.0, numpy 1.26.4 | d21bbcf | F2; probe 4 |
| `p-nightly` | Python 3.13, torch 2.17.0.dev20261225 | d21bbcf | probe 4 |
| `p-a` | random order seed 1, TZ=Pacific/Kiritimati, LANG=C LC_ALL=C | d21bbcf | probes 6, 8 |
| `p-b` | random order seed 20261225, TZ=America/St_Johns, C.UTF-8 | d21bbcf | probes 6, 8 |
| `p-c` | offline (loopback up; a curl to pypi.org failed, and the probe stops if it succeeds), `env -i`, a home under a file, `ulimit -n 256`; `probe-c.out` shows the conditions | d21bbcf | probes 5, 9, 11 |
| `final` | first final gate on the fix branch | 4d804a8 | superseded by `final2` |
| `final2` | final gate after the review round, cut short by an environment restart after 167 of 207 tests, 81% (no exit status) | 09b3401 | Provenance: interrupted runs |
| `final3` | final gate after the review round, rerun from the start | 09b3401 | Provenance: final gate |
| `counterexamples` | all 14 counterexamples on the head (`ce2.log`, `ce2.xml`) | d21bbcf | Contract probes |

| `reruns/F1-head.log`, `F1-fix.log` | F1's repro on the head (README-only install, no numpy) and on the fix (the fixed install) | d21bbcf, 09b3401 | F1 |
| `reruns/H11-H14-head.log`, `H11-H14-fix.log` | counterexamples H11 and H14 on the head and on the fix | d21bbcf, 09b3401 | F4, F5; Contract probes |
| `reruns/R1-alone-1.log` to `-3.log` | R1's test alone, three times | d21bbcf | R1 |
| `toolchains.txt` | python, torch, numpy and pytest of each probe environment, which the gate logs do not show | | Overview; F2; probe 4 |

The files in `reruns/` were made on 2026-12-27, each with the commit, interpreter, versions, command, exit status and times
at its top. Not kept: the run that the background time limit stopped (the first counterexample run, rerun as `ce2`), and
the output of the first F1 check, H11/H14 check and three solo R1 runs made on 2026-12-25, which `reruns/` replaces. Also not kept: the first versions of counterexamples H1, H6 and H8 and their output (the kept test file
shows the corrected forms), and the time limit set for the `ce2` run.

## Procedure: what is kept and what is not

Kept, in `procedure/`:

- `gate.sh`, `contain.sh`, `probe-c.sh`, `lo-up.py`: the scripts that ran the full runs, as they were at the end of the
  run. They show what each run was meant to do (a new temporary directory per run, `CI=true`, the byte-code cache outside
  the clone, each run as process 1 of a new PID namespace). They are the procedure, not a record that it was followed.
- `machine.txt`: the machine as read on 2026-12-27 (2 cores, an Intel Xeon with AVX-512, no GPU, running as root). The
  machine at the time of each run was not recorded; for the counterexample run, `counterexamples/ce2.log` (H7) shows
  torch choosing AVX-512 kernels.
- `static-checks.txt`: the searches for environment reads and network calls in the code at `d21bbcf`, and the locales and
  timezones installed, rerun on 2026-12-27; the run of 2026-12-25 was not kept.
- `availability.txt`: rechecked on 2026-12-27: the Fetchproof kit searched for on every mounted filesystem but tmpfs
  (matches: three skills' notes on the kit and this review's patch files; no checkout), and audit tools on `PATH` (none);
  the checks of 2026-12-25 were not kept.
- `audit-resolved.txt`: every package and version pip-audit resolved for the head's and the fix's requirements.
- `dependency-tree.txt`: the recursive dependency tree of torch, numpy and pytest in the suite's environment, from installed
  metadata, with whether each package pip-audit flagged or skipped is in it.
- `audit.txt`: probe 12, run on 2026-12-27 with pip-audit installed into a separate venv: the head's and the fix's
  `requirements.txt`, the environment the suite ran in, and whether the flagged packages are in the project's tree.
- `github-pr6-read.txt`: a read of PR #6 from GitHub on 2026-12-27, made for this index: head `d21bbcf`, base `b4adb3b`,
  last updated 2026-12-25T13:00:48Z, which is before the break test began (13:14 UTC that day).

Not kept (the checks were made in the session and their output was not saved):

- the GitHub reads of PR #6's head and base at the start (2026-12-25) and at the end check of the first final gate;
- the checks that each PID namespace held no process after its run, and that no test process was left between runs;
- the environment of each run's test process (`TZ`, `LANG`, `LC_ALL`, `HOME`), except probe C's, in `p-c/probe-c.out`;
- that each home directory was new and empty before its run;
- the record of the checkout as it was at the start (its file list and its hooks and configuration) and the comparisons
  with it that found it unchanged;
- the comparison of each run's executed tests with baseline run 1, other than what each `junit.xml` lets anyone redo;
- that `CI=true` was set in each run: `gate.sh` sets it unless the caller set `CI` already, and only probe C's environment
  was saved (`p-c/probe-c.out`);
- the machine at the time of each run (see `machine.txt` for what was read later);
- the cause of each interruption: the session reported an environment restart for baseline run 2 and the first final gate
  on `09b3401`, and its background time limit for the first counterexample run; those notices were not saved, and the
  logs show only that each run stopped without an exit status;
- the contract reviewer's run: its hand-off folder, its own output beyond `hypotheses.md`, and the check that it changed
  nothing outside its folder except `/tmp/h_probe.py`, which it wrote and deleted (seen in its transcript, not saved).
