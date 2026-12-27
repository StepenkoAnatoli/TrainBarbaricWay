# Evidence for the break test of 2026-12-25

The raw output of each run cited in `../2026-12-25.md`, copied unchanged. Paths inside the logs are the
session's scratch directory (`/root/bt`) and are not meaningful elsewhere. Each folder holds what that run
produced: `gate.log` (each gate step and its exit status), `test.log` (pytest's output), `junit.xml`
(one entry per test, with its time and any failure), the toolchain and install logs, and `exit.txt`
(the gate's exit status and the UTC time it ended).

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
