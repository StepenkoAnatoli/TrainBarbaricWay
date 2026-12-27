# Break test 3A, step 1: hypotheses from a fresh reader

Commit under test: d21bbcf (snapshot in /root/bt/review, diff in /root/bt/review.diff).
Left out on purpose, not treated as defects: experiments/exp001/SMOKE.md, experiments/diagnostics/.
These are hypotheses, not findings. Nothing below was run as a counterexample; the only code I ran was one
read-only generator check (noted under "cleared"). Line numbers are those of the files in the snapshot.

Failure classes (section 3A): 1 reusable id as identity, 2 check then act, 3 snapshot as proof over time,
4 library's view as the system's state, 5 platform semantics, 6 attempted reported as verified.

Order: most damaging first. H1-H4 would let wrong evidence be accepted silently; H5-H8 corrupt or strand
state, mostly loudly; H9-H14 are narrower.

---

## H1. A long-lived process stamps runs with the training fingerprint of files it is not running

- **Where:** train/common.py:148-154 (`_files_hash` reads the files from disk), :184-191 (`fingerprints`, `source or train_source_hash()`); train/run.py:252 (computed per `run_arm` call), :309 (`train_hash` computed again at the end); train/sweep.py:122-135 (`train_points` trains many points in one process).
- **Claim (could be false):** "A saved checkpoint is only used if it matches" and "Files are identified by their contents, so an uncommitted edit counts" (run.py:10-17): a run whose fingerprint equals the current tree's was trained by the current tree's code.
- **Failure class:** 4 (the file on disk is taken for the code loaded in the interpreter), 3 (hash taken at one moment, relied on for hours).
- **Preconditions:** one Python process trains more than one run (`train.sweep --points a,b,...`, i.e. every `--jobs` lane; also `train.run --arm all`), and a file in TRAIN_FILES is edited on disk after the process imported it and before a later run starts. The sweep takes hours and each point has its own seed folder and core, so no older core.pt exists to raise Mismatch.
- **Counterexample:** in a temporary copy of the tree, start `train_points([p1, p2], seed)` on two very small points. After p1 finishes (hook `release_memory` or wrap `run.run_arm`), make a behaviour-changing edit to the copy's train/common.py or train/run.py on disk (for example the learning-rate formula). p2 is then trained by the old, already imported code, but its checkpoint and result.json carry the fingerprint of the edited file. A fresh process on the edited tree reports p2 as "current" (`sweep.check_result`), and training p2 in a clean folder with the edited tree gives a different `checkpoint_sha` under the same fingerprint.
- **Correct behaviour:** a fingerprint describes the code that actually ran: hash once at import (or hash the loaded modules), or re-hash at the end and refuse to write a result when the files changed during the process.
- **Seam:** real file edit in a copied tree between two points (preferred). Narrower stand-in: patch `train.common.train_source_hash` (the symbol `fingerprints` calls) to return a new value from the second call on; that shows the branch, not the behaviour difference.
- **Control:** same two points with no edit: p2's sha equals the clean-folder sha.
- **External facts:** Python does not reload an imported module when its file changes (standard behaviour; no source needed beyond the language reference if challenged).
- **Safe to run:** yes, in a temp copy with a tiny config; a few tiny trainings (minutes of CPU, so only after the timed suite ends).

## H2. The final-exam commitment, the gate threshold and the seed list are not fixed before training

- **Where:** train/common.py:144-145 (`EVAL_KEYS` holds `final_commitment`, `gate_score`, `transfer_margin`; `IGNORED_KEYS` holds `seeds`), :176-177, :184-191; train/exam.py:27-31 and :76-77 (docstrings); train/rescore.py:46-64; SPEC.md:124 and :192.
- **Claim (could be false):** "The secret is checked against the SHA-256 commitment in the config, which is part of every run's fingerprint, so the exams were fixed before training began" (exam.py:29-31); "The threshold and the seed list come only from the config file, which is part of every run's fingerprint" (exam.py:76-77); SPEC 192: "`seeds`, fixed before training".
- **Failure class:** 6 (a property is asserted that nothing checks), 2 (the commitment checked at exam time is whatever the config holds then).
- **Preconditions:** runs trained and in the ledger; then the config is edited, no code edit: (a) `final_commitment` replaced by the hash of a new secret (or set for the first time after training with `null`); (b) `gate_score` or `transfer_margin` lowered; (c) `seeds` reduced.
- **Counterexample:** tiny scale, six arms trained. (a) write a second secret, put its commitment in a copied config, run `rescore` (no retraining: the training fingerprint is unchanged because the key is in EVAL_KEYS), then `run_exams` with the new secret: it passes and records "final" exams that did not exist when training began; repeating with further secrets lets the holder pick exams. (b) with `tiny_strict` (gate_score 101), change gate_score to 0 after training, rescore, exams open. (c) `seeds` is in neither fingerprint: after training seeds [0,1], set `seeds` to [0], move seed1 away and drop its ledger lines; nothing ties the run set to the seed list used at training.
- **Correct behaviour:** as the docstrings and SPEC say: a commitment, threshold or seed list changed after training makes the runs unusable for the exam (part of the training fingerprint, or recorded in each result at training time and compared by the exam command).
- **Seam:** `common.load_config` / a copied config.json; `rescore()`; `run_exams()`.
- **Control:** change a real training key (e.g. `lr`): rescore refuses every run ("train it again").
- **External facts:** none.
- **Safe to run:** yes; needs the six tiny runs (reuse the suite's `tiny_runs` recipe) plus one rescore.

## H3. A result is stamped "scored under the current evaluation code" by reading the files after scoring

- **Where:** train/evaluate.py:418-431 (`_scores_into` calls `common.eval_fingerprint` and `eval_source_hash()` after `score_run` returned); train/run.py:253 and :327; train/rescore.py:46 and :62; train/sweep.py:66-75 (`start_key`, same pattern for the start-score cache).
- **Claim (could be false):** "The exam command only accepts runs scored under the current [evaluation fingerprint]" (run.py:16, SPEC 20.7); rescore's "already current" means scored by the current graders.
- **Failure class:** 4, 3, 6.
- **Preconditions:** a file in EVAL_FILES (a checker, floors, evaluate.py, rescore.py, exam.py) or an EVAL_KEYS setting is edited on disk while a training run, a sweep lane or a `--rescore` pass is in flight (scoring happens at the end of hours of training; a rescore pass scores run after run in one process).
- **Counterexample:** temp copy, tiny scale. Wrap `run.score_run` (or `rescore`'s) so that, just before it returns, a grading file in the copy is edited on disk in a way that changes scores (for example make check1 reject everything). The result is written with the edited file's `eval_fingerprint` and `eval_hash`, but its scores came from the old code. A fresh `rescore` then lists it as current, `run_arm` accepts it, and `run_exams` accepts every arm except M's two re-measured scores (only arm M's val and dev_transfer are measured again).
- **Correct behaviour:** stamp with the hash taken when the grading code was loaded, or compare before and after scoring and refuse on a change.
- **Seam:** real edit in a copied tree during `score_run`; stand-in: patch `train.common.eval_source_hash` to change value between run.py:253 and evaluate.py:426.
- **Control:** no edit: fingerprint before equals fingerprint after.
- **External facts:** as H1.
- **Safe to run:** yes, temp copy, one tiny run.

## H4. Opening the final exams is not final: they can be opened again under changed evaluation settings

- **Where:** train/exam.py:185-253 (`run_exams` never reads exam_ledger.jsonl before drawing), :251 (`register` result ignored); train/records.py:175-181 (key includes eval_fingerprint).
- **Claim (could be false):** the exams are "sealed" and opened once after the gates; SPEC 124: "Their content hashes are recorded in the exam ledger when they are first generated"; SPEC 192: a failed gate cannot leak exam results into a recalibration.
- **Failure class:** 6 (state "sealed" is not tracked after an opening), 3.
- **Preconditions:** exams opened once (for one budget). Then an EVAL_KEYS value or an EVAL_FILES file changes and `--rescore` is run, or the other `--budget` is examined.
- **Counterexample:** tiny scale: `run_exams` (records written); change `max_new` or `transfer_margin`, rescore, `run_exams` again: a second set of final-exam records is appended under a new eval_fingerprint and nothing reports that these exams were already seen; `final_exam_hashes` of the first opening is never compared. Also: gate passes for `--budget tokens`, fails for `ops`; final-exam scores of the tokens runs are now on disk while the ops setup is still open to its "one recalibration".
- **Correct behaviour:** a second opening is refused or at least recorded as a re-opening and tied to the first one's exam hashes.
- **Seam:** `run_exams` twice with a config change between; read exam_ledger.jsonl.
- **External facts:** none.
- **Safe to run:** yes (tiny runs plus two exam passes).

## H5. A reverted evaluation change (A, B, back to A), or a rebuilt result.json, leaves a ledger the exam rejects and no command can repair

- **Where:** train/records.py:167-181 (`register` returns False when the key exists, whatever the content); train/evaluate.py:~370 (`ms_per_answer`) and :427 (`git_commit`, `git_dirty`) make two scorings of one run differ; train/rescore.py:62-64; train/run.py:262, :331 (return value ignored); train/exam.py:152-159 (needs exactly one record identical to result.json).
- **Claim (could be false):** `register`: "Add a result to a ledger exactly once ... no record is lost or doubled"; rescore: registering "repairs that and is harmless otherwise"; README: after a grading change "needs only `--rescore`".
- **Failure class:** 1 (the triple run_id/fingerprint/eval_fingerprint is taken as the identity of a record's content), 6 (`register` returning False is treated as "the ledger has this result").
- **Preconditions:** (a) evaluation code or settings changed, `--rescore`, change reverted, `--rescore` again; or (b) result.json lost after its ledger line was written (deleted by hand, or power loss: the ledger line is fsynced, result.json is not, see H9) and the same command rerun, which resumes from the final checkpoint and writes a result with `resumes` one higher.
- **Counterexample:** tiny run M. Patch `common.eval_source_hash` to "B", rescore; unpatch, rescore. result.json now holds the third scoring (new `ms_per_answer`), the ledger's record for (run, A) is the first scoring, `register` returned False. `run_exams` raises EvidenceMismatch "the ledger record ... differs from its result.json", and every further `--rescore` says "already current". Variant (b): delete result.json after a finished run, rerun `run_arm`: same end state.
- **Correct behaviour:** either scoring records are byte-reproducible, or `register` detects same key with different content and the caller reports it (or replaces the record under the lock); the exam's rule and the register's rule agree.
- **Seam:** `common.eval_source_hash` patch as tests already do; `register`'s return value; `exam._evidence`.
- **Control:** A, B without the revert: exam accepts (existing test).
- **External facts:** none.
- **Safe to run:** yes. A unit-level version needs no training: two dicts with the same key and different `ms_per_answer` through `register`, then the exam's comparison.

## H6. Stopping the sweep driver does not stop its lanes; a rerun then trains the same run folder twice at once

- **Where:** train/sweep.py:224-232 (`train_all`: Popen, no signal forwarding, no process group), :201-221 (`plan` decides from result.json only), :12 ("A stopped sweep resumes where it stopped when run again"); train/run.py:255-265 (no lock on a run folder); train/common.py:107-111 (`save_checkpoint`, fixed `tmp.pt`), :96-101 (`atomic_save`, fixed `core.pt.tmp`).
- **Claim (could be false):** a stopped sweep can simply be run again; "a kill never leaves half a file" (atomic_save) and "Write the new checkpoint safely".
- **Failure class:** 4 (the driver exiting is taken for the lanes having stopped), 2 (`plan` checks "missing", then starts work), 1 (the temp path names whichever writer got there).
- **Preconditions:** SIGTERM or SIGKILL sent to the driver pid only (`kill PID`, a supervisor that signals one process), or two drivers started for the same seed, or `train.run` started twice for the same arm, or two arms of one seed started side by side before core.pt exists (both train the core in seed<N>/core_ckpt).
- **Counterexample:** two processes run `save_checkpoint(folder, payload)` on one folder, interleaved with barriers: A finishes `torch.save(tmp)`, B starts `torch.save(tmp)` (truncates and rewrites tmp.pt), A does `os.replace(tmp, latest)`: latest.pt is now B's half-written file, and B's own `os.replace` fails with FileNotFoundError. With the previous checkpoint written the same way, both latest.pt and prev.pt can be unreadable ("no readable checkpoint"). For the driver: start `train_all` on tiny points, SIGTERM the driver, show the lane pids are still alive, and that `plan` lists their points as needing work.
- **Correct behaviour:** one writer per run folder (a held lock, as the ledger has), unique temp names as `atomic_write_text` already uses, and a driver that stops or waits for its lanes.
- **Seam:** patch `torch.save` in `train.common` with a wrapper that waits on an Event after writing half; process table observation for the driver part (the observer must show the lanes ran past the driver's death, not just a quiet interval).
- **Control:** the same interleaving through `atomic_write_text` (unique temp names) loses nothing.
- **External facts:** a child started with subprocess.Popen is not signalled when its parent dies unless a process group or PDEATHSIG is arranged (POSIX; check `man 2 kill`, `man 2 prctl` if challenged).
- **Safe to run:** the two-writer part yes (no training). The driver part needs live lanes; only after the timed suite ends.

## H7. "The same seed gives the same numbers on any CPU": the runtime is in no fingerprint

- **Where:** train/run.py:246 (comment), :198-202 ("retrain, which is deterministic"); train/common.py:137-196 (fingerprints cover files and settings only); requirements.txt (`torch>=2.2`, unpinned); README ("Python 3.11 or later").
- **Claim (could be false):** one thread makes results identical on any CPU; therefore a checkpoint may be resumed, a damaged core.pt retrained, and scores re-measured anywhere with the same fingerprint.
- **Failure class:** 5.
- **Preconditions:** the same fingerprint used under another torch release, another CPU instruction set (AVX2 vs AVX-512 dispatch, x86 vs ARM/macOS, which the README supports), or another Python minor version (`random.sample`/`choices` draw the batches).
- **Counterexample:** on this machine, run the model's forward and one optimiser step for a tiny arm twice in fresh processes, once normally and once with the CPU dispatch lowered (`ATEN_CPU_CAPABILITY=default`, and MKL/oneDNN ISA limits if present); compare `state_hash`. A difference shows weights depend on the CPU under one fingerprint. Consequences to check after that: resume a checkpoint under the other setting (continues silently on another trajectory), and `get_core` retraining a damaged core.pt next to arm checkpoints trained on the old core.
- **Correct behaviour:** the comment is narrowed to "same machine and versions", or torch version and CPU capability are recorded in the result and checked on resume, rescore and exam.
- **Seam:** environment variables in a subprocess; no code patch.
- **External facts (need a source before any finding cites them):** PyTorch's reproducibility notes say results are not guaranteed identical across releases or platforms; `ATEN_CPU_CAPABILITY` selects the kernel dispatch level. Both must be confirmed for torch 2.16.
- **Safe to run:** yes, seconds of CPU. If the machine offers only one dispatch level the result is NOT PROBED, not a clearance.

## H8. The frozen core's weights are bound to nothing: results, rescore and exam accept any core.pt with the right fingerprint string

- **Where:** train/run.py:188-231 (`get_core`; :198-202 a damaged core.pt is silently retrained), :315 (`core_info` has no weight hash); train/rescore.py:52-62; train/exam.py:199-208, docstring point 4 ("Every checkpoint's weights must hash to the value in its result").
- **Claim (could be false):** the evidence check covers every set of weights that the scores depend on.
- **Failure class:** 1 (core.pt is identified by path and an unauthenticated field inside it), 6.
- **Preconditions:** core.pt replaced, or damaged and retrained under conditions that give other weights (H7), or core_ckpt rolled back, after the arms were trained.
- **Counterexample:** tiny runs; overwrite seed0/core.pt with a core of perturbed weights and the same `fingerprint` field. `rescore` (after an evaluation change) and `run_exams` use it: arms other than M are scored on final exams with a core they were not trained on and nothing fails; only M's two re-measured dev scores can notice.
- **Correct behaviour:** each result records the core's `state_hash`, and rescore and exam compare it, as they do for the arm.
- **Seam:** the core.pt file; `get_core`.
- **Control:** swapping an arm's weights is caught (existing test).
- **External facts:** none.
- **Safe to run:** yes.

## H9. "Whole or not at all" holds against a kill, not against power loss; a lost result.json then meets H5

- **Where:** train/records.py:45-63 (`atomic_write_text`: no fsync of the file or folder); train/common.py:96-101, :104-111 (`save_checkpoint` first moves latest.pt away, so the rename of tmp.pt never replaces an existing file); contrast records.py:182-185 (ledger append is fsynced).
- **Claim (could be false):** "Write a file whole or not at all"; "a kill never leaves half a file"; a run "resumes from its last checkpoint".
- **Failure class:** 6 (written is reported as durable), 5 (filesystem semantics).
- **Preconditions:** power loss or kernel crash within the writeback window after a save.
- **Counterexample:** cannot be forced safely here. What can be shown: record the system calls of one `save_checkpoint` and one `atomic_write_text` and assert no fsync precedes the rename; then build the post-crash state by hand (zero-length latest.pt and prev.pt; ledger line present, result.json absent or empty) and observe `load_checkpoint` raising "no readable checkpoint" on every rerun, `json.loads("")` failing in `run_arm`, and the H5 dead end.
- **Correct behaviour:** fsync before rename (and the folder), or the docstrings state the limit ("against a kill of the process").
- **Seam:** patch `os.fsync`/`os.replace` recorders; hand-built files.
- **External facts (need a source):** rename without fsync can leave an empty file after a crash; ext4's automatic flush applies to a rename that replaces an existing file.
- **Safe to run:** the recorder and hand-built states yes; real power loss no (UNVERIFIED at best).

## H10. Resume is asserted to match an uninterrupted run only within 1%, and the core's resume path is never exercised

- **Where:** train/run.py:93-100, :131-135, :223 (`get_core` calls `train_loop` without `sigterm_at`); tests/test_train.py:90-104 (`abs(a - b) / b < 0.01` on val_loss; arm C only).
- **Claim (could be false):** a stopped run "resumes from its last checkpoint" on the same trajectory: same final weights as a run that was never stopped, for the core as well as the arms, and through the `prev.pt` fallback.
- **Failure class:** 6 (the test's tolerance reports "close" as "same").
- **Preconditions:** SIGTERM during core training; SIGTERM during an arm; latest.pt damaged so prev.pt is used.
- **Counterexample:** tiny scale: compare `checkpoint_sha` (and `state_hash` of core.pt) between a straight run and (a) an arm stopped at step 7 and resumed, (b) a core stopped mid-training by a real SIGTERM and resumed, (c) a run whose latest.pt was truncated before the resume. Any inequality is the counterexample. I found no mechanism that would make them differ (no dropout, batches drawn from the step number, optimiser and counters restored), so this is a gap in what the suite proves rather than a predicted failure.
- **Correct behaviour:** identical hashes.
- **Seam:** `--sigterm-at-step` for arms; for the core, patch `train.run.train_loop` to pass `sigterm_at` on the core call, or send SIGTERM when core_ckpt/latest.pt first appears (event, not sleep).
- **External facts:** none.
- **Safe to run:** yes, a few tiny runs after the suite ends.

## H11. Two sweep points can share one scale name, run folder and ledger

- **Where:** train/sweep.py:38-39 (`point_name`: budget to three significant figures, size as `n // 1000`), :123 and :214 (`{p[0]: p[3] ...}` keeps the last config silently).
- **Claim (could be false):** "Each point is its own scale, with its own run folder and ledger" (sweep.py:10).
- **Failure class:** 1.
- **Preconditions:** a sweep config with two module sizes in the same thousand (80000 and 80500), a size below 1000, or two budgets equal to three figures. The committed config does not have these.
- **Counterexample:** `points()` on such a config returns duplicate names; `plan` assigns the same name to two lanes (two processes in one folder, H6) or reports the first point as permanently stale once the second is trained. No training needed.
- **Correct behaviour:** `points()` refuses duplicate names.
- **Seam:** `points(load_sweep(tmp_config))`.
- **External facts:** none.
- **Safe to run:** yes, milliseconds.

## H12. The exam command unpickles checkpoints before it has verified anything about them

- **Where:** train/common.py:122 (`torch.load(path, weights_only=False)`), train/run.py:200; called from train/exam.py:199-203 and train/rescore.py:52-57 before the `state_hash` comparison.
- **Claim (could be false):** "No recorded score is trusted, and no folder is taken at its word"; protection against "passing the gate by editing or copying recorded results".
- **Failure class:** 6, 4.
- **Preconditions:** a checkpoint or core.pt that someone copied in or altered.
- **Counterexample:** a latest.pt whose pickle runs code on load (a harmless marker, e.g. sets an attribute on `train.exam`); `run_exams` executes it before any hash check. Such code could replace `evaluate_split` for the rest of the process without changing any fingerprinted file.
- **Correct behaviour:** `weights_only=True` (the payload is tensors and plain containers), or hash the file before loading.
- **Seam:** a crafted file in a copied runs folder.
- **External facts (need a source):** `torch.load(weights_only=False)` runs arbitrary pickle code; whether the checkpoint payload loads under `weights_only=True` in torch 2.16.
- **Safe to run:** yes with a marker-only payload in a temp folder.

## H13. A new secret file is readable by others until the chmod, and an existing path is checked before, not at, creation

- **Where:** train/exam.py:256-266 (`path.exists()`, `write_text`, then `chmod(0o600)`).
- **Claim (could be false):** "Nobody else should ever see that file".
- **Failure class:** 2.
- **Preconditions:** another local user or process, default umask.
- **Counterexample:** patch `Path.chmod` to record the file's mode at the moment it is called: 0o644 with the secret already inside. A path created between the check and the write is overwritten or followed (symlink).
- **Correct behaviour:** `os.open(path, O_WRONLY | O_CREAT | O_EXCL, 0o600)`.
- **Seam:** patch `pathlib.Path.chmod` in `train.exam`.
- **External facts:** none beyond POSIX file modes.
- **Safe to run:** yes.

## H14. A sweep asked for work it will not do exits 0, and a `--jobs` lane killed outside the training loop is not "stopped"

- **Where:** train/sweep.py:184-187 (`states` silently drops a seed not in the config), :224-232, :402-407; train/run.py:102-103 and :139-140 (SIGTERM handler only inside `train_loop`).
- **Claim (could be false):** exit 0 from `python -m train.sweep --seed N` means the seed's points are trained and current; a SIGTERM during a run gives the "run again to resume" exit 143.
- **Failure class:** 6.
- **Preconditions:** `--seed` not in the sweep's `seeds`, or `--budget` matching no budget; SIGTERM arriving while data is built or scores are computed (minutes per point).
- **Counterexample:** `train_all(seed=5, ...)` on the committed config returns [] and `main` exits 0 having trained nothing. For the signal: SIGTERM delivered while `score_run` runs (event set inside a wrapped `score_run`) ends the process with the default action, no message, no final-scoring state; the rerun must still finish correctly (expected to hold).
- **Correct behaviour:** an empty plan for an unknown seed or budget is an error; the signal case should at least resume cleanly.
- **Seam:** `plan`/`train_all` directly; wrapped `run.score_run`.
- **External facts:** none.
- **Safe to run:** first part yes (no training); second needs one tiny run.

---

## Claims examined and cleared (no hypothesis)

- Generator output does not depend on the interpreter's hash seed: ran `build_all(0, 300, 20, 20, 2)` and `vocabulary` under PYTHONHASHSEED 1, 2 and 77; identical hashes. (One scratch script in /tmp, deleted.)
- Decoy lines never print a real rule name: every token of every template formula is a mapped name, `X`, an operator, a digit, or the keywords `if`/`else` (checked over all templates).
- Decoy lines reach only the training pool: `add_decoys` is applied to `data["train"]` alone, after validation and all dev exams are drawn; final exams are built by `build_final` from undecorated draws.
- Decoy insertion cannot split a rule line: no template formula contains the `.` token used as the line end.
- Decoys change data hashes, so runs with and without them cannot share a fingerprint or a start-cache entry.
- `build_final` without the committed secret gives other exams: the stream is keyed by the secret string; nothing derived from the secret is written (item ids, exam hashes, error texts).
- A wrong secret under an unchanged config is refused (`_load_secret`); the gap is the config, H2.
- The training data loader never holds a final exam (`run_exams` checks; `build_all` has no path to `EXAMS`).
- Ledger lock: the lock file is separate, opened in append mode and never deleted, so the lock is not lost to a replaced inode; all writers repair, read and append under the exclusive lock.
- `_repair_tail`: a truncated JSON object cannot parse as complete, so "completed" is only taken for a whole record; the half line is copied aside and fsynced before the cut.
- Crash between result.json and the ledger line: repaired by rerunning the command, by `--rescore`, and by the sweep's "unregistered" state.
- A rescore interrupted between result.json and its ledger line is repaired by the next rescore.
- Stale checkpoint or core with another fingerprint is refused (`check_fingerprint`), including through the prev.pt fallback; a fallback to prev.pt in rescore or exam fails the weight-hash check instead of scoring older weights.
- Kill between the two renames of `save_checkpoint` (single writer): prev.pt remains and is loaded.
- SIGTERM inside `train_loop`: the handler only sets a flag, the step completes, the checkpoint is written, the old handler is restored; a signal during the checkpoint write is deferred.
- Evaluation during training (the quarter curve) cannot change weights as the code stands: no dropout, generation under `no_grad`, the torch generator is not used after initialisation.
- Batches do not depend on process state: drawn from `random.Random(f"{seed}/{tag}/{step}")`.
- `start_key` covers arm, seed, module size, core weights, data hashes, both source hashes, evaluation settings and model shape; I found no input of an untrained arm's scores outside it (apart from the runtime, H7, and the timing of the hash, H3).
- `check_result` taking data hashes from the result: sound while generator and data settings are in the training fingerprint, which they are.
- `shared_data` omits `decoy_lines` from its key and `pool_tokens` ignores decoys, but within one process every point has the same value; wrong only if one process serves two sweep configs.
- `plan` hands each unfinished point to exactly one lane; a stale result stops the plan.
- `atomic_write_text` under concurrent writers on one machine: unique temp names, last complete write wins.
- Copied or misnamed seed and run folders are refused by the exam inventory; a result's seed, arm and run_id must match its folder.
- Damage in the ledger: non-UTF-8 bytes surface as UnicodeDecodeError rather than LedgerDamaged (in `read_ledger` also for a torn tail), but always as an error, never silently.

## Not examined

- tasks/check1.py, tasks/check2.py, tasks/expr.py and tasks/floors.py (grading correctness), train/report.py, train/inspect.py, experiments/exp002_width/probe.py, the sweep's fitting functions.
- Arm E's operation accounting and the token/ops budget equality claims.
- Behaviour on macOS (no such machine): flock, `malloc_trim` fallback, torch kernels.
