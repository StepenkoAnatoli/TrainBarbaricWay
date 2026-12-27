# Kept counterexamples: break test of TrainBarbaricWay, 2026-12-25

Found on head `d21bbcf61b6b21f713d6dce1119154c4b8e42f0d` (PR #6, exp002-width; base `b4adb3b`).
Hypotheses written by a separate reviewer (Fable 5.2, fresh context): `hypotheses.md` beside this file.

Run from the top of a clone of the tree under test (the tests import from the current directory):

    python -m pytest /path/to/counterexamples/test_counterexamples.py -q -p no:cacheprovider -rfEs

Each test asserts what the code or its documentation claims. Red means the hypothesis reproduced; on a head
that fixes it the test passes. The whole file takes about 65 minutes on 2 CPU cores (it trains tiny runs).

| Id | Test | Claim tested (where) | Outcome on d21bbcf | Expected on a fixed head |
|----|------|----------------------|--------------------|--------------------------|
| H1 | test_H1_a_long_process_does_not_stamp_a_later_run_with_an_edited_files_fingerprint | run.py:10-17, a run's training fingerprint is the code that trained it | FAILED (reproduced) | passed |
| H2a | test_H2a_final_commitment_cannot_be_changed_after_training | exam.py:29-31, the commitment is fixed before training | FAILED: exams opened for 6 runs under a commitment chosen after training | passed |
| H2b | test_H2b_gate_threshold_is_bound_to_the_training_fingerprint | exam.py:76-77, the gate threshold is part of every run's fingerprint | FAILED (gate_score, transfer_margin, final_commitment not in TRAIN fingerprint) | passed |
| H3 | test_H3_a_grading_edit_during_scoring_is_not_stamped_as_current | run.py:16 / SPEC 20.7, a result is scored under the current evaluation code | FAILED (stamped with the edited file's hash) | passed |
| H4 | test_H4_final_exams_are_not_opened_a_second_time | SPEC: final exams opened once | FAILED: exam ledger has 12 records | passed |
| H5 | test_H5_rescoring_back_to_the_old_grading_leaves_a_usable_ledger | README: after a grading change, --rescore is enough | FAILED: EvidenceMismatch after A to B to A | passed |
| H6 | test_H6_two_writers_of_one_checkpoint_folder_leave_a_readable_checkpoint | common.save_checkpoint, written safely | FAILED: FileNotFoundError, no latest.pt left | passed |
| H7 | test_H7_weights_do_not_depend_on_the_cpu_kernels_chosen | run.py:246, same seed gives the same numbers on any CPU | FAILED: weights differ between AVX512 and DEFAULT dispatch | passed (or the claim narrowed) |
| H8 | test_H8_a_swapped_core_is_refused_by_the_exam | exam.py, every checkpoint's weights hash to its result | FAILED: exams opened for 6 runs on a swapped core | passed |
| H10 | test_H10_an_interrupted_arm_resumes_to_the_same_weights | run.py, a stopped run resumes from its checkpoint | passed (NO REPRODUCTION: identical checkpoint_sha) | passed |
| H11 | test_H11_sweep_points_never_share_a_name | sweep.py:10, each point has its own run folder | FAILED: two points named sweepM-c1.00e09-n80k | passed (fixed: 4d804a8) |
| H12 | test_H12_the_exam_runs_no_code_from_a_checkpoint_file | exam.py, nothing in a checkpoint is taken at its word | FAILED: loading latest.pt ran code (pickle) | passed |
| H13 | test_H13_a_new_secret_is_never_readable_by_others | README: nobody else should see the secret | FAILED: file was 0o644 with the secret before chmod | passed |
| H14 | test_H14_a_sweep_for_a_seed_it_does_not_have_fails | exit 0 from `train.sweep --seed N` means points were trained | FAILED: --seed 5 exited 0 with 0 points | passed (fixed: 4d804a8) |

H9 (checkpoint durability without fsync across power loss) has no test: UNVERIFIED, it needs a power cut or a
filesystem fault injector.

Outcome log of the run on d21bbcf: 13 failed, 1 passed in 3925.81 s.
