"""Print a markdown summary of a ledger.

    python -m train.report runs/smoke/ledger.jsonl
"""
import json
import sys

from tasks.gen import EXAMS


def main(path):
    runs = [json.loads(line) for line in open(path) if line.strip()]
    runs.sort(key=lambda r: (r["arm"], r["seed"]))
    print("| Arm | Seed | Validation | " + " | ".join(e.capitalize() for e in EXAMS)
          + " | Unseen at start | Unseen gain | Run id |")
    print("|---|---:|---:|" + "---:|" * len(EXAMS) + "---:|---:|---|")
    for r in runs:
        scores = " | ".join(f"{r['final'][e]['score']:.0f}" for e in EXAMS)
        print(f"| {r['arm']} | {r['seed']} | {r['final']['val']['score']:.0f} | {scores} | "
              f"{r['start']['unseen']['score']:.0f} | {r['unseen_gain_points']:+.0f} | {r['run_id']} |")
    print()
    print("| Arm | Seed | Confident errors, unseen | Tokens per answer | Tool calls per answer | "
          "Training tokens | Training seconds | Est. operations | Router accuracy, validation |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        u, t = r["final"]["unseen"], r["train"]
        router = r["final"]["val"]["router_accuracy"]
        print(f"| {r['arm']} | {r['seed']} | {u['confident_error_rate']:.0f} | {u['tokens_per_answer']:.1f} | "
              f"{u['tool_calls_per_answer']:.2f} | {t['tokens']:,} | {t['seconds']:.0f} | {t['est_operations']:.2e} | "
              f"{'n/a' if router is None else f'{router:.0f}'} |")


if __name__ == "__main__":
    main(sys.argv[1])
