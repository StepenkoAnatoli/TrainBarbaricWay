"""Print markdown summaries of a ledger.

    python -m train.report runs/smoke/ledger.jsonl
"""
import json
import sys

from tasks.gen import DEV_EXAMS as EXAMS

TASKS = ["solve", "check", "plan", "unanswerable"]


def _g(stats, key):
    g = stats["groups"].get(key)
    return "-" if not g else f"{g['grounded']}/{g['n']}"


def main(path):
    runs = [json.loads(line) for line in open(path) if line.strip()]
    runs.sort(key=lambda r: (r.get("budget_by", "tokens"), r["arm"], r["seed"]))
    print("Grounded score on the development exams, percent:\n")
    print("| Run id | Budget | Validation | " + " | ".join(e[4:].capitalize() for e in EXAMS) + " | Unseen gain |")
    print("|---|---|---:|" + "---:|" * len(EXAMS) + "---:|")
    floor = runs[0].get("floors")
    if floor:
        cells = " | ".join(f"{floor[e]['grounded']:.0f}" for e in EXAMS)
        print(f"| *guessing floor* | | {floor['val']['grounded']:.0f} | {cells} | |")
    for r in runs:
        scores = " | ".join(f"{r['final'][e]['score']:.0f}" for e in EXAMS)
        print(f"| {r['run_id']} | {r.get('budget_by', 'tokens')} | {r['final']['val']['score']:.0f} | {scores} | "
              f"{r['dev_unseen_gain_points']:+.0f} |")
    print("\nGrounded, consistent and answer-only scores, percent:\n")
    print("| Run id | Validation: grounded / consistent / answer | Dev seen: grounded / consistent / answer |")
    print("|---|---:|---:|")
    for r in runs:
        v, s = r["final"]["val"], r["final"]["dev_seen"]
        print(f"| {r['run_id']} | {v['score']:.0f} / {v['consistent_score']:.0f} / {v['answer_score']:.0f} | "
              f"{s['score']:.0f} / {s['consistent_score']:.0f} / {s['answer_score']:.0f} |")
    print("\nDevelopment unseen exam by group, grounded correct out of total:\n")
    print("| Run id | " + " | ".join(TASKS) + " | renamed rules | novel rules |")
    print("|---|" + "---:|" * (len(TASKS) + 2))
    for r in runs:
        u = r["final"]["dev_unseen"]
        cells = " | ".join(_g(u, "task:" + t) for t in TASKS)
        print(f"| {r['run_id']} | {cells} | {_g(u, 'structure:renamed')} | {_g(u, 'structure:novel')} |")
    print("\nCost and behaviour:\n")
    print("| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | "
          "Confident errors, unseen | Tool calls per answer | Router accuracy, validation |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        t, u = r["train"], r["final"]["dev_unseen"]
        router = r["final"]["val"]["router_accuracy"]
        print(f"| {r['run_id']} | {t['tokens']:,} | {t['supervised_tokens']:,} | {t['padded_tokens']:,} | "
              f"{t['est_operations']:.2e} | {t['seconds']:.0f} | {u['confident_error_rate']:.0f} | "
              f"{u['tool_calls_per_answer']:.2f} | {'n/a' if router is None else f'{router:.0f}'} |")


if __name__ == "__main__":
    main(sys.argv[1])
