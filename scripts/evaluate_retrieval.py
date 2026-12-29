import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from app.db.connection import get_connection
from app.evaluation.retrieval_dataset import EVALUATION_CASES
from app.evaluation.runner import evaluate_retrieval
from app.main import create_retriever

RESULTS_DIR = Path("data/evaluation/results")


def main() -> int:
    parser = argparse.ArgumentParser(description="Score retrieval on the sample documents' evaluation set.")
    parser.add_argument("-k", type=int, default=5, help="How many retrieved chunks to score (default 5)")
    args = parser.parse_args()

    with get_connection() as conn:
        try:
            report = evaluate_retrieval(create_retriever(conn), conn, EVALUATION_CASES, k=args.k)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1

    print(f"{'P@' + str(args.k):>6} {'R@' + str(args.k):>6} {'RR':>6}  question")
    for case in report.cases:
        print(f"{case.precision:6.2f} {case.recall:6.2f} {case.reciprocal_rank:6.2f}  {case.question}")
    print(
        f"{report.mean('precision'):6.2f} {report.mean('recall'):6.2f} {report.mean('reciprocal_rank'):6.2f}  "
        f"mean over {len(report.cases)} questions (RR mean = MRR)"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}.json"
    summary = {
        "k": report.k,
        "mean_precision": report.mean("precision"),
        "mean_recall": report.mean("recall"),
        "mrr": report.mean("reciprocal_rank"),
        "cases": [asdict(case) for case in report.cases],
    }
    path.write_text(json.dumps(summary, indent=2))
    print(f"\nDetails written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
