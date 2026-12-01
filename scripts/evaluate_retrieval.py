"""Run with python -m scripts.evaluate_retrieval from the project directory."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from keysight_broker.retrieval import FailureIndex, read_jsonl


@dataclass(frozen=True)
class QueryResult:
    qid: str
    query: str
    expected_ids: frozenset[str]
    candidate_ids: list[str]

    @property
    def result_ids(self) -> list[str]:
        return self.candidate_ids[:5]

    @property
    def relevant_candidate_ids(self) -> frozenset[str]:
        return self.expected_ids.intersection(self.candidate_ids)

    def precision_at(self, k: int) -> float:
        return sum(result_id in self.expected_ids for result_id in self.candidate_ids[:k]) / k

    def candidate_recall(self) -> float | None:
        if not self.expected_ids:
            return None
        return len(self.relevant_candidate_ids) / len(self.expected_ids)

    def max_precision_at(self, k: int) -> float:
        return min(k, len(self.relevant_candidate_ids)) / k


def evaluate(index: FailureIndex, queries: list[dict]) -> list[QueryResult]:
    return [
        QueryResult(
            qid=row["qid"],
            query=row["query"],
            expected_ids=frozenset(row["expected_ids"]),
            candidate_ids=index.ranked_ids(row["query"]),
        )
        for row in queries
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=root / "01b_failure_logs.jsonl")
    parser.add_argument("--queries", type=Path, default=root / "01c_retrieval_queries.jsonl")
    parser.add_argument("--stemming", action="store_true", help="evaluate optional Snowball stemming")
    parser.add_argument("--details", action="store_true", help="show rankings and labels by question")
    args = parser.parse_args()

    try:
        index = FailureIndex.from_jsonl(args.logs, stemming=args.stemming)
        queries = read_jsonl(args.queries)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    rows = evaluate(index, queries)
    answerable = [row for row in rows if row.expected_ids]
    no_answer = [row for row in rows if not row.expected_ids]

    if answerable:
        for k in (3, 5):
            precision = mean(row.precision_at(k) for row in answerable)
            print(f"P@{k}  {precision:.4f}  ({len(answerable)} answerable questions)")
        recall = mean(value for row in answerable if (value := row.candidate_recall()) is not None)
        print(f"Candidate recall  {recall:.4f}  (all ranked candidates, {len(answerable)} answerable questions)")
        for k in (3, 5):
            ceiling = mean(row.max_precision_at(k) for row in answerable)
            print(f"P@{k} ceiling from current candidates  {ceiling:.4f}")
    else:
        print("P@3 and P@5 are undefined without answerable questions.")

    top_three_hits = sum(row.precision_at(3) > 0 for row in answerable)
    print(f"Answerable questions with a relevant top-three result  {top_three_hits}/{len(answerable)}")
    empty_results = sum(not row.result_ids for row in no_answer)
    print(f"No-answer questions returning no results  {empty_results}/{len(no_answer)}")

    if args.details:
        for row in rows:
            outcome = (
                f"P@3={row.precision_at(3):.2f} P@5={row.precision_at(5):.2f}"
                if row.expected_ids else "no labelled match"
            )
            print(f"\n{row.qid}  {row.query}  ({outcome})")
            print(f"  Returned  {', '.join(row.result_ids) or '(none)'}")
            print(f"  Expected  {', '.join(sorted(row.expected_ids)) or '(none)'}")
            print(f"  Candidates  {len(row.candidate_ids)}")
            if row.expected_ids:
                relevant = row.relevant_candidate_ids
                missed = row.expected_ids - relevant
                print(f"  Relevant candidates  {len(relevant)}/{len(row.expected_ids)}")
                print(f"  Missing relevant IDs  {', '.join(sorted(missed)) or '(none)'}")


if __name__ == "__main__":
    main()
