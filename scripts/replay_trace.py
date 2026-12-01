"""Replay the supplied workload through the same broker used by the API."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from keysight_broker.broker import Broker, ValidationError


DEFAULT_TRACE = Path(__file__).resolve().parents[1] / "01a_trace.csv"
REQUIRED_FIELDS = {
    "submitted_at", "team", "gpus", "estimated_minutes", "actual_minutes",
    "priority", "outcome",
}
HOUR = 3600
WEEK = 7 * 24 * HOUR
START_TARGET_SECONDS = 10 * 60


@dataclass(frozen=True)
class Submission:
    csv_line: int
    submitted_at: int
    team: str
    gpus: int
    estimated_minutes: int
    actual_minutes: int
    priority: str
    outcome: str


def parse_timestamp(value: str) -> int:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    if timestamp.microsecond:
        raise ValueError("submitted_at must have whole-second precision")
    return int(timestamp.timestamp())


def load_trace(path: Path) -> tuple[list[Submission], list[dict]]:
    submissions = []
    rejected = []
    with path.open(newline="", encoding="utf-8-sig") as trace:
        reader = csv.DictReader(trace)
        missing_fields = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"missing trace columns: {', '.join(sorted(missing_fields))}")
        for row in reader:
            try:
                submission = Submission(
                    csv_line=reader.line_num,
                    submitted_at=parse_timestamp(row["submitted_at"] or ""),
                    team=row["team"],
                    gpus=int(row["gpus"]),
                    estimated_minutes=int(row["estimated_minutes"]),
                    actual_minutes=int(row["actual_minutes"]),
                    priority=row["priority"],
                    outcome=row["outcome"],
                )
            except (TypeError, ValueError) as error:
                rejected.append({"csv_line": reader.line_num, "reason": str(error)})
            else:
                submissions.append(submission)
    submissions.sort(key=lambda row: (row.submitted_at, row.csv_line))
    return submissions, rejected


def utc_week_start(timestamp: int) -> int:
    instant = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    monday = (instant - timedelta(days=instant.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0,
    )
    return int(monday.timestamp())


def utc_iso(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def timely_start_summary(count: int, accepted: int) -> dict:
    """Use all accepted jobs as the denominator, including those still waiting."""
    return {
        "count": count,
        "accepted": accepted,
        "percentage": round(100 * count / accepted, 3) if accepted else None,
    }


def wait_percentiles(jobs: list[dict]) -> dict:
    waits = defaultdict(list)
    submitted = Counter()
    for job in jobs:
        team = job["team"]
        submitted[team] += 1
        if job["started_at"] is not None:
            waits[team].append(job["started_at"] - job["submitted_at"])

    by_team = {}
    for team, total in sorted(submitted.items()):
        seconds = sorted(waits[team])
        timely = sum(wait <= START_TARGET_SECONDS for wait in seconds)
        result = {
            "submitted": total,
            "started": len(seconds),
            "starts_within_10_minutes": timely_start_summary(timely, total),
        }
        for percentile in (50, 95):
            minutes = None
            if seconds:
                wait_seconds = seconds[ceil(percentile * len(seconds) / 100) - 1]
                minutes = round(wait_seconds / 60, 3)
            result[f"p{percentile}"] = minutes
        by_team[team] = result
    return by_team


def drain(broker: Broker, trace_end: int) -> None:
    """Give late jobs and the idle reaper up to a week past the trace window."""
    for target in range(trace_end, trace_end + WEEK + HOUR, HOUR):
        broker.advance_to(target)
        active_jobs = any(job["status"] in {"queued", "running"} for job in broker.list_jobs())
        active_nodes = any(node["status"] in {"starting", "ready"} for node in broker.list_nodes())
        if not (active_jobs or active_nodes):
            break


def replay(path: Path, *, idle_minutes: int = 10, seed: int = 7) -> dict:
    submissions, rejected = load_trace(path)
    if not submissions:
        raise ValueError("the trace has no parseable submissions")
    rows = len(submissions) + len(rejected)
    start = utc_week_start(submissions[0].submitted_at)
    trace_end = utc_week_start(submissions[-1].submitted_at) + WEEK

    with TemporaryDirectory(prefix="keysight-replay-") as directory:
        broker = Broker(
            Path(directory) / "replay.sqlite3",
            idle_minutes=idle_minutes,
            seed=seed,
            start_time=start,
        )
        try:
            for row in submissions:
                broker.advance_to(row.submitted_at)
                try:
                    broker.submit_job(
                        client_key=f"trace-line-{row.csv_line}",
                        team=row.team,
                        gpus=row.gpus,
                        estimated_minutes=row.estimated_minutes,
                        priority=row.priority,
                        actual_minutes=row.actual_minutes,
                        outcome=row.outcome,
                    )
                except ValidationError as error:
                    rejected.append({
                        "csv_line": row.csv_line,
                        "team": row.team,
                        "gpus": row.gpus,
                        "reason": str(error),
                    })
            drain(broker, trace_end)
            jobs = broker.list_jobs()
            counts = Counter(job["status"] for job in jobs)
            end = broker.now()
            cost = broker.cost_report(start, end)
            trace_cost = cost if end == trace_end else broker.cost_report(start, trace_end)
        finally:
            broker.close()

    by_team = wait_percentiles(jobs)
    timely = sum(team["starts_within_10_minutes"]["count"] for team in by_team.values())
    return {
        "trace_file": path.name,
        "trace_rows": rows,
        "accepted": len(jobs),
        "rejected": sorted(rejected, key=lambda row: row["csv_line"]),
        "idle_minutes": idle_minutes,
        "seed": seed,
        "trace_start_utc": utc_iso(start),
        "trace_end_utc": utc_iso(trace_end),
        "simulation_end_utc": utc_iso(end),
        "job_statuses": dict(sorted(counts.items())),
        "wait_minutes_by_team": by_team,
        "starts_within_10_minutes": timely_start_summary(timely, len(jobs)),
        "trace_cost": trace_cost["total_cost"],
        "cost_including_drain": cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace", nargs="?", type=Path, default=DEFAULT_TRACE, help="CSV input (default: 01a_trace.csv)"
    )
    parser.add_argument("--idle-minutes", type=int, default=10, help="node idle timeout (default: 10)")
    parser.add_argument("--seed", type=int, default=7, help="fake provider seed (default: 7)")
    args = parser.parse_args()
    try:
        report = replay(args.trace, idle_minutes=args.idle_minutes, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
