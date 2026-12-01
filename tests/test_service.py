import json
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from keysight_broker.api import BrokerHTTPServer
from keysight_broker.broker import Broker
from keysight_broker.retrieval import FailureIndex, FailureRecord, read_jsonl
from scripts.evaluate_retrieval import QueryResult, evaluate
from scripts.replay_trace import wait_percentiles


class ServiceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "test.sqlite3"
        self.broker = Broker(self.db_path)
        self.addCleanup(self.broker.close)

    def start_http(self):
        corpus = Path(__file__).resolve().parents[1] / "01b_failure_logs.jsonl"
        index = FailureIndex.from_jsonl(corpus)
        server = BrokerHTTPServer(("127.0.0.1", 0), self.broker, index)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.base_url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, *, method="GET", body=None, key=None):
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Idempotency-Key"] = key
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def test_occupied_port_explains_how_to_retry(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            result = subprocess.run(
                [sys.executable, "-m", "keysight_broker", "--port", str(port), "--db", ":memory:"],
                capture_output=True,
                text=True,
                timeout=5,
            )

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"127.0.0.1:{port} is already in use", result.stderr)
        self.assertIn("--port 0", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_concurrent_http_retries_create_one_job(self):
        self.start_http()
        payload = {"team": "vision", "gpus": 2, "estimated_minutes": 60, "priority": "normal"}

        def submit():
            return self.request("/jobs", method="POST", body=payload, key="client-1")

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(submit)
            second = pool.submit(submit)
            responses = [first.result(), second.result()]

        self.assertCountEqual([status for status, _ in responses], [200, 201])
        job_id = responses[0][1]["id"]
        self.assertEqual(responses[1][1]["id"], job_id)
        self.assertEqual([job["id"] for job in self.broker.list_jobs()], [job_id])
        self.assertEqual(self.request(f"/jobs/{job_id}")[1]["status"], "queued")
        self.assertEqual(self.request("/queue")[1]["jobs"][0]["id"], job_id)
        changed = {**payload, "gpus": 4}
        self.assertEqual(self.request("/jobs", method="POST", body=changed, key="client-1")[0], 409)

    def test_http_retrieval_preserves_missing_fix_and_validates_limit(self):
        self.start_http()
        query = {"query": "container killed with exit code 137", "limit": 2}
        status, payload = self.request("/retrieve", method="POST", body=query)
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["results"]), 2)
        self.assertIn(payload["results"][0]["id"], {"F911", "F912"})
        self.assertEqual(payload["results"][0]["resolution"], "")
        status, _ = self.request("/retrieve", method="POST", body={**query, "limit": True})
        self.assertEqual(status, 400)

    def test_restart_keeps_clock_jobs_nodes_and_cost_then_cancels(self):
        job, _ = self.broker.submit_job(
            client_key="restart", team="vision", gpus=1, estimated_minutes=60, priority="normal"
        )
        self.broker.advance_to(1800)
        self.assertEqual(self.broker.get_job(job["id"])["status"], "running")
        before = self.broker.list_jobs(), self.broker.list_nodes(), self.broker.cost_report()

        restarted = Broker(self.db_path)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.now(), 1800)
        self.assertEqual((restarted.list_jobs(), restarted.list_nodes(), restarted.cost_report()), before)
        cancelled = restarted.cancel_job(job["id"])
        self.assertEqual(cancelled["status"], "cancelled")
        restarted.advance_to(2500)
        self.assertFalse(any(node["status"] in {"starting", "ready"} for node in restarted.list_nodes()))

    def test_provider_outage_keeps_queue_usable(self):
        broker = Broker(":memory:", seed=11)
        self.addCleanup(broker.close)
        request = {"team": "vision", "gpus": 1, "estimated_minutes": 60, "priority": "normal"}
        first, _ = broker.submit_job(client_key="first", **request)
        second, _ = broker.submit_job(client_key="second", **request)
        broker.advance_to(899)
        self.assertEqual(broker.list_nodes(), [])
        self.assertEqual(len(broker.list_queue()), 2)
        self.assertEqual(broker.cancel_job(first["id"])["status"], "cancelled")
        broker.advance_to(2400)
        self.assertEqual(broker.get_job(second["id"])["status"], "running")

    def test_running_cancellation_frees_capacity_for_the_same_team(self):
        request = {"gpus": 2, "estimated_minutes": 60, "priority": "normal"}
        original, _ = self.broker.submit_job(client_key="original", team="vision", **request)
        self.broker.advance_to(1800)
        node_id = self.broker.get_job(original["id"])["node_id"]
        other, _ = self.broker.submit_job(client_key="other", team="speech", **request)
        self.assertEqual(other["status"], "queued")
        same, _ = self.broker.submit_job(client_key="same", team="vision", **request)
        self.assertEqual(same["node_id"], node_id)
        self.broker.cancel_job(same["id"])
        node = next(node for node in self.broker.list_nodes() if node["id"] == node_id)
        self.assertEqual(node["available_gpus"], 2)

    def test_minimum_billing_and_disjoint_cost_windows(self):
        self.broker.submit_job(
            client_key="cost", team="vision", gpus=1, estimated_minutes=120, priority="normal"
        )
        self.broker.advance_to(3600)
        first = self.broker.cost_report(0, 60)
        second = self.broker.cost_report(60, 3600)
        total = self.broker.cost_report()
        self.assertAlmostEqual(first["total_cost"], 1 / 6)
        self.assertEqual(first["total_gpu_hours"], 0)
        self.assertAlmostEqual(total["total_cost"], 1)
        self.assertAlmostEqual(first["total_cost"] + second["total_cost"], total["total_cost"])

    def test_precision_counts_unfilled_ranks_as_misses(self):
        result = QueryResult("test", "query", frozenset({"A", "B"}), ["A"])
        self.assertEqual(result.precision_at(3), 1 / 3)
        self.assertEqual(result.precision_at(5), 1 / 5)


class AnalysisTest(unittest.TestCase):
    def test_search_requires_failure_evidence_before_ranking(self):
        index = FailureIndex([
            FailureRecord(
                "failure",
                "vision",
                "The GPU run failed with gradient overflow, code 401",
                "Training diverged: add clipping and notify the team",
            ),
        ])

        for query in ("Can I run on one GPU?", "How do I rename the team?", "How do I add a colleague?"):
            with self.subTest(query=query):
                self.assertEqual(index.search(query), [])
        for query in ("401", "gradients in training", "clipping notify"):
            with self.subTest(query=query):
                self.assertEqual([hit["id"] for hit in index.search(query)], ["failure"])

    def test_supplied_questions_return_relevant_hits_or_abstain(self):
        project = Path(__file__).resolve().parents[1]
        questions = read_jsonl(project / "01c_retrieval_queries.jsonl")
        modes = [False, True] if find_spec("snowballstemmer") else [False]
        for stemming in modes:
            index = FailureIndex.from_jsonl(project / "01b_failure_logs.jsonl", stemming=stemming)
            for result in evaluate(index, questions):
                with self.subTest(qid=result.qid, stemming=stemming):
                    if result.expected_ids:
                        self.assertGreater(result.precision_at(3), 0)
                    else:
                        self.assertEqual(result.result_ids, [])

    def test_numeric_job_references_do_not_match_failure_codes(self):
        records = [
            FailureRecord("oom", "vision", "Container exited with code 137 (OOMKilled)", "Reduce batch size"),
            FailureRecord("auth", "speech", "HTTP 401 Unauthorized", "Renew the token"),
        ]
        modes = [False, True] if find_spec("snowballstemmer") else [False]
        for stemming in modes:
            index = FailureIndex(records, stemming=stemming)
            for query, expected in (
                ("Can I view job 137 in the queue?", []),
                ("When will job 137 run?", []),
                ("Why is job `137` still in the queue?", []),
                ("What happened to job_id=#137?", []),
                ("137", ["oom"]),
                ("exit code 137", ["oom"]),
                ("Job `401` exited with code 137", ["oom"]),
                ("Job 137 exited with code 137", ["oom"]),
            ):
                with self.subTest(query=query, stemming=stemming):
                    self.assertEqual([hit["id"] for hit in index.search(query)], expected)

    def test_candidate_metrics_include_relevant_records_below_the_display_cutoff(self):
        records = [
            FailureRecord(failure_id, "vision", "Container exited with code 137", "")
            for failure_id in "ABCDEFG"
        ]
        records.append(FailureRecord("H", "vision", "CUDA out of memory while allocating a tensor", ""))
        index = FailureIndex(records)
        result, = evaluate(index, [
            {"qid": "test", "query": "137", "expected_ids": ["A", "F", "G", "H"]},
        ])

        self.assertEqual(result.candidate_ids, list("ABCDEFG"))
        self.assertEqual(result.result_ids, list("ABCDE"))
        self.assertEqual(result.precision_at(3), 1 / 3)
        self.assertEqual(result.precision_at(5), 1 / 5)
        self.assertEqual(result.candidate_recall(), 3 / 4)
        self.assertEqual(result.max_precision_at(3), 1)
        self.assertEqual(result.max_precision_at(5), 3 / 5)

    def test_hyphenated_query_matches_joined_and_split_terms(self):
        index = FailureIndex([
            FailureRecord("compact", "vision", "Collective ALLREDUCE timeout", ""),
            FailureRecord("split", "speech", "Reduce CPU load", ""),
        ])

        self.assertCountEqual(
            [result["id"] for result in index.search("ALL-REDUCE")],
            ["compact", "split"],
        )
        self.assertEqual([result["id"] for result in index.search("all reduce")], ["split"])

    def test_lowercase_query_matches_a_mixed_case_identifier(self):
        index = FailureIndex([
            FailureRecord("mixed", "vision", "Input contains NaN", ""),
            FailureRecord("lower", "vision", "Loss is nan", ""),
        ])

        self.assertCountEqual([result["id"] for result in index.search("nan")], ["mixed", "lower"])

    def test_repeated_timings_do_not_hide_distinct_warning_codes_or_change_returned_logs(self):
        warn = "WARN slow dataloader: 123 ms per batch"
        codes = "\nWARN HTTP request failed with 401\nWARN HTTP request failed with 403"
        repeated = warn + "\nWARN slow dataloader: 456.5 ms per batch" + codes
        index = FailureIndex([
            FailureRecord("repeated", "vision", repeated, ""),
            FailureRecord("single", "vision", warn + codes, ""),
        ])

        results = index.search("403")
        self.assertEqual([result["id"] for result in results], ["repeated", "single"])
        self.assertEqual(results[0]["score"], results[1]["score"])
        self.assertEqual(results[0]["log"], repeated)

    @unittest.skipUnless(find_spec("snowballstemmer"), "optional Snowball dependency")
    def test_stemming_requires_two_matches_in_one_record_when_query_has_no_literal_terms(self):
        index = FailureIndex([
            FailureRecord("both", "vision", "Query request returned code 401", ""),
            FailureRecord("query", "speech", "Query accepted", ""),
            FailureRecord("request", "nlp", "Request timed out", ""),
        ], stemming=True)

        self.assertEqual(index.search("queries"), [])
        self.assertEqual([hit["id"] for hit in index.search("queries requests")], ["both"])
        self.assertEqual([hit["id"] for hit in index.search("401")], ["both"])

    def test_10_minute_start_metric_includes_cutoff_and_unstarted_jobs(self):
        jobs = [
            {"team": "vision", "submitted_at": 100, "started_at": 700},
            {"team": "vision", "submitted_at": 100, "started_at": 701},
            {"team": "vision", "submitted_at": 100, "started_at": None},
            {"team": "speech", "submitted_at": 100, "started_at": None},
        ]
        waits = wait_percentiles(jobs)

        self.assertEqual(
            waits["vision"]["starts_within_10_minutes"],
            {"count": 1, "accepted": 3, "percentage": 33.333},
        )
        self.assertEqual(
            waits["speech"]["starts_within_10_minutes"],
            {"count": 0, "accepted": 1, "percentage": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
