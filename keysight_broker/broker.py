"""SQLite-backed, deterministic simulation of a team-isolated GPU broker."""

import sqlite3
from contextlib import contextmanager
from random import Random
from threading import RLock


# (GPUs, cents per node-hour), from smallest to largest.
NODE_TYPES = {"gpu-s": (1, 100), "gpu-m": (4, 450), "gpu-l": (8, 850)}
MAX_NODES = 10
MIN_BILL_SECONDS = 10 * 60
CAPACITY_WINDOW_SECONDS = 15 * 60
CAPACITY_RETRY_SECONDS = 2 * 60
VALID_GPUS = (1, 2, 4, 8)
PRIORITIES = ("low", "normal", "high")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")
# Leave headroom for adding an accepted duration to an accepted timestamp in SQLite.
MAX_SIM_VALUE = (1 << 62) - 1


class ValidationError(ValueError):
    pass


class ConflictError(ValueError):
    pass


class NotFoundError(LookupError):
    pass


class CapacityUnavailable(Exception):
    pass


_SCHEMA = """
CREATE TABLE IF NOT EXISTS broker_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    start_time INTEGER NOT NULL,
    now INTEGER NOT NULL,
    idle_seconds INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    retry_at INTEGER
);

CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY,
    node_type TEXT NOT NULL,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    hourly_cents INTEGER NOT NULL,
    status TEXT NOT NULL,
    launched_at INTEGER NOT NULL,
    boot_event_at INTEGER NOT NULL,
    boot_fails INTEGER NOT NULL,
    ready_at INTEGER,
    idle_since INTEGER,
    released_at INTEGER
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    client_key TEXT NOT NULL UNIQUE,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes INTEGER NOT NULL,
    priority TEXT NOT NULL,
    run_seconds INTEGER NOT NULL,
    planned_outcome TEXT NOT NULL,
    submitted_at INTEGER NOT NULL,
    status TEXT NOT NULL,
    node_id INTEGER REFERENCES nodes(id),
    started_at INTEGER,
    due_at INTEGER,
    ended_at INTEGER
);

CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status, due_at);
CREATE INDEX IF NOT EXISTS jobs_by_node ON jobs(node_id, status);
CREATE INDEX IF NOT EXISTS nodes_by_status ON nodes(status, boot_event_at);
"""

_JOB_FIELDS = """id, team, gpus, estimated_minutes, priority, submitted_at,
                 started_at, ended_at, status, node_id"""
_QUEUE_ORDER = "CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, id"


def _integer(value, field, minimum=0, maximum=MAX_SIM_VALUE):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValidationError(f"{field} must be an integer between {minimum} and {maximum}")


def _nonblank(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a nonempty string")


def _overlap(start, end, window_start, window_end):
    return max(0, min(end, window_end) - max(start, window_start))


class FakeProvider:
    """Change node rows in the broker transaction so provider state survives a restart."""

    def __init__(self, connection, seed):
        self.db = connection
        self.seed = seed

    def launch_node(self, node_type, team, now):
        window = now // CAPACITY_WINDOW_SECONDS
        if Random(f"{self.seed}:capacity:{window}").random() < 0.08:
            raise CapacityUnavailable(f"{node_type} is temporarily unavailable")

        node_id = self.db.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM nodes").fetchone()[0]
        rng = Random(f"{self.seed}:boot:{node_id}")
        boot_fails = rng.random() < 0.03
        boot_delay = 15 * 60 if boot_fails else rng.randint(4 * 60, 8 * 60)
        gpus, hourly_cents = NODE_TYPES[node_type]
        self.db.execute(
            """INSERT INTO nodes
               (id, node_type, team, gpus, hourly_cents, status, launched_at, boot_event_at, boot_fails)
               VALUES (?, ?, ?, ?, ?, 'starting', ?, ?, ?)""",
            (node_id, node_type, team, gpus, hourly_cents, now, now + boot_delay, boot_fails),
        )
        return node_id

    def finish_boots(self, now):
        self.db.execute(
            """UPDATE nodes SET status = 'failed', released_at = ?
               WHERE status = 'starting' AND boot_event_at <= ? AND boot_fails = 1""",
            (now, now),
        )
        self.db.execute(
            """UPDATE nodes SET status = 'ready', ready_at = ?, idle_since = ?
               WHERE status = 'starting' AND boot_event_at <= ?""",
            (now, now, now),
        )

    def terminate_node(self, node_id, now):
        self.db.execute(
            "UPDATE nodes SET status = 'terminated', released_at = ? WHERE id = ?",
            (now, node_id),
        )


class Broker:
    """Expose broker operations. All timestamps are integer simulated seconds."""

    def __init__(self, db_path, *, idle_minutes=10, seed=7, start_time=0):
        _integer(idle_minutes, "idle_minutes", maximum=MAX_SIM_VALUE // 60)
        _integer(seed, "seed")
        _integer(start_time, "start_time")
        self._lock = RLock()
        self._db = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(_SCHEMA)
            with self._transaction():
                self._db.execute(
                    """INSERT OR IGNORE INTO broker_state (id, start_time, now, idle_seconds, seed)
                       VALUES (1, ?, ?, ?, ?)""",
                    (start_time, start_time, idle_minutes * 60, seed),
                )
                state = self._db.execute("SELECT * FROM broker_state WHERE id = 1").fetchone()
                self._idle_seconds = state["idle_seconds"]
                self._provider = FakeProvider(self._db, state["seed"])
        except BaseException:
            self._db.close()
            raise

    def close(self):
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self, *, write=True):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise

    def _now(self):
        return self._db.execute("SELECT now FROM broker_state WHERE id = 1").fetchone()["now"]

    def now(self):
        with self._lock:
            return self._now()

    def submit_job(
        self, *, client_key, team, gpus, estimated_minutes, priority,
        actual_minutes=None, outcome="succeeded",
    ):
        """Register a job once. Actual minutes and outcome are simulator inputs for replay."""
        _nonblank(client_key, "client_key")
        _nonblank(team, "team")
        team = team.strip()
        if type(gpus) is not int or gpus not in VALID_GPUS:
            raise ValidationError("gpus must be one of 1, 2, 4, or 8")
        _integer(estimated_minutes, "estimated_minutes", 1, MAX_SIM_VALUE // 60)
        if priority not in PRIORITIES:
            raise ValidationError("priority must be low, normal, or high")
        if actual_minutes is None:
            actual_minutes = estimated_minutes
        _integer(actual_minutes, "actual_minutes", 1, MAX_SIM_VALUE // 60)
        if outcome not in TERMINAL_STATUSES:
            raise ValidationError("outcome must be succeeded, failed, or cancelled")

        submitted = (team, gpus, estimated_minutes, priority, actual_minutes * 60, outcome)
        with self._transaction():
            match = self._db.execute(
                """SELECT id, team, gpus, estimated_minutes, priority, run_seconds, planned_outcome
                   FROM jobs WHERE client_key = ?""",
                (client_key,),
            ).fetchone()
            if match is not None:
                if tuple(match)[1:] != submitted:
                    raise ConflictError("client key already used for a different submission")
                return self._get_job(match["id"]), False

            now = self._now()
            inserted = self._db.execute(
                """INSERT INTO jobs (client_key, team, gpus, estimated_minutes, priority,
                                     run_seconds, planned_outcome, submitted_at, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued')""",
                (client_key, *submitted, now),
            )
            self._settle(now)
            return self._get_job(inserted.lastrowid), True

    def _get_job(self, job_id):
        row = self._db.execute(f"SELECT {_JOB_FIELDS} FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"job {job_id} does not exist")
        return dict(row)

    def get_job(self, job_id):
        with self._lock:
            return self._get_job(job_id)

    def list_jobs(self):
        with self._lock:
            return [dict(row) for row in self._db.execute(f"SELECT {_JOB_FIELDS} FROM jobs ORDER BY id")]

    def list_queue(self):
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_JOB_FIELDS} FROM jobs WHERE status = 'queued' ORDER BY {_QUEUE_ORDER}"
            )
            return [dict(row) for row in rows]

    def list_nodes(self):
        with self._lock:
            rows = self._db.execute(
                """SELECT n.id, n.node_type, n.team, n.gpus, n.status, n.launched_at, n.ready_at,
                          n.idle_since, n.released_at,
                          CASE WHEN n.status = 'ready' THEN n.gpus - COALESCE(SUM(j.gpus), 0)
                               ELSE 0 END AS available_gpus
                   FROM nodes n
                   LEFT JOIN jobs j ON j.node_id = n.id AND j.status = 'running'
                   GROUP BY n.id ORDER BY n.id"""
            )
            return [dict(row) for row in rows]

    def cancel_job(self, job_id):
        return self._end_job(job_id, "cancelled", allowed=("queued", "running"))

    def complete_job(self, job_id, outcome="succeeded"):
        if outcome not in ("succeeded", "failed"):
            raise ValidationError("completion outcome must be succeeded or failed")
        return self._end_job(job_id, outcome, allowed=("running",))

    def _end_job(self, job_id, status, *, allowed):
        with self._transaction():
            job = self._get_job(job_id)
            if job["status"] == status:
                return job
            if job["status"] not in allowed:
                raise ConflictError(f"cannot mark a {job['status']} job as {status}")
            now = self._now()
            self._finish_job(job["id"], job["node_id"], status, now)
            self._settle(now)
            return self._get_job(job_id)

    def _finish_job(self, job_id, node_id, status, now):
        self._db.execute(
            "UPDATE jobs SET status = ?, ended_at = ?, due_at = NULL WHERE id = ?",
            (status, now, job_id),
        )
        if node_id is not None:
            self._db.execute(
                """UPDATE nodes SET idle_since = ? WHERE id = ? AND NOT EXISTS
                   (SELECT 1 FROM jobs WHERE node_id = ? AND status = 'running')""",
                (now, node_id, node_id),
            )

    def advance_to(self, target_time):
        """Advance through each due event in order, even for a large clock jump."""
        _integer(target_time, "target_time")
        with self._transaction():
            if target_time < self._now():
                raise ValidationError("cannot move the simulated clock backward")
            next_event = self._next_event()
            while next_event is not None and next_event <= target_time:
                self._settle(next_event)
                next_event = self._next_event()
            self._db.execute("UPDATE broker_state SET now = ? WHERE id = 1", (target_time,))
        return target_time

    def _next_event(self):
        return self._db.execute(
            """SELECT MIN(event_at) FROM (
                   SELECT MIN(due_at) AS event_at FROM jobs WHERE status = 'running'
                   UNION ALL SELECT MIN(boot_event_at) FROM nodes WHERE status = 'starting'
                   UNION ALL SELECT MIN(idle_since) + ? FROM nodes WHERE status = 'ready'
                   UNION ALL SELECT retry_at FROM broker_state WHERE id = 1
               )""",
            (self._idle_seconds,),
        ).fetchone()[0]

    def _settle(self, now):
        finished = self._db.execute(
            """SELECT id, node_id, planned_outcome FROM jobs
               WHERE status = 'running' AND due_at <= ? ORDER BY id""",
            (now,),
        ).fetchall()
        for job in finished:
            self._finish_job(job["id"], job["node_id"], job["planned_outcome"], now)
        self._provider.finish_boots(now)
        self._dispatch(now)

        expired = self._db.execute(
            """SELECT id FROM nodes WHERE status = 'ready' AND idle_since + ? <= ? ORDER BY id""",
            (self._idle_seconds, now),
        ).fetchall()
        for node in expired:
            self._provider.terminate_node(node["id"], now)
        if expired:
            self._dispatch(now)

    def _dispatch(self, now):
        self._db.execute("UPDATE broker_state SET retry_at = NULL WHERE retry_at <= ?", (now,))
        launch_blocked = self._db.execute("SELECT retry_at FROM broker_state").fetchone()[0] is not None
        queue = self._db.execute(
            f"SELECT id, team, gpus FROM jobs WHERE status = 'queued' ORDER BY {_QUEUE_ORDER}"
        ).fetchall()
        if not queue:
            return
        nodes = self._db.execute(
            """SELECT n.id, n.team, n.status, n.gpus - COALESCE(SUM(j.gpus), 0) AS free_gpus
               FROM nodes n LEFT JOIN jobs j ON j.node_id = n.id AND j.status = 'running'
               WHERE n.status IN ('ready', 'starting')
               GROUP BY n.id"""
        )
        ready, starting = {}, {}
        for node in nodes:
            pool = ready if node["status"] == "ready" else starting
            pool[node["id"]] = (node["team"], node["free_gpus"])

        for job in queue:
            team, gpus = job["team"], job["gpus"]
            node_id = self._fit(ready, team, gpus)
            if node_id is not None:
                self._start_job(job["id"], node_id, now)
                ready[node_id] = (team, ready[node_id][1] - gpus)
                continue

            node_id = self._fit(starting, team, gpus)
            if node_id is not None:
                # Count expected boot capacity for this pass without assigning the job yet.
                starting[node_id] = (team, starting[node_id][1] - gpus)
                continue
            if launch_blocked or len(ready) + len(starting) >= MAX_NODES:
                continue

            node_type = next(kind for kind, (size, _) in NODE_TYPES.items() if size >= gpus)
            try:
                node_id = self._provider.launch_node(node_type, team, now)
            except CapacityUnavailable:
                retry_at = now + CAPACITY_RETRY_SECONDS
                self._db.execute("UPDATE broker_state SET retry_at = ? WHERE id = 1", (retry_at,))
                launch_blocked = True
            else:
                starting[node_id] = (team, NODE_TYPES[node_type][0] - gpus)

    @staticmethod
    def _fit(pool, team, gpus):
        fits = [(free, node_id) for node_id, (owner, free) in pool.items() if owner == team and free >= gpus]
        return min(fits)[1] if fits else None

    def _start_job(self, job_id, node_id, now):
        self._db.execute(
            """UPDATE jobs SET status = 'running', node_id = ?, started_at = ?, due_at = ? + run_seconds
               WHERE id = ?""",
            (node_id, now, now, job_id),
        )
        self._db.execute("UPDATE nodes SET idle_since = NULL WHERE id = ?", (node_id,))

    def cost_report(self, start_time=None, end_time=None):
        """By-team GPU hours and provider cost in dollars over [start_time, end_time)."""
        with self._transaction(write=False):
            state = self._db.execute("SELECT start_time, now FROM broker_state").fetchone()
            start = state["start_time"] if start_time is None else start_time
            end = state["now"] if end_time is None else end_time
            _integer(start, "start_time")
            _integer(end, "end_time")
            if not start <= end <= state["now"]:
                raise ValidationError("cost window must satisfy start_time <= end_time <= simulated time")

            totals = {
                row["team"]: [0, 0]
                for row in self._db.execute("SELECT DISTINCT team FROM jobs WHERE submitted_at < ?", (end,))
            }
            if start < end:
                self._sum_usage(totals, start, end)
            return {
                "start_time": start,
                "end_time": end,
                "teams": {
                    team: {"gpu_hours": gpu_seconds / 3600, "cost": cent_seconds / 360_000}
                    for team, (gpu_seconds, cent_seconds) in sorted(totals.items())
                },
                "total_gpu_hours": sum(usage[0] for usage in totals.values()) / 3600,
                "total_cost": sum(usage[1] for usage in totals.values()) / 360_000,
            }

    def _sum_usage(self, totals, start, end):
        jobs = self._db.execute(
            """SELECT team, gpus, started_at, ended_at FROM jobs
               WHERE started_at < ? AND (ended_at IS NULL OR ended_at > ?)""",
            (end, start),
        )
        for job in jobs:
            stopped = end if job["ended_at"] is None else job["ended_at"]
            totals[job["team"]][0] += job["gpus"] * _overlap(job["started_at"], stopped, start, end)

        nodes = self._db.execute(
            """SELECT team, hourly_cents, launched_at, released_at FROM nodes
               WHERE launched_at < ? AND (released_at IS NULL OR released_at > ?)""",
            (end, start),
        )
        for node in nodes:
            launched = node["launched_at"]
            released = end if node["released_at"] is None else node["released_at"]
            # Recognize the committed minimum at launch, then charge actual seconds beyond it.
            seconds = MIN_BILL_SECONDS if start <= launched < end else 0
            seconds += _overlap(launched + MIN_BILL_SECONDS, released, start, end)
            totals[node["team"]][1] += seconds * node["hourly_cents"]
