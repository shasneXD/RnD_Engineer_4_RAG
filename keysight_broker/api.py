"""Translate HTTP requests to broker and failure-index operations."""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .broker import Broker, ConflictError, NotFoundError, ValidationError
from .retrieval import FailureIndex

MAX_BODY_BYTES = 65_536


class BrokerHTTPServer(ThreadingHTTPServer):
    def __init__(
        self, address: tuple[str, int], broker: Broker, failure_index: FailureIndex
    ) -> None:
        self.broker = broker
        self.failure_index = failure_index
        super().__init__(address, BrokerHandler)


class BrokerHandler(BaseHTTPRequestHandler):
    server: BrokerHTTPServer

    def do_GET(self) -> None:
        self.handle_request()

    def do_POST(self) -> None:
        self.handle_request()

    def handle_request(self) -> None:
        try:
            status, response = self.dispatch()
        except NotFoundError as error:
            status, response = HTTPStatus.NOT_FOUND, {"error": str(error)}
        except ConflictError as error:
            status, response = HTTPStatus.CONFLICT, {"error": str(error)}
        except ValidationError as error:
            status, response = HTTPStatus.BAD_REQUEST, {"error": str(error)}

        encoded = json.dumps(response, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def dispatch(self) -> tuple[HTTPStatus, dict]:
        url = urlsplit(self.path)
        path = url.path.rstrip("/")
        parts = path.split("/")
        broker = self.server.broker

        if self.command == "GET":
            if path == "/queue":
                return HTTPStatus.OK, {"jobs": broker.list_queue()}
            if path == "/nodes":
                return HTTPStatus.OK, {"nodes": broker.list_nodes()}
            if path == "/clock":
                return HTTPStatus.OK, {"now": broker.now()}
            if path == "/cost":
                params = parse_qs(url.query, keep_blank_values=True)
                start_time = self.read_time_param(params, "start")
                end_time = self.read_time_param(params, "end")
                return HTTPStatus.OK, broker.cost_report(start_time, end_time)
            if len(parts) == 3 and parts[1] == "jobs":
                return HTTPStatus.OK, broker.get_job(parts[2])

        if self.command == "POST":
            if path == "/jobs":
                body = self.read_json("team", "gpus", "estimated_minutes", "priority")
                job, created = broker.submit_job(
                    client_key=self.headers.get("Idempotency-Key", ""),
                    team=body["team"],
                    gpus=body["gpus"],
                    estimated_minutes=body["estimated_minutes"],
                    priority=body["priority"],
                )
                return (HTTPStatus.CREATED if created else HTTPStatus.OK), job
            if len(parts) == 4 and parts[1] == "jobs":
                if parts[3] == "cancel":
                    return HTTPStatus.OK, broker.cancel_job(parts[2])
                if parts[3] == "complete":
                    body = self.read_json("outcome")
                    return HTTPStatus.OK, broker.complete_job(parts[2], body["outcome"])
            if path == "/clock/advance":
                body = self.read_json("target_time")
                return HTTPStatus.OK, {"now": broker.advance_to(body["target_time"])}
            if path == "/retrieve":
                body = self.read_json("query")
                try:
                    results = self.server.failure_index.search(body["query"], body.get("limit", 5))
                except ValueError as error:
                    raise ValidationError(str(error)) from error
                return HTTPStatus.OK, {"results": results}

        raise NotFoundError("Unknown endpoint")

    def read_json(self, *required_fields: str) -> dict:
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError as error:
            raise ValidationError("Content-Length must be an integer") from error
        if not 0 < size <= MAX_BODY_BYTES:
            raise ValidationError(f"Request body must be between 1 and {MAX_BODY_BYTES} bytes")
        try:
            body = json.loads(self.rfile.read(size).decode("utf-8"))
        except ValueError as error:
            raise ValidationError("Request body must be valid UTF-8 JSON") from error
        if not isinstance(body, dict):
            raise ValidationError("Request body must be a JSON object")
        missing = [field for field in required_fields if field not in body]
        if missing:
            raise ValidationError(f"Missing field(s): {', '.join(missing)}")
        return body

    @staticmethod
    def read_time_param(params: dict[str, list[str]], name: str) -> int | None:
        values = params.get(name)
        if values is None:
            return None
        if len(values) != 1:
            raise ValidationError(f"Provide {name} only once")
        try:
            return int(values[0])
        except ValueError as error:
            raise ValidationError(f"{name} must be an integer") from error
