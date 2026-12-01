import argparse
from errno import EADDRINUSE
from pathlib import Path

from .api import BrokerHTTPServer
from .broker import Broker
from .retrieval import FailureIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the simulated GPU job broker.")
    project_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000, 0 for any free port)")
    parser.add_argument("--db", type=Path, default=Path("broker.sqlite3"))
    parser.add_argument("--logs", type=Path, default=project_dir / "01b_failure_logs.jsonl")
    parser.add_argument("--stemming", action="store_true", help="enable optional Snowball stemming")
    parser.add_argument("--idle-minutes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    try:
        index = FailureIndex.from_jsonl(args.logs, stemming=args.stemming)
        broker = Broker(args.db, idle_minutes=args.idle_minutes, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        try:
            server = BrokerHTTPServer((args.host, args.port), broker, index)
        except OSError as error:
            if error.errno == EADDRINUSE:
                parser.error(
                    f"{args.host}:{args.port} is already in use. "
                    "Run with --port 0 to choose a free port."
                )
            parser.error(str(error))
        with server:
            print(f"Serving on http://{args.host}:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        broker.close()


if __name__ == "__main__":
    main()
