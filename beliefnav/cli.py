import argparse
import json
import time
from pathlib import Path
from .catalog import Catalog
from .session import Session
from .settings import ROOT


def run(agent):
    parser = argparse.ArgumentParser()
    parser.add_argument("episode_id")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    session = Session(Catalog(args.data), args.runs, agent)
    try:
        session.create(args.episode_id)
        session.start(continuous=True)
        previous = None
        while session.thread.is_alive():
            message = session.snapshot()["message"]
            if message != previous:
                print(message, flush=True)
                previous = message
            time.sleep(0.5)
        state = session.snapshot()
        print(
            json.dumps(
                dict(status=state["status"], message=state["message"], run_id=state["run"]["id"]),
                ensure_ascii=False,
            )
        )
        if state["status"] != "complete":
            raise SystemExit(1)
    finally:
        session.close()
