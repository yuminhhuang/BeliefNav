import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav.agent import Agent
from beliefnav.catalog import Catalog
from beliefnav.session import Session


class Runtime:
    def __init__(self):
        self.gate = None
        self.moving = threading.Event()

    def restore(self, branch, progress):
        if branch["next_pose"] is None:
            branch["next_pose"] = dict(position=[0, 0, 0], rotation=[0, 0, 0, 1])

    def direction_frames(self, branch):
        return dict(views=[], stage_frames=[dict(url="/test.png")], history=[])

    def invalidate(self):
        pass

    def close(self):
        pass

    def step(self, branch, publish, preview_only=False):
        h = len(branch["trace"]["high_level_trace"])
        step = dict(
            high_level_step=h,
            position_before=[h, 0, 0],
            rotation_xyzw_before=[0, 0, 0, 1],
            position_after=[h + 1, 0, 0],
            rotation_xyzw_after=[0, 0, 0, 1],
            model_input_frame_url="/test.png",
        )
        if preview_only:
            return step
        self.moving.set()
        if self.gate is not None:
            assert self.gate.wait(2)
        publish(step, "/test.png")
        return step, dict(position=[h + 1, 0, 0], rotation=[0, 0, 0, 1]), h == 1


def wait(session):
    session.thread.join(5)
    assert not session.thread.is_alive()
    assert session.status != "error", session.message


def main():
    agent = SimpleNamespace(
        name=Agent.name, direction_contract=Agent.direction_contract, direction=lambda *args: {}
    )
    session = Session(Catalog(), ROOT / "validation/artifacts/session", agent)
    session.runtime = Runtime()
    try:
        assert session.snapshot()["run"] is None
        session.create("7")
        session.start()
        wait(session)
        assert len(session.branch["trace"]["high_level_trace"]) == 1
        session.start(preview=True)
        wait(session)
        assert len(session.branch["trace"]["high_level_trace"]) == 1
        before = session.branch["id"]
        session.rewind(0)
        assert session.branch["id"] != before and not session.branch["trace"]["high_level_trace"]
        session.start(continuous=True)
        wait(session)
        assert (
            session.status == "complete" and len(session.branch["trace"]["high_level_trace"]) == 2
        )
        session.create("13")
        session.runtime.moving.clear()
        session.runtime.gate = threading.Event()
        session.start(continuous=True)
        assert session.runtime.moving.wait(2)
        session.pause()
        session.runtime.gate.set()
        wait(session)
        assert session.status == "paused" and len(session.branch["trace"]["high_level_trace"]) == 1
        report = dict(
            status="passed",
            checks=[
                "fresh run",
                "single step",
                "preview without movement",
                "rewind committed prefix",
                "continuous completion",
                "pause after atomic movement",
            ],
            scope="Session state transitions with a deterministic simulator boundary.",
        )
        (ROOT / "validation/session.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    finally:
        session.close()


if __name__ == "__main__":
    main()
