import copy
import threading
import uuid
from pathlib import Path
from .common import atomic_json, ReviewPaused
from .prompts import split_instruction
from .models import Models
from .pipeline import ObservationBank


class Session:
    def __init__(self, catalog, cache, agent):
        self.catalog = catalog
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.agent = agent
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.models = Models(self.cache, self.progress, self.stop_event, self.evidence)
        self.runtime = None
        self.branch = None
        self.status = "idle"
        self.message = ""
        self.live = None
        self.thread = None
        self.pending = None

    def evidence(self, role, audit):
        with self.lock:
            if self.pending is not None:
                self.pending["audits"][role] = copy.deepcopy(audit)
                self.pending["revision"] += 1
                if role == "camera" and self.live:
                    self.live["step"]["direction_suffix"] = dict(choice_review=copy.deepcopy(audit))

    def progress(self, message):
        with self.lock:
            self.message = message

    def create(self, episode_id):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("Pause the current run before starting another episode")
            ep = self.catalog.get(episode_id)
            instruction = ep["instruction"]["instruction_text"]
            contract = dict(
                copy.deepcopy(self.agent.direction_contract),
                subinstructions=split_instruction(instruction),
            )
            self.branch = dict(
                id=uuid.uuid4().hex,
                episode_id=str(episode_id),
                trace=dict(
                    instruction=instruction,
                    model_id="etp_r1",
                    protocol=dict(max_high_level_steps=15),
                    high_level_trace=[],
                ),
                intervention=dict(instruction=instruction, direction_suffix=contract),
                provenance=dict(algorithm=self.agent.name, max_high_level_steps=15),
                packets=[],
                next_pose=None,
            )
            self.live = None
            self.pending = None
            self.status = "ready"
            self.message = "Episode ready"
            self.save()
            return self.snapshot()

    def save(self):
        if self.branch:
            atomic_json(self.cache / "branches" / self.branch["id"] / "run.json", self.branch)

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(
                dict(
                    status=self.status,
                    message=self.message,
                    run=self.branch,
                    live=self.live,
                    pending=self.pending,
                )
            )

    def publish(self, step, frame):
        with self.lock:
            self.live = dict(step=copy.deepcopy(step), frame_url=frame)

    def start(self, continuous=False, preview=False):
        with self.lock:
            if not self.branch:
                raise ValueError("Select an episode first")
            if self.status == "complete":
                raise ValueError("Episode is complete")
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("A navigation job is already running")
            self.stop_event.clear()
            self.status = "running"
            self.thread = threading.Thread(
                target=self._run, args=(continuous, preview), daemon=True
            )
            self.thread.start()

    def _run(self, continuous, preview):
        try:
            if self.runtime is None:
                from .runtime import Runtime

                self.runtime = Runtime(
                    self.cache, self.agent, self.models, dataset_path=self.catalog.path
                )
            while True:
                with self.lock:
                    branch = copy.deepcopy(self.branch)
                self.runtime.restore(branch, self.progress)
                h = len(branch["trace"]["high_level_trace"])
                packet = self.runtime.direction_frames(branch)
                with self.lock:
                    self.pending = dict(step=h, audits={}, revision=0)
                    self.live = dict(
                        step=dict(high_level_step=h), frame_url=packet["stage_frames"][-1]["url"]
                    )
                self.runtime.bank = ObservationBank(branch["packets"][:h] + [packet])
                self.progress(f"H{h} · stage and camera evidence")
                branch["_direction"] = self.agent.direction(self.models, branch, packet)
                self.models.check()
                if preview:
                    step = self.runtime.step(branch, lambda *_: None, preview_only=True)
                    self.live = dict(step=step, frame_url=step["model_input_frame_url"])
                    self.runtime.invalidate()
                    self.status = "ready"
                    self.message = "Preview complete; no action executed"
                    break
                (step, pose, done) = self.runtime.step(branch, self.publish)
                with self.lock:
                    self.branch = branch
                    branch["trace"]["high_level_trace"].append(step)
                    branch["packets"] = branch["packets"][:h] + [packet]
                    branch["next_pose"] = pose
                    branch.pop("_direction", None)
                    self.status = (
                        "complete" if done else "paused" if self.stop_event.is_set() else "ready"
                    )
                    self.message = "Episode complete" if done else f"H{h} complete"
                    self.save()
                if done or not continuous or self.stop_event.is_set():
                    break
                self.status = "running"
        except ReviewPaused as exc:
            self.status = "paused"
            self.message = str(exc)
            if self.runtime:
                self.runtime.invalidate()
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self.status = "error"
            self.message = f"{type(exc).__name__}: {exc}"
            if self.runtime:
                self.runtime.invalidate()
        finally:
            self.models.release()

    def pause(self):
        self.stop_event.set()
        self.progress("Pause requested; an executing movement will finish")

    def rewind(self, step):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("Pause before rewinding")
            if (
                not self.branch
                or type(step) is not int
                or (not 0 <= step < len(self.branch["trace"]["high_level_trace"]))
            ):
                raise ValueError("Invalid rewind position")
            past = copy.deepcopy(self.branch)
            row = past["trace"]["high_level_trace"][step]
            past["id"] = uuid.uuid4().hex
            past["trace"]["high_level_trace"] = past["trace"]["high_level_trace"][:step]
            past["packets"] = past["packets"][:step]
            past["next_pose"] = dict(
                position=row["position_before"], rotation=row["rotation_xyzw_before"]
            )
            past.pop("_direction", None)
            self.branch = past
            self.live = None
            self.pending = None
            self.status = "ready"
            self.message = f"Continue from H{step}"
            self.save()

    def close(self):
        self.pause()
        if self.thread:
            self.thread.join(timeout=30)
        self.models.release()
        if self.runtime and (not (self.thread and self.thread.is_alive())):
            self.runtime.close()
