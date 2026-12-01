from .prompt_config import render as prompt_text
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from . import settings, prompts, prompt_config
from .evidence import SAMPLING_NAMESPACES
from .common import ReviewPaused, atomic_json, digest, canonical, redact_secret
from .model_validation import validate_images, parse_answer, canonicalize
from .core.choice_probabilities import valid_choice_total, selection_consistency


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Worker:
    def __init__(self, family, cfg, cache):
        settings.validate_model_files(family, cfg)
        env = os.environ.copy()
        for key in ("TYPESAFE_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
        )
        env["PYTHONPATH"] = os.pathsep.join(
            (p for p in (cfg.get("dependencies"), str(settings.ROOT)) if p)
        )
        self.log = (cache / (family + ".log")).open("a")
        self.process = subprocess.Popen(
            [cfg["python"], "-m", "beliefnav.workers", family],
            cwd=settings.ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        self.responses = queue.Queue()

        def receive():
            for line in self.process.stdout:
                if line.startswith("@BELIEFNAV@"):
                    self.responses.put(json.loads(line[len("@BELIEFNAV@") :]))
            self.responses.put(
                {"error": "Model process exited; inspect " + str(cache / (family + ".log"))}
            )

        threading.Thread(target=receive, daemon=True).start()

    def infer(self, request):
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        try:
            return self.responses.get(timeout=1800)
        except queue.Empty:
            self.close()
            raise ReviewPaused("Model request timed out")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


class Observer:
    def __init__(self, models):
        self.models = models
        self.cache_dir = models.cache
        self.prompt = prompts.OBSERVER_PROMPT + prompt_text("observer.single_camera_suffix")

    def config(self):
        return settings.qwen_config()

    ensure_configured = config

    def fingerprint(self, cfg):
        return digest(
            {
                "model": cfg["model_id"],
                "revision": cfg["revision"],
                "max_pixels": cfg["max_pixels"],
                "max_new_tokens": cfg["max_new_tokens"],
                "prompt": self.prompt,
                "prompt_config_sha256": prompt_config.fingerprint(),
            }
        )

    def _infer(self, cfg, state, paths):
        response = self.models.local("qwen", "caption", cfg, state, paths, self.prompt)
        if response.get("truncated") is True:
            prompt = self.prompt + prompt_text("observer.truncation_retry_suffix")
            recovered = self.models.local("qwen", "caption", cfg, state, paths, prompt)
            recovered["caption_recovery"] = dict(
                protocol="task-free-truncated-caption-retry-v1",
                original_output=response,
                recovery_prompt=prompt,
                attempts=1,
                same_model_and_image=True,
            )
            response = recovered
        return canonicalize(response)

    def describe(self, context, frames):
        validate_images(self.cache_dir, context, frames)
        output = []
        for f in frames:
            cfg = self.config()
            key = digest(
                {"image": f["sha256"], "fingerprint": self.fingerprint(cfg), "layout": "monocular"}
            )
            file = self.cache_dir / "captions" / (key + ".json")
            if file.exists():
                audit = json.loads(file.read_text())
            else:
                state = {
                    "observations": [
                        {"decision_step": f["decision_step"], "image_sha256": f["sha256"]}
                    ],
                    "camera_layout": "monocular",
                }
                response = self._infer(cfg, state, [f["path"]])
                result = response.get("result")
                if (
                    response.get("error")
                    or response.get("truncated")
                    or (not isinstance(result, dict))
                    or (set(result) != {"description"})
                    or (not isinstance(result["description"], str))
                    or (not result["description"].strip())
                    or (len(result["description"]) > 2400)
                ):
                    atomic_json(file.with_suffix(".error.json"), response)
                    raise ReviewPaused("Invalid or truncated visual description")
                audit = dict(
                    description=result["description"],
                    image_sha256=f["sha256"],
                    model=cfg["model_id"],
                    fingerprint=self.fingerprint(cfg),
                    local_output=response,
                )
                atomic_json(file, audit)
            output.append(
                dict(
                    decision_step=f["decision_step"],
                    description=audit["description"],
                    image_sha256=f["sha256"],
                    provenance="local VLM description; uncertain, not ground truth",
                    audit_url="/cache/captions/" + file.name,
                )
            )
        return output


class Models:
    def __init__(
        self, cache, progress=lambda text: None, stop_event=None, publish=lambda *args: None
    ):
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.progress = progress
        self.publish = publish
        self.stop_event = stop_event or threading.Event()
        self.observer = Observer(self)
        self.worker = None
        self.family = None

    def check(self):
        if self.stop_event.is_set():
            raise ReviewPaused("Paused before navigation; completed evidence is retained")

    def release(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None
            self.family = None

    def local(self, family, role, cfg, state, paths, prompt=None):
        self.check()
        if self.family != family:
            self.release()
            self.worker = Worker(family, cfg, self.cache)
            self.family = family
        return self.worker.infer(
            dict(
                method="review",
                role=role,
                config=cfg,
                context=state,
                image_paths=paths,
                prompt=prompt,
                prompt_config_sha256=prompt_config.fingerprint(),
            )
        )

    def fingerprint(self, providers):
        visual = settings.visual_config()
        return digest(
            {
                "protocol": "beliefnav-fixed-evidence-v1",
                "prompt_config_sha256": prompt_config.fingerprint(),
                "models": {
                    p: {
                        "model": visual["model_id"],
                        "revision": visual["revision"],
                        "adapter": visual["adapter_id"],
                        "adapter_revision": visual["adapter_revision"],
                        "max_pixels": visual["max_pixels"],
                    }
                    if p == "visual_jev"
                    else {"model": "jev-1.13.0"}
                    for p in sorted(set(providers))
                },
            }
        )

    def captions(self, frames):
        results = []
        for f in frames:
            self.check()
            self.progress(f"Describe H{f['decision_step']} · camera {f['camera_id']}")
            context = {
                "decision_step": f["decision_step"],
                "observations": [
                    {"decision_step": f["decision_step"], "image_sha256": f["sha256"]}
                ],
            }
            results.append(self.observer.describe(context, [f])[0])
        return results

    def descriptors(self, packets):
        captions = [self.captions(p["views"]) for p in packets]
        results = []
        cfg = dict(settings.qwen_config(), max_new_tokens=1536)
        for packet, items in zip(packets, captions):
            context = {
                "observations": [],
                "unordered_caption_set": sorted(set((c["description"] for c in items))),
            }
            key = digest(
                {"context": context, "prompt": prompts.DESCRIPTOR_PROMPT, "model": cfg["revision"]}
            )
            file = self.cache / "summaries" / (key + ".json")
            if file.exists():
                saved = json.loads(file.read_text())
            else:
                response = self.local(
                    "qwen", "summary", cfg, context, [], prompts.DESCRIPTOR_PROMPT
                )
                saved = {"local_output": response}
                result = response.get("result", {})
                if (
                    not response.get("error")
                    and (not response.get("truncated"))
                    and (set(result) == {"description"})
                    and isinstance(result["description"], str)
                    and result["description"].strip()
                    and (len(result["description"]) <= 12000)
                ):
                    saved["description"] = result["description"]
                atomic_json(file, saved)
            if not saved.get("description"):
                saved = dict(
                    saved,
                    description=prompt_text("observer.unmerged_prefix")
                    + " | ".join(dict.fromkeys((c["description"] for c in items))),
                    summary_origin="literal_image_caption_concatenation",
                )
            results.append(
                dict(
                    saved, decision_step=packet["views"][0]["decision_step"], caption_sources=items
                )
            )
        return results

    def cached_descriptors(self, packets):
        output = []
        for packet in packets:
            items = []
            for f in packet["views"]:
                key = digest(
                    {
                        "image": f["sha256"],
                        "fingerprint": self.observer.fingerprint(self.observer.config()),
                        "layout": "monocular",
                    }
                )
                path = self.cache / "captions" / (key + ".json")
                cached = json.loads(path.read_text()) if path.exists() else {}
                items.append(
                    dict(
                        image_sha256=f["sha256"],
                        decision_step=f["decision_step"],
                        description=cached.get("description", prompt_text("observer.unavailable")),
                        available=bool(cached.get("description")),
                        audit_url="/cache/captions/" + path.name if cached else None,
                    )
                )
            descriptions = [c["description"] for c in items if c["available"]]
            description = " | ".join(dict.fromkeys(descriptions)) or prompt_text(
                "observer.unavailable"
            )
            context = dict(observations=[], unordered_caption_set=sorted(set(descriptions)))
            key = digest(
                {
                    "context": context,
                    "prompt": prompts.DESCRIPTOR_PROMPT,
                    "model": settings.qwen_config()["revision"],
                }
            )
            path = self.cache / "summaries" / (key + ".json")
            if len(descriptions) == len(items) and path.exists():
                cached = json.loads(path.read_text())
                if cached.get("description"):
                    description = cached["description"]
            output.append(dict(description=description, caption_sources=items, cache_only=True))
        return output

    def official(self, kind, question, state):
        self.check()
        body = {"model": "jev-1.13.0", "state": state, "questions": {kind: question}}
        key = digest(body)
        path = self.cache / "api" / (key + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            return (
                parse_answer(saved["response"], kind, question["criteria"]),
                dict(saved, cache_hit=True),
            )
        secret = os.environ.get("TYPESAFE_API_KEY", "")
        if not secret:
            raise ReviewPaused("Set TYPESAFE_API_KEY before running Jev")
        request = urllib.request.Request(
            "https://api.typesafe.ai/v1/systemone",
            data=canonical(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + secret},
            method="POST",
        )
        self.progress("Jev · " + kind)
        try:
            with urllib.request.build_opener(NoRedirect(), urllib.request.ProxyHandler({})).open(
                request, timeout=45
            ) as response:
                payload = response.read(2_000_001)
                if len(payload) > 2_000_000:
                    raise ValueError("Jev response exceeds protocol size limit")
                raw = redact_secret(json.loads(payload), secret)
        except Exception as exc:
            raise ReviewPaused("Jev transport failed: " + type(exc).__name__) from None
        answer = parse_answer(raw, kind, question["criteria"])
        audit = dict(request_hash=key, request=body, response=raw, cache_hit=False)
        atomic_json(path, audit)
        return (answer, audit)

    @staticmethod
    def validate(audit):
        q = audit["question"]
        a = audit["choice_answer"]
        p = a["probabilities"]
        if (
            a.get("type") != "choice"
            or set(p) != set(q["criteria"])
            or a.get("choice") not in p
            or any((type(v) not in (float, int) or not 0 <= v <= 1 for v in p.values()))
            or (not valid_choice_total(sum(p.values())))
            or (not selection_consistency(p, a["choice"])["accepted"])
        ):
            raise ReviewPaused("Invalid choice distribution")

    def ask(self, branch, slot, provider, question, groups, state, scope, *, extra=None):
        self.check()
        extra = extra or {}
        h = len(branch["trace"]["high_level_trace"])
        evidence = [
            [{k: f.get(k) for k in ("decision_step", "camera_id", "sha256")} for f in group]
            for group in groups
        ]
        for group in groups:
            for f in group:
                p = Path(f["path"]).resolve()
                if (
                    self.cache not in p.parents
                    or not 0 <= f["decision_step"] <= h
                    or hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]
                ):
                    raise ReviewPaused("Observation provenance mismatch")
        base = dict(
            protocol="node-score-pipeline-v1",
            slot=slot,
            provider=provider,
            fingerprint=self.fingerprint([provider]),
            decision_step=h,
            question=question,
            request_state=state,
            scope=scope,
            evidence=evidence,
            choice_prompt_override=None,
            sampling_namespace=SAMPLING_NAMESPACES[provider],
        )
        key = digest(base)
        path = self.cache / "choices" / (key + ".json")
        if path.exists():
            audit = json.loads(path.read_text())
            self.validate(audit)
            audit = dict(audit, cache_hit=True, new_api_calls=0)
            self.publish(slot, audit)
            return audit
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(question["criteria"])
        if (
            len(keys) != len(groups)
            or keys != [str(i + 1) for i in range(len(keys))]
            or (not 1 <= len(keys) <= 16)
        ):
            raise ReviewPaused("Invalid observation options")
        labels = [f"{k} | observed ghost image" for k in keys]
        if slot == "fork_location":
            labels = [
                f"{i + 1} | H{step}" + (" CURRENT" if step == h else "")
                for (i, step) in enumerate(state["option_steps"])
            ]
        if slot == "qj_fork":
            labels = [f"{i + 1} | H{step}" for (i, step) in enumerate(state["option_sources"])] + [
                f"{len(keys)} | UNRESOLVED"
            ]
        if extra.get("view_options"):
            labels = [
                f"{i + 1} | camera {v['camera_id']}" for (i, v) in enumerate(extra["view_options"])
            ]
            if extra.get("none_option_id"):
                labels += [f"{len(keys)} | UNRESOLVED"]
        sheet = path.with_suffix(".png")
        prompts.sheet_for(groups, labels, sheet)
        audit = dict(
            base,
            **extra,
            request_hash=key,
            created_at=time.time(),
            cache_hit=False,
            paid_api_calls=0,
            new_api_calls=0,
            contact_sheet_url="/cache/choices/" + sheet.name,
            contact_sheet_sha256=hashlib.sha256(sheet.read_bytes()).hexdigest(),
            images=[[{k: v for (k, v) in f.items() if k != "path"} for f in g] for g in groups],
        )
        if len(keys) == 1:
            audit.update(
                choice_answer=dict(type="choice", choice=keys[0], probabilities={keys[0]: 1.0}),
                skip_reason="single_option_no_model_request",
            )
        elif provider == "jev":
            (answer, call) = self.official(slot, question, state)
            audit.update(
                choice_answer=answer,
                api_calls=[call],
                model="jev-1.13.0",
                paid_api_calls=int(not call["cache_hit"]),
                new_api_calls=int(not call["cache_hit"]),
            )
        elif provider == "visual_jev":
            self.progress("Visual Jev · " + slot)
            cfg = settings.visual_config()
            response = self.local(
                "visual",
                "score",
                cfg,
                dict(
                    node_score_protocol="node-score-pipeline-v1",
                    slot=slot,
                    state=state,
                    questions={slot: question},
                ),
                [str(sheet)],
            )
            if (
                response.get("error")
                or response.get("contact_sheet_sha256") != audit["contact_sheet_sha256"]
            ):
                raise ReviewPaused(
                    "Visual Jev inference failed: " + str(response.get("error", "image mismatch"))
                )
            audit.update(
                choice_answer=response["answers"][slot],
                local_output=response,
                model=cfg["adapter_id"],
            )
        else:
            raise ValueError("Unknown evidence provider")
        self.validate(audit)
        atomic_json(path, audit)
        self.publish(slot, audit)
        self.check()
        return audit
