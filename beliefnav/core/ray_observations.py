from ..prompt_config import render as prompt_text
import json, time
from ..common import atomic_json, digest, ReviewPaused
from ..model_validation import validate_images, canonicalize

RAY_PROMPT = prompt_text("observer.ray")


def describe(observer, frames, prompt, sensory_context):
    observations = [
        {
            "decision_step": f["decision_step"],
            "image_sha256": f["sha256"],
            "camera_id": f["camera_id"],
            "camera_yaw_left_degrees": (int(f["camera_id"]) - 1) * 30,
        }
        for f in frames
    ]
    state = dict(
        sensory_context, observations=observations, decision_step=frames[-1]["decision_step"]
    )
    validate_images(observer.cache_dir, state, frames)
    saved = observer.prompt
    try:
        observer.prompt = prompt
        cfg = dict(observer.ensure_configured(), max_new_tokens=768 if len(frames) > 1 else 384)
        fingerprint = observer.fingerprint(cfg)
        key = digest({"context": state, "prompt": prompt, "fingerprint": fingerprint})
        directory = observer.cache_dir / "qj_gmm_context_observations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (key + ".json")
        if path.exists():
            return json.loads(path.read_text())
        attempt = directory / (key + ".attempt.json")
        if attempt.exists():
            raise ReviewPaused(
                "This contextual visual request already has an incomplete record; generation will not be repeated automatically."
            )
        atomic_json(
            attempt,
            {
                "context": state,
                "prompt": prompt,
                "fingerprint": fingerprint,
                "started": time.time(),
            },
        )
        response = canonicalize(observer._infer(cfg, state, [f["path"] for f in frames]))
        result = response.get("result")
        if (
            response.get("error")
            or response.get("truncated")
            or (not isinstance(result, dict))
            or (set(result) != {"description"})
            or (not isinstance(result["description"], str))
            or (not result["description"].strip())
            or (len(result["description"]) > 4800)
        ):
            atomic_json(
                directory / (key + ".error.json"),
                {"local_output": response, "context": state, "prompt": prompt},
            )
            raise ReviewPaused(
                "The contextual visual description is invalid or truncated; no Jev request was sent and regeneration is not automatic."
            )
        out = {
            "description": result["description"],
            "image_sha256s": [f["sha256"] for f in frames],
            "observations": observations,
            "context": state,
            "prompt": prompt,
            "fingerprint": fingerprint,
            "model": cfg["model_id"],
            "local_output": response,
            "new_generation": True,
            "audit_url": "/cache/qj_gmm_context_observations/" + key + ".json",
        }
        atomic_json(path, out)
        return out
    finally:
        observer.prompt = saved


def additional(observer, profile, history_frames, actions, candidate_frames, grounded):
    (joint, rays) = (None, [])
    from .rays import render_rays

    for frame, item in zip(candidate_frames, grounded):
        validate_images(
            observer.cache_dir,
            {
                "observations": [
                    {"decision_step": frame["decision_step"], "image_sha256": frame["sha256"]}
                ],
                "decision_step": frame["decision_step"],
            },
            [frame],
        )
        ray = item["observed_waypoint_rays"]
        key = digest({"source": frame["sha256"], "rays": ray, "renderer": "horizontal-guides-v1"})
        path = observer.cache_dir / "qj_gmm_marked_images" / (key + ".png")
        meta = render_rays(frame["path"], ray, path)
        rendered = dict(frame, path=str(path), sha256=meta["rendered_sha256"])
        record = describe(observer, [rendered], RAY_PROMPT, {"candidate_rays": ray})
        rays.append(
            dict(
                record,
                image_sha256s=[frame["sha256"]],
                rendered_image_sha256=meta["rendered_sha256"],
                rendered_image_url="/cache/qj_gmm_marked_images/" + path.name,
                render=meta,
            )
        )
    return (joint, rays)
