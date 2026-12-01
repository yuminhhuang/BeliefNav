import math
import hashlib, json, os
from pathlib import Path


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def redact_secret(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {redact_secret(k, secret): redact_secret(v, secret) for (k, v) in value.items()}
    return value


def atomic_json(path, value, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import uuid

    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        if private:
            os.fchmod(stream.fileno(), 384)
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def history_indices(step, limit=4):
    return sorted(set([0] + list(range(max(0, step - limit + 2), step + 1))))


def motion_summary(steps):
    result = []
    for step in steps[-3:]:
        points = step["low_level_segment_positions"]
        length = sum(
            (
                math.sqrt(sum(((b - a) ** 2 for (a, b) in zip(p, q))))
                for (p, q) in zip(points, points[1:])
            )
        )
        actions = step.get("low_level_actions", [])
        result.append(
            {
                "high_level_step": step["high_level_step"],
                "executed_path_length_m": round(length, 3),
                "primitive_action_counts": {
                    "forward": actions.count(1),
                    "left": actions.count(2),
                    "right": actions.count(3),
                },
                "primitive_actions_available": "low_level_actions" in step,
            }
        )
    return result


class ReviewPaused(RuntimeError):
    pass
