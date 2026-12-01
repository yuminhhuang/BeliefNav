import hashlib, json, math
import numpy as np


def unit(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or np.any(p < -1e-12) or p.sum() <= 0:
        raise ValueError("Invalid probability mass")
    p = np.maximum(p, 0.0)
    return p / p.sum()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def poses_from_motion(motions):
    poses = {"0": [0.0, 0.0, 0.0]}
    heading = 0.0
    for motion in motions:
        (before, after) = (str(motion["from_step"]), str(motion["to_step"]))
        if before not in poses:
            raise ValueError("Noncontiguous observed motion prefix")
        p = poses[before]
        (forward, left) = (motion["forward_displacement_m"], motion["left_displacement_m"])
        poses[after] = [
            p[0] + left * math.cos(heading) + forward * math.sin(heading),
            p[1] + forward * math.cos(heading) - left * math.sin(heading),
            p[2] + motion["vertical_displacement_m"],
        ]
        heading += math.radians(motion["heading_change_left_degrees"])
    return poses


def local_matrix(observation):
    (keys, ghosts) = (observation["keys"], observation["ghosts"])
    return np.array([[observation["local"][h].get(g, 0.0) for g in ghosts] for h in keys])


def choose_action(candidate_posteriors, outcomes, weights):
    qs = np.array([unit(q) for q in candidate_posteriors])
    (outcomes, weights) = (np.asarray(outcomes), np.asarray(weights))
    gain = (outcomes - outcomes[0]) @ qs.T
    worst = gain.min(axis=1)
    selected = int(np.flatnonzero(worst >= worst.max() - 1e-12)[0])
    return (
        weights[selected].tolist(),
        dict(chosen_action=selected, worst_gain=float(worst[selected]), all_gains=worst.tolist()),
    )


def MAP(values):
    a = np.asarray(values)
    return unit(np.isclose(a, a.max(), atol=1e-14, rtol=0.0).astype(float))
