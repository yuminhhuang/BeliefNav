import copy
import hashlib
import json
import math
import numpy as np

PROTOCOL = "qwen-jev-belief-v1"
MODEL = {
    "fork_log_noise": 1.0,
    "new_state_variance": 4.0,
    "process_log_variance": 1.0,
    "local_variance_floor": 0.01,
    "student_df": 4.0,
    "samples": 256,
    "review_win_probability": 0.9,
    "calibrated": False,
    "parameter_policy": "one fixed representative model; no episode-specific tuning",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def distribution(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or (not np.isfinite(x).all()) or (x < 0).any() or (x.sum() <= 0):
        raise ValueError("Expected a nonempty finite nonnegative distribution")
    return x / x.sum()


def softmax(x):
    y = np.exp(np.asarray(x) - np.max(x, axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def psd(value, floor=1e-09):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or (not np.isfinite(x).all()):
        raise ValueError("Invalid covariance")
    (w, v) = np.linalg.eigh((x + x.T) / 2)
    return v * np.maximum(w, floor) @ v.T


def centered(x, covariance):
    x = np.asarray(x, dtype=float)
    c = np.eye(len(x)) - np.ones((len(x), len(x))) / len(x)
    return (c @ x, c @ psd(covariance) @ c)


def noise_for(q, scale=1.0):
    n = len(q)
    c = np.eye(n) - np.ones((n, n)) / n
    return c * MODEL["fork_log_noise"] * scale


def robust_update(mean, covariance, observation, noise):
    (m, p, z, r) = map(np.asarray, (mean, covariance, observation, noise))
    error = z - m
    d = max(1, len(m) - 1)
    innovation = psd(p + r)
    distance = float(error @ np.linalg.pinv(innovation) @ error)
    weight = min(1.0, (MODEL["student_df"] + d) / (MODEL["student_df"] + distance))
    r = r / max(weight, 1e-06)
    gain = p @ np.linalg.pinv(psd(p + r))
    left = np.eye(len(m)) - gain
    updated = left @ p @ left.T + gain @ r @ gain.T
    return (
        m + gain @ error,
        psd(updated),
        {
            "innovation_mahalanobis2": distance,
            "robust_weight": weight,
            "gain_diagonal": np.diag(gain).tolist(),
        },
    )


def gaussian_samples(state, seed, count=None):
    rng = np.random.default_rng(int(digest(seed)[:16], 16))
    cov = psd(state["covariance"])
    (w, v) = np.linalg.eigh(cov)
    z = rng.standard_normal((count or MODEL["samples"], len(state["keys"])))
    return np.asarray(state["mean"]) + z @ (v * np.sqrt(np.maximum(w, 0))).T


def summarize_state(state):
    draws = softmax(
        gaussian_samples(
            state, ["fork-moments", state["identity"], state["mean"], state["covariance"]]
        )
    )
    state.update(
        weights=dict(zip(state["keys"], draws.mean(axis=0).tolist())),
        std=dict(zip(state["keys"], draws.std(axis=0).tolist())),
        semantics="logistic-normal model belief; NOT calibrated task-success probabilities",
    )
    return state


def update_simplex(previous, keys, observed, evidence, identity, *, learned=True, change=0.0):
    keys = list(map(str, keys))
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError("State keys must be unique and nonempty")
    q = distribution([observed[k] for k in keys])
    e = sorted(set(evidence))
    previous = previous if previous and previous.get("identity") == identity else None
    same = (
        previous and previous["keys"] == keys and (set(e) <= set(previous.get("seen_evidence", [])))
    )
    if same:
        out = copy.deepcopy(previous)
        out["update"] = {"kind": "reused_no_new_evidence", "novelty": 0.0, "learned": learned}
        return out
    n = len(keys)
    z = np.log(np.maximum(q, 1e-06))
    z -= z.mean()
    seen = set((previous or {}).get("seen_evidence", []))
    novelty = len(set(e) - seen) / max(1, len(set(e)))
    if previous is None:
        m = z if learned else np.zeros(n)
        p = noise_for(q) if learned else np.eye(n) * MODEL["new_state_variance"]
        detail = {"kind": "initialized", "novelty": novelty, "learned": learned}
    else:
        old = {k: i for (i, k) in enumerate(previous["keys"])}
        m = np.zeros(n)
        p = np.eye(n) * MODEL["new_state_variance"]
        for i, key in enumerate(keys):
            if key not in old:
                continue
            m[i] = previous["mean"][old[key]]
            for j, other in enumerate(keys):
                if other in old:
                    p[i, j] = previous["covariance"][old[key]][old[other]]
        (m, p) = centered(m, p)
        p += noise_for(q, MODEL["process_log_variance"] * (novelty + max(0.0, min(1.0, change))))
        if learned and novelty > 0:
            (m, p, detail) = robust_update(m, p, z, noise_for(q, 1 / max(novelty, 1e-06)))
            detail.update(kind="predicted_and_updated", novelty=novelty, learned=True)
        else:
            detail = {"kind": "support_prediction_only", "novelty": novelty, "learned": False}
    (m, p) = centered(m, p)
    return summarize_state(
        {
            "protocol": PROTOCOL,
            "identity": identity,
            "keys": keys,
            "mean": m.tolist(),
            "covariance": p.tolist(),
            "seen_evidence": sorted(seen | set(e)),
            "raw_observation": dict(zip(keys, q.tolist())),
            "update": detail,
        }
    )


def projection_covariance(local, ghosts):
    q = distribution([local["camera_weights"][str(i)] for i in range(1, 13)])
    rows = {r["vp"]: r for r in local["nodes"]}
    angles = [rows[g]["relative_angle_radians"] for g in ghosts]
    if any((v is None for v in angles)):
        raise ValueError("Missing ghost bearing")
    a = np.maximum(0.0, np.cos(np.asarray(angles)[:, None] - np.arange(12)[None, :] * math.pi / 6))
    covariance = a @ (np.diag(q) - np.outer(q, q)) @ a.T / 2
    return psd(covariance + np.eye(len(ghosts)) * MODEL["local_variance_floor"])


def score_beliefs(fork, locals_by_h, seed):
    w = np.tile([fork["weights"][k] for k in fork["keys"]], (MODEL["samples"], 1))
    keys = sorted({g for state in locals_by_h.values() for g in state["keys"]})
    index = {g: i for (i, g) in enumerate(keys)}
    draws = np.zeros((MODEL["samples"], len(keys)))
    means = np.zeros(len(keys))
    sources = {g: [] for g in keys}
    for h, state in locals_by_h.items():
        if str(h) not in fork["keys"]:
            continue
        hi = fork["keys"].index(str(h))
        from .local_belief import samples

        local = samples(state, ["local", state["identity"], seed], MODEL["samples"])
        for j, g in enumerate(state["keys"]):
            i = index[g]
            draws[:, i] += w[:, hi] * local[:, j]
            means[i] += fork["weights"][str(h)] * state["mean"][j]
            sources[g].append(
                {
                    "step": int(h),
                    "base_score": state["mean"][j],
                    "step_weight": fork["weights"][str(h)],
                    "modulated_score": fork["weights"][str(h)] * state["mean"][j],
                }
            )
    if not keys:
        raise ValueError("No live supported ghost")
    order = sorted(range(len(keys)), key=lambda i: (-means[i], keys[i]))
    winners = np.argmax(draws, axis=1)
    rows = {
        g: {
            "mean": float(means[i]),
            "std": float(draws[:, i].std()),
            "low": float(np.quantile(draws[:, i], 0.05)),
            "high": float(np.quantile(draws[:, i], 0.95)),
            "win_probability": float(np.mean(winners == i)),
            "sources": sources[g],
        }
        for (i, g) in enumerate(keys)
    }
    lead = keys[order[0]]
    runner = keys[order[1]] if len(order) > 1 else None
    pair = None if runner is None else draws[:, order[0]] - draws[:, order[1]]
    return {
        "scores": rows,
        "ranking": [keys[i] for i in order],
        "winner": lead,
        "runner_up": runner,
        "pairwise": None
        if pair is None
        else {
            "mean": float(means[order[0]] - means[order[1]]),
            "std": float(pair.std()),
            "p_positive": float(np.mean(pair > 0)),
        },
        "needs_review": bool(
            runner and rows[lead]["win_probability"] < MODEL["review_win_probability"]
        ),
        "semantics": "model-conditional uncertainty, not empirically calibrated confidence; fork applied once",
        "covariance_assumption": "full within-source covariance; independent residual source groups conditional on shared fork; "
        + "explicit joint local GMM, one component per whole vector",
    }
