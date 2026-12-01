import copy
import numpy as np
from . import local_belief as local
from .state_math import fingerprint, poses_from_motion, unit
from .language_features import clauses

LOCAL_SAMPLES = 200000
DESIGN_SAMPLES = 32768


def text_packet(case, descriptors):
    sources = {}
    for source, descriptor in zip(case["sources"], descriptors):
        routes = []
        for view in source["live_routes"]:
            bearings = {}
            for c in view["candidates"]:
                bearings.setdefault(c["ghost"], []).append(c["bearing_left_degrees"])
            routes.append(
                dict(
                    image=view["image_sha256"],
                    description=view["description"],
                    ghosts=sorted(bearings),
                    bearings=bearings,
                )
            )
        sources[str(source["source_step"])] = dict(
            panorama=source["panorama_description"],
            images=sorted({f["image_sha256"] for f in descriptor["caption_sources"]}),
            routes=routes,
        )
    return dict(instruction=case["instruction"], sources=sources)


def outcomes(scores, weights):
    g = scores.shape[2]
    return [
        (
            np.bincount(np.einsum("h,shg->sg", w, scores).argmax(axis=1), minlength=g) / len(scores)
        ).tolist()
        for w in weights
    ]


def numerical_packet(robot, case, descriptors):
    keys = robot["fork"]["keys"]
    ghosts = sorted({g for h in keys for g in robot["locals"][h]["keys"]})
    B = [robot["fork"]["weights"][h] for h in keys]
    raw = robot["fork"].get("raw_observation", robot["fork"]["weights"])
    o = dict(
        ordinal=case["decision_step"],
        current=str(case["decision_step"]),
        keys=keys,
        ghosts=ghosts,
        B=B,
        A=[raw[h] for h in keys],
        unknown=robot["fork_estimation"].get("unresolved", 0.0),
        poses=poses_from_motion(case["executed_history"]),
        local={},
    )
    scores = np.zeros((DESIGN_SAMPLES, len(keys), len(ghosts)))
    seed = fingerprint(
        dict(
            B=B,
            locals={h: robot["locals"][h]["mixture"] for h in keys},
            contrasts={h: robot["locals"][h].get("full_posterior") for h in keys},
        )
    )
    for i, h in enumerate(keys):
        state = robot["locals"][h]
        names = state["keys"]
        win = local.samples(state, [seed, h, "local-win"], LOCAL_SAMPLES).argmax(axis=1)
        o["local"][h] = dict(
            zip(names, (np.bincount(win, minlength=len(names)) / LOCAL_SAMPLES).tolist())
        )
        columns = [ghosts.index(g) for g in names]
        scores[:, i, columns] = local.samples(state, [seed, h, "action-design"], DESIGN_SAMPLES)
    weights = [unit(B).tolist()] + np.eye(len(keys)).tolist()
    model = dict(weights=weights, outcomes=outcomes(scores, weights))
    return (
        dict(
            observation=o,
            text=text_packet(case, descriptors),
            motions=case["executed_history"],
            stages=clauses(case["instruction"]),
            action_model=model,
            integration=dict(
                local_samples=LOCAL_SAMPLES,
                action_samples=DESIGN_SAMPLES,
                seed=seed,
                local_model_unchanged=True,
                independent_local_and_action_streams=True,
            ),
        ),
        scores,
    )


PROTOCOL = "fork-b-state-estimators-20261021-v1"


def estimate(ledger):
    from .fork_state import FrozenBDynamicEstimator

    estimator = FrozenBDynamicEstimator()
    for packet in ledger:
        estimator.put(
            packet["observation"], packet["text"], packet["motions"], packet["action_model"]
        )
    prediction = estimator.replay()[ledger[-1]["observation"]["ordinal"]]
    return dict(
        point=prediction["states"]["dynamic_reference_guard"]["point"],
        belief=prediction["belief"],
        action_audit=prediction["action_audit"]["dynamic_reference_guard"],
    )


def apply(robot, case, descriptors, previous):
    from . import fork

    info = robot["fork_estimation"]
    info["base_fork"] = copy.deepcopy(robot["fork"])
    (packet, _) = numerical_packet(robot, case, descriptors)
    saved = (previous or {}).get("fork_estimation", {}).get("state_estimation", {})
    ledger = copy.deepcopy(saved.get("ledger", []))
    t = case["decision_step"]
    ledger = [
        p
        for p in ledger
        if p["observation"]["ordinal"] < t and p["text"]["instruction"] == case["instruction"]
    ]
    ledger = [p for (_, p) in sorted({p["observation"]["ordinal"]: p for p in ledger}.items())] + [
        packet
    ]
    prediction = estimate(ledger)
    point = fork.point(
        robot["fork"]["keys"],
        prediction["point"],
        robot["fork"]["identity"],
        "dynamic_reference_guard",
    )
    for key in ("raw_observation", "source_request_hash", "estimation_request_hash"):
        if key in robot["fork"]:
            point[key] = copy.deepcopy(robot["fork"][key])
    point["semantics"] = (
        "one fixed source-weight readout from the retained joint state; local GMM unchanged"
    )
    robot["fork"] = point
    info["state_estimation"] = dict(
        protocol=PROTOCOL,
        method="dynamic_reference_guard",
        label="Dynamic stage / yaw",
        decision_step=t,
        status="completed",
        new_api_calls=0,
        ledger=ledger,
        prediction=prediction,
        input_fingerprint=fingerprint(packet),
        prefix_start_step=ledger[0]["observation"]["ordinal"],
        local_models_unchanged=True,
        original_B_retained=True,
    )


def current_case(models, bank, branch, result, snapshot):
    from . import fork, geometry

    audit = result["probabilistic_robot"]["fork_estimation"].get("audit") or {}
    if audit.get("fork_case"):
        return (copy.deepcopy(audit["fork_case"]), copy.deepcopy(audit["descriptors"]))
    steps = result["fork_candidate_steps"]
    packets = [bank.at(h)[1] for h in steps]
    descriptors = models.cached_descriptors(packets)
    sources = [
        fork.source_card(
            h,
            result["cohorts"][h]["owned_ghosts"],
            snapshot,
            result["local_projections"][h]["source_pose"]["position"],
            packet["views"],
            descriptor,
        )
        for (h, packet, descriptor) in zip(steps, packets, descriptors)
    ]
    case = dict(
        instruction=result["task_instruction"],
        decision_step=result["decision_step"],
        executed_history=[
            geometry.motion(s, i) for (i, s) in enumerate(branch["trace"]["high_level_trace"])
        ],
        option_sources=steps,
        sources=sources,
    )
    return (case, descriptors)
