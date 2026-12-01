import copy
import math
import numpy as np
from .state_math import choose_action, fingerprint, local_matrix, unit, MAP
from .language_features import clauses, features as raw_features, support


def features(text):
    parts = text.split(" | ") if text else []
    return set().union(*(raw_features(x) for x in parts)) if parts else set()


NORMAL = "NORMAL"
PORTALS = {"door", "hallway", "arch", "stairs", "opening", "entrance", "exit", "closet"}


def fact_table(history, versions, stages, idf):
    seen = set()
    table = {}
    owners = {}
    for h, source in sorted(history.items(), key=lambda x: int(x[0])):
        images = set(source["images"])
        fresh = images - seen
        texts = []
        if fresh == images and fresh:
            key = tuple(sorted(images))
            texts.append(versions[key]["panorama"])
        for view in source["routes"]:
            if view["image"] in fresh:
                texts.append(view["description"])
        observed = [features(x) for x in texts]
        raw = np.array([max([1.0] + [support(k, x, idf) for x in observed]) for k in stages])
        neutral = float(raw.mean())
        table[h] = dict(
            raw=raw,
            factor=raw / neutral,
            neutral=neutral,
            features=set().union(*observed) if observed else set(),
            fresh_images=sorted(fresh),
            images=sorted(images),
        )
        for image in fresh:
            owners[image] = h
        seen.update(images)
    return (table, owners)


def event_info(before, after, history, poses, motions):
    (a, b) = (np.asarray(poses[before]), np.asarray(poses[after]))
    moved = np.linalg.norm(b - a) > 1e-09
    moves = [m for m in motions if int(before) <= m["from_step"] and m["to_step"] <= int(after)]
    turn = any((abs(m["heading_change_left_degrees"]) > 1e-09 for m in moves))
    vertical = any((abs(m["vertical_displacement_m"]) > 1e-09 for m in moves))
    routes = history[before]["routes"]
    ghosts = {g for view in routes for g in view["ghosts"]}
    portal = bool(features(history[before]["panorama"]) & PORTALS)
    return dict(
        meaningful=bool(moved and (turn or vertical or portal or (len(ghosts) > 1))),
        moved=bool(moved),
        turn=turn,
        vertical=vertical,
        fork=len(ghosts) > 1,
        portal=portal,
        from_step=before,
        to_step=after,
    )


def advance_mask(stages, observation, event):
    if not event["meaningful"] or not observation["fresh_images"]:
        return np.zeros(max(len(stages) - 1, 0), bool)
    return np.array(
        [bool(stages[k + 1] - stages[k] & observation["features"]) for k in range(len(stages) - 1)],
        bool,
    )


def corrected_departures(before, after, anchors, poses, history):
    out = []
    direction = np.asarray(poses[after]) - np.asarray(poses[before])
    if np.linalg.norm(direction) <= 1e-09:
        return out
    timeline = sorted(history, key=int)
    for anchor in anchors:
        if anchor == NORMAL or int(anchor) >= int(before):
            continue
        if np.linalg.norm(np.asarray(poses[before]) - poses[anchor]) > 0.001:
            continue
        i = timeline.index(anchor)
        if i + 1 >= len(timeline):
            continue
        original = np.asarray(poses[timeline[i + 1]]) - poses[anchor]
        if np.linalg.norm(original) <= 1e-09:
            continue
        cosine = float(
            direction @ original / (np.linalg.norm(direction) * np.linalg.norm(original))
        )
        if cosine < 1.0 - 1e-09:
            out.append(anchor)
    return out


def lattice(history, facts, stages, poses, motions, neutral=False):
    K = len(stages)
    initial = np.full(K, 1.0 / K)
    alpha = {NORMAL: initial.copy()}
    trace = []
    previous = None
    for h in sorted(history, key=int):
        if previous is not None:
            event = event_info(previous, h, history, poses, motions)
            advance = advance_mask(stages, facts[h], event)
            recover = corrected_departures(previous, h, alpha, poses, history)
            predicted = {anchor: np.zeros(K) for anchor in alpha}
            if event["meaningful"]:
                predicted.setdefault(previous, np.zeros(K))
            for anchor, values in alpha.items():
                if anchor != NORMAL:
                    if anchor in recover:
                        predicted[anchor] += values / 2.0
                        predicted[NORMAL] += values / 2.0
                    else:
                        predicted[anchor] += values
                    continue
                stay = values / 2.0 if event["meaningful"] else values.copy()
                if event["meaningful"]:
                    predicted[previous] += values / 2.0
                for k, p in enumerate(stay):
                    successors = [k, k + 1] if k < K - 1 and advance[k] else [k]
                    for j in successors:
                        predicted[NORMAL][j] += p / len(successors)
            alpha = predicted
        else:
            event = None
            advance = np.zeros(K - 1, bool)
            recover = []
        if not neutral:
            alpha[NORMAL] *= facts[h]["factor"]
        total = sum((v.sum() for v in alpha.values()))
        alpha = {a: v / total for (a, v) in alpha.items()}
        trace.append(
            dict(
                step=h,
                event=event,
                advance=advance.tolist(),
                recovery_eligible=recover,
                source_stage={a: v.tolist() for (a, v) in alpha.items()},
            )
        )
        previous = h
    return (alpha, trace)


def estimate(observation, text, history, versions, motions, action_model):
    o = observation
    labels = clauses(text["instruction"])
    stages = [features(x) for x in labels]
    K = len(stages)
    vocabulary = set().union(*stages)
    idf = {x: 1.0 + math.log((K + 1) / (1 + sum((x in k for k in stages)))) for x in vocabulary}
    (facts, owners) = fact_table(history, versions, stages, idf)
    update = lattice
    (posterior, trace) = update(history, facts, stages, o["poses"], motions)
    (reference, _) = update(history, facts, stages, o["poses"], motions, neutral=True)
    B = unit(o["B"])
    L = local_matrix(o)
    counts = np.array([len(o["local"][h]) for h in o["keys"]])
    J = np.zeros((len(B), K, len(o["ghosts"])))
    likelihoods = {}
    anchor_stage = {}
    reference_live = 0.0
    for hi, h in enumerate(o["keys"]):
        anchor = NORMAL if h == o["current"] else h
        if anchor in posterior:
            ref = float(reference[anchor].sum())
            stage = posterior[anchor] / ref
            reference_live += ref
            reason = "lattice"
        else:
            stage = np.full(K, 1.0 / K)
            ref = 0.0
            reason = "unmodeled_birth_neutral"
        likelihoods[h] = dict(status_factor=float(stage.sum()), reference_mass=ref, origin=reason)
        anchor_stage[h] = (unit(stage) if stage.sum() > 0 else np.full(K, 1.0 / K)).tolist()
        f = facts[h]
        for gi, ghost in enumerate(o["ghosts"]):
            views = {
                v["image"]: features(v["description"])
                for v in history[h]["routes"]
                if ghost in v["ghosts"]
            }
            raw = np.array(
                [
                    max([f["raw"][k]] + [support(s, x, idf) for x in views.values()])
                    for (k, s) in enumerate(stages)
                ]
            )
            replacement = raw / f["raw"]
            J[hi, :, gi] = B[hi] * stage * replacement * L[hi, gi] * counts[hi]
    J /= J.sum()
    source_joint = J / counts[:, None, None]
    source_joint /= source_joint.sum()
    source = source_joint.sum(axis=(1, 2))
    raw_joint = B[:, None] * L
    static = raw_joint * counts[:, None]
    q = MAP(J.sum(axis=1).max(axis=0))
    qref = MAP(static.max(axis=0))
    (point, action_audit) = choose_action(
        [q, qref], action_model["outcomes"], action_model["weights"]
    )
    states = {"dynamic_reference_guard": {"point": point}}
    actions = {"dynamic_reference_guard": action_audit}
    evidence_reference = None
    live = {NORMAL if h == o["current"] else h for h in o["keys"]}
    latent = {}
    for anchor, stage in posterior.items():
        h = o["current"] if anchor == NORMAL else anchor
        factor = (
            B[o["keys"].index(h)] * reference_live / reference[anchor].sum()
            if anchor in live
            else 1.0
        )
        latent[anchor] = stage * factor
    total = sum((x.sum() for x in latent.values()))
    latent = {a: (v / total).tolist() for (a, v) in latent.items()}
    return dict(
        states=states,
        action_audit=actions,
        belief=dict(
            stages=labels,
            source_keys=o["keys"],
            candidate_keys=o["ghosts"],
            source_stage_candidate_joint=J.tolist(),
            source_probability=source.tolist(),
            source_hierarchy_joint=source_joint.tolist(),
            candidate_probability=J.sum(axis=(0, 1)).tolist(),
            candidate_MAP=q.tolist(),
            phase_by_anchor=anchor_stage,
            status_evidence=likelihoods,
            latent_source_stage=latent,
            dormant_anchors=sorted(
                set(posterior) - live, key=lambda a: -1 if a == NORMAL else int(a)
            ),
            reference_source_stage={a: v.tolist() for (a, v) in reference.items()},
            trace=trace,
            image_factor_owners=owners,
            image_factors={
                h: dict(factor=f["factor"].tolist(), fresh_images=f["fresh_images"])
                for (h, f) in facts.items()
            },
            evidence_reference_status_factor=evidence_reference,
            normal_mode=NORMAL,
            history_sources=sorted(history, key=int),
        ),
    )


class FrozenBDynamicEstimator:
    def __init__(self):
        self.ledger = {}

    def put(self, observation, text, motions, action_model):
        t = int(observation["ordinal"])
        if any((int(h) > t for h in observation["poses"])):
            raise ValueError("Future pose")
        if any((int(h) > t for h in text["sources"])):
            raise ValueError("Future caption")
        if any((m["to_step"] > t or m["from_step"] >= m["to_step"] for m in motions)):
            raise ValueError("Future/invalid motion")
        if set(observation["keys"]) != set(text["sources"]):
            raise ValueError("Source/caption mismatch")
        if str(t) != observation["current"]:
            raise ValueError("CURRENT must follow current pose")
        if (
            self.ledger
            and text["instruction"] != next(iter(self.ledger.values()))["text"]["instruction"]
        ):
            raise ValueError("Instruction changed within one trajectory")
        self.ledger[t] = copy.deepcopy(
            dict(observation=observation, text=text, motions=motions, action_model=action_model)
        )

    def replay(self, until=None):
        history = {}
        versions = {}
        outputs = {}
        for t, packet in sorted(self.ledger.items()):
            if until is not None and t > until:
                break
            history.update(copy.deepcopy(packet["text"]["sources"]))
            for h, source in sorted(packet["text"]["sources"].items(), key=lambda x: int(x[0])):
                versions[tuple(sorted(source["images"]))] = copy.deepcopy(source)
            prediction = estimate(
                packet["observation"],
                packet["text"],
                history,
                versions,
                packet["motions"],
                packet["action_model"],
            )
            prediction["observation_sha256"] = fingerprint(packet)
            outputs[t] = prediction
        return outputs
