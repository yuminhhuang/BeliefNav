import copy, hashlib, json, math, re
from pathlib import Path
from .common import ReviewPaused
from .core.choice_probabilities import (
    CHOICE_SUM_TOLERANCE,
    valid_choice_total,
    selection_consistency,
)


def validate_images(cache, context, frames):
    if not frames or len(frames) != len(context["observations"]):
        raise ReviewPaused(
            "Jev visual descriptions require actual causal images, not an instruction alone."
        )
    indices = []
    for frame, obs in zip(frames, context["observations"]):
        path = Path(frame["path"]).resolve()
        if cache not in path.parents or not path.is_file() or path.stat().st_size > 3000000:
            raise ReviewPaused("Invalid Jev image path or size.")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest() != frame["sha256"]
            or frame["sha256"] != obs["image_sha256"]
            or frame["decision_step"] != obs["decision_step"]
        ):
            raise ReviewPaused("Jev image validation does not match the causal context.")
        indices.append(frame["decision_step"])
    if (
        indices != sorted(set(indices))
        or indices[-1] != context["decision_step"]
        or any((type(i) != int or not 0 <= i <= context["decision_step"] for i in indices))
    ):
        raise ReviewPaused("Jev does not accept future frames or observations out of order.")


def probability(value):
    if type(value) not in (int, float) or not math.isfinite(value) or (not 0 <= value <= 1):
        raise ReviewPaused("Invalid Jev probability field.")
    return float(value)


def parse_answer(response, kind, options=None, model="jev-1.13.0"):
    if not isinstance(response, dict) or response.get("model") != model:
        raise ReviewPaused("The Jev response model version does not match the pinned version.")
    answers = response.get("answers", {})
    if not isinstance(answers, dict) or set(answers) != {kind}:
        raise ReviewPaused("The question IDs returned by Jev do not match the request.")
    answer = answers[kind]
    if not isinstance(answer, dict):
        raise ReviewPaused("Invalid Jev answer structure.")
    if answer.get("type") != "choice" or answer.get("choice") not in options:
        raise ReviewPaused("Jev returned an invalid choice option.")
    distribution = answer.get("probabilities", {})
    if not isinstance(distribution, dict) or set(distribution) != set(options):
        raise ReviewPaused("The Jev choice response is missing probabilities for some options.")
    values = {k: probability(v) for (k, v) in distribution.items()}
    (total, maximum) = (math.fsum(values.values()), max(values.values()))
    problems = []
    if not valid_choice_total(total):
        problems.append(
            f"Invalid Jev choice probability sum: got {total:.12g}, expected 1 (tolerance {CHOICE_SUM_TOLERANCE:g})"
        )
    selected = answer["choice"]
    consistency = selection_consistency(values, selected)
    if not consistency["accepted"]:
        highest = ", ".join((str(k) for (k, v) in values.items() if v == maximum))
        problems.append(
            f"The selected Jev choice does not match the highest probability: selected {selected} (probability {values[selected]:.12g}), highest {highest} (probability {maximum:.12g}); gap {consistency['gap']:.12g}, allowed gap {consistency['tolerance']:g}"
        )
    if problems:
        raise ReviewPaused("; ".join(problems) + ".")
    return {
        "type": "choice",
        "choice": answer["choice"],
        "probabilities": values,
        "confidence": probability(answer.get("confidence")),
        **({"selection_consistency": consistency} if consistency["gap"] > 1e-06 else {}),
    }


PROTOCOL = "observer-caption-lossless-format-v2"
JSON_ERROR = "Local VLM did not return strict JSON; no navigation action is permitted."


def _recover_strings(raw):
    text = raw.strip()
    fence = re.fullmatch("```(?:json)?\\s*\\n([\\s\\S]*?)\\n```", text)
    text = (fence[1] if fence else text).strip()
    decoder = json.JSONDecoder()
    position = 0
    (removed, result) = ([], {})

    def whitespace():
        nonlocal position
        while position < len(text) and text[position] in " \t\r\n":
            position += 1

    def consume(char):
        nonlocal position
        whitespace()
        if position >= len(text) or text[position] != char:
            raise ValueError("Incomplete or unsupported caption syntax")
        position += 1

    def string():
        nonlocal position
        whitespace()
        (value, position) = decoder.raw_decode(text, position)
        if not isinstance(value, str):
            raise ValueError("Only complete generated strings may be recovered")
        return value

    consume("{")
    while True:
        key = string()
        if key in result:
            raise ValueError("Duplicate caption key")
        consume(":")
        result[key] = string()
        whitespace()
        if position < len(text) and text[position] == ")":
            removed.append({"offset": position, "text": ")"})
            position += 1
            whitespace()
        if position < len(text) and text[position] == "}":
            position += 1
            break
        consume(",")
    whitespace()
    while position < len(text) and text[position] == "}":
        removed.append({"offset": position, "text": "}"})
        position += 1
        whitespace()
    if position != len(text) or not removed:
        raise ValueError("Unaccounted caption output or no recognized repair")
    return (
        result,
        {
            "operation": "remove_redundant_closing_punctuation_outside_strings",
            "removed": removed,
            "offset_basis": "stripped_unfenced_json_body",
            "complete_json_fence_removed": bool(fence),
        },
    )


def canonicalize(response):
    if not isinstance(response, dict) or response.get("truncated"):
        return response
    result = response.get("result")
    repair = None
    if response.get("error"):
        if (
            response["error"] != JSON_ERROR
            or result is not None
            or (not isinstance(response.get("raw_output"), str))
        ):
            return response
        try:
            (result, repair) = _recover_strings(response["raw_output"])
        except (ValueError, IndexError):
            return response
    if (
        not isinstance(result, dict)
        or "description" not in result
        or set(result) - {"description", "uncertainty", "camera_layout"}
        or (not all((isinstance(value, str) for value in result.values())))
    ):
        return response
    if "camera_layout" in result and result["camera_layout"] not in ("monocular", "panorama"):
        return response
    if set(result) == {"description"} and repair is None:
        return response
    out = copy.deepcopy(response)
    description = result["description"]
    uncertainty = result.get("uncertainty", "")
    out["result"] = {
        "description": description + ("\nUncertainty: " + uncertainty if uncertainty else "")
    }
    out["observation_schema"] = {
        "protocol": PROTOCOL,
        "original_result": copy.deepcopy(result),
        "content_added_by_adapter": False,
        "generation_retried": False,
        "operation": "retain generated description and uncertainty strings; preserve layout metadata in audit",
    }
    if repair is not None:
        out["observation_schema"].update(
            syntax_repair=repair,
            original_error=out.pop("error"),
            raw_output_sha256=hashlib.sha256(response["raw_output"].encode()).hexdigest(),
        )
    return out
