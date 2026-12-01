import math
import copy, json, re
from .common import ReviewPaused, digest
from .prompt_config import render as prompt_text


def split_instruction(instruction):
    starts = {0, len(instruction)}
    pattern = "(?<=[.!?;])\\s+(?=\\S)|\\b(?:and\\s+)?then\\s+(?:stop\\b)?|\\band\\s+stop\\b"
    for match in re.finditer(pattern, instruction, flags=re.I):
        starts.add(match.start())
    starts = sorted(starts)
    chunks = []
    for a, b in zip(starts, starts[1:]):
        value = instruction[a:b].strip()
        if value:
            chunks.append((a, b))
    merged = []
    for a, b in chunks:
        chunk = instruction[a:b].strip()
        bare = re.sub("^(?:and\\s+)?then\\s+", "", chunk, flags=re.I).strip(" .;!?")
        if merged and re.fullmatch(
            "(?:and\\s+)?(?:turn|go|walk)\\s+(?:to\\s+the\\s+)?(?:left|right|straight|straight ahead)",
            bare,
            re.I,
        ):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if len(merged) > 12:
        merged = [(0, len(instruction))]
    return [instruction[a:b].strip() for (a, b) in merged]


def timeline_question(context):
    spans = [s["instruction_span"] for s in context["jev_plan"]]
    history = (context.get("jev_subtask_history") or {}).get("sequence", [])
    history_text = (
        prompt_text("stage.timeline_history", history=json.dumps(history)) if history else ""
    )
    return {
        "type": "choice",
        "instructions": prompt_text(
            "stage.timeline",
            instruction=json.dumps(context["original_instruction"].strip()),
            step=context["decision_step"],
            history=history_text,
        ),
        "criteria": {chr(65 + i): span for (i, span) in enumerate(spans)},
    }


def neutral_camera_question(task, criteria):
    return {
        "type": "choice",
        "criteria": copy.deepcopy(criteria),
        "instructions": prompt_text(
            "camera.neutral",
            instruction=json.dumps(task.strip(), ensure_ascii=False),
            options="; ".join(f"{k}. {v}" for k, v in criteria.items()),
        ),
    }


def advisory_camera_question(task, subtask, criteria):
    return {
        "type": "choice",
        "criteria": copy.deepcopy(criteria),
        "instructions": prompt_text(
            "camera.advisory",
            instruction=json.dumps(task.strip(), ensure_ascii=False),
            subtask=json.dumps(subtask, ensure_ascii=False),
            options="; ".join(f"{k}. {v}" for k, v in criteria.items()),
        ),
    }


def fork_question(task, steps, current_step, descriptors=None):
    criteria = {
        str(i + 1): prompt_text(
            "fork.option",
            number=i + 1,
            step=h,
            location=prompt_text(
                "fork.current_position" if h == current_step else "fork.historical_position"
            ),
            description=descriptors[i]["description"]
            if descriptors is not None
            else prompt_text("fork.panel_description", number=i + 1),
        )
        for i, h in enumerate(steps)
    }
    return {
        "type": "choice",
        "instructions": prompt_text(
            "fork.with_current" if current_step in steps else "fork.historical_only",
            instruction=json.dumps(task, ensure_ascii=False),
            options="\n".join(f"{k}. {v}" for k, v in criteria.items()),
        ),
        "criteria": criteria,
    }


def sheet_for(groups, labels, destination):
    from PIL import Image, ImageDraw

    (cell_w, cell_h) = (448, 354) if len(groups[0]) == 12 else (224, 250)
    cols = 2 if len(groups) > 1 else 1
    canvas = Image.new("RGB", (cols * cell_w, math.ceil(len(groups) / cols) * cell_h), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    for i, (group, label) in enumerate(zip(groups, labels)):
        (x, y) = (i % cols * cell_w, i // cols * cell_h)
        draw.text((x + 4, y + 4), label, fill="white")
        if not group:
            draw.text(
                (x + 8, y + 55), prompt_text("image_labels.missing_observation"), fill="white"
            )
        tile = 112 if len(group) == 12 else 224
        for j, frame in enumerate(group):
            with Image.open(frame["path"]) as source:
                image = source.convert("RGB")
                image.thumbnail((tile, tile))
                canvas.paste(image, (x + j % 4 * tile, y + 18 + j // 4 * tile))
    canvas.save(destination, format="PNG")


SINGLE_STAGE_PROTOCOL = "single-subtask-current-focus-v1"


def single_stage_audit(context):
    if len(context["jev_plan"]) != 1:
        raise ReviewPaused(
            "Only a single original subtask can be assigned directly as the current stage."
        )
    subtask = context["jev_plan"][0]["instruction_span"]
    audit = {
        "protocol": SINGLE_STAGE_PROTOCOL,
        "backend": "single_subtask",
        "model": None,
        "inference_performed": False,
        "context": copy.deepcopy(context),
        "boundary_assumed": False,
        "within_assumed": True,
        "question": {
            "type": "choice",
            "instructions": "Only one original subtask is listed. It is used as the current focus; no subtask-selection model call was made.",
            "criteria": {"A": subtask},
        },
        "choice_answer": {"type": "choice", "choice": "A", "probabilities": {"A": 1.0}},
        "decision": {
            "selected_index": 0,
            "choice": "A",
            "current_subtask": subtask,
            "selection_policy": "single original subtask; deterministic assignment, not model inference",
        },
        "probability_semantics": "sole-option assignment; NOT model confidence or evidence of completion",
        "paid_api_calls": 0,
        "new_api_calls": 0,
        "api_calls": [],
    }
    return dict(audit, request_hash=digest(audit))


COMPLETED_PHASE = prompt_text("stage.completed_phase")
CURRENT_PHASE = prompt_text("stage.current_phase")


def _choice_options(stages):
    options = [json.dumps(s["instruction_span"], ensure_ascii=False) for s in stages]
    return (
        " or ".join(options)
        if len(options) == 2
        else ", ".join(options[:-1]) + ", or " + options[-1]
    )


def choice_question(original, stages, *, within=False):
    if not isinstance(original, str) or not original.strip():
        raise ReviewPaused(
            "Jev Choice requires the complete task instruction; an unexpanded question cannot be sent."
        )
    if not 2 <= len(stages) <= 12:
        raise ReviewPaused(
            "Jev Choice requires 2–12 subinstruction options; check the instruction split first."
        )
    spans = [stage["instruction_span"] for stage in stages]
    if any((not isinstance(span, str) or not span.strip() for span in spans)):
        raise ReviewPaused("Jev Choice subinstructions must not be empty.")
    prompt = prompt_text(
        "stage.choice",
        instruction=json.dumps(original.strip(), ensure_ascii=False),
        phase=CURRENT_PHASE if within else COMPLETED_PHASE,
        question=prompt_text("stage.current_question" if within else "stage.completed_question"),
        choices=_choice_options(stages),
    )
    return {
        "type": "choice",
        "instructions": prompt,
        "criteria": {chr(65 + i): span for (i, span) in enumerate(spans)},
    }


def legacy_stage_question(original, stages, *, history=()):
    base = choice_question(original, stages, within=True)
    return dict(
        base,
        instructions=prompt_text(
            "stage.legacy",
            instruction=json.dumps(original.strip(), ensure_ascii=False),
            choices=_choice_options(stages),
            history=prompt_text(
                "stage.legacy_history",
                history=", ".join(json.dumps(s, ensure_ascii=False) for s in history),
            )
            if history
            else "",
        ),
    )


OBSERVER_PROMPT = prompt_text("observer.scene")
DESCRIPTOR_PROMPT = prompt_text("observer.descriptor")
