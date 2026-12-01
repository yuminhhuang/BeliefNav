import json
from ..prompt_config import render as prompt_text, template

PROFILE = "generic_observation_and_pairwise_choice_v1"
CAPTION_PROMPT = prompt_text("observer.contrast")
QUESTION_TEMPLATE = template("contrast.current")


def frozen_profile():
    return {
        "id": PROFILE,
        "caption_prompt": CAPTION_PROMPT,
        "question_template": QUESTION_TEMPLATE,
        "scene_specific_checklist": False,
        "prompt_variants_tried": 1,
        "only_question_placeholder": "verbatim_original_instruction",
    }


def question(instruction, frames, captions, *, historical=False, grounded=False):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("An original instruction is required")
    if len(frames) != 2 or len(captions) != 2:
        raise ValueError("The frozen pairwise probe requires exactly two observations")
    criteria = {
        str(i + 1): prompt_text(
            "contrast.camera_option", camera=f["camera_id"], description=c["description"]
        )
        for i, (f, c) in enumerate(zip(frames, captions))
    }
    criteria["3"] = prompt_text("contrast.unresolved")
    key = (
        "contrast."
        + ("grounded_" if grounded else "")
        + ("historical" if historical else "current")
    )
    return {
        "type": "choice",
        "instructions": prompt_text(key, instruction=json.dumps(instruction)),
        "criteria": criteria,
    }
