import json
import re


def parse_review_output(raw):
    text = raw.strip()
    match = re.fullmatch("```(?:json)?\\s*\\n([\\s\\S]*?)\\n```", text)
    formatting = "complete_json_fence_removed" if match else "bare_json"
    value = json.loads(match[1] if match else text)
    if not isinstance(value, dict):
        raise ValueError("Review must be one JSON object")
    return (value, formatting)
