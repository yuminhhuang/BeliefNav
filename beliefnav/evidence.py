SAMPLING_NAMESPACES = {
    "visual_jev": "3ffc7879d7af3b41090223d2e9fd87f260c33e35d8c8e3ede208770402f9ea5b",
    "jev": "85973cbd0a740dbbbbe6726286f51db876ae487a88a421f6c0d7fb6242f2efea",
}


def semantic_fields(audit, fields):
    result = {key: audit.get(key) for key in fields}
    result["fingerprint"] = audit.get("sampling_namespace", audit["fingerprint"])
    return result
