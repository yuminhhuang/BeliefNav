import math

CHOICE_SUM_TOLERANCE = 0.02
CHOICE_SELECTION_TOLERANCE = 0.02


def selection_consistency(values, selected, tolerance=CHOICE_SELECTION_TOLERANCE):
    maximum = max(values.values())
    gap = maximum - values[selected]
    return {
        "protocol": "jev-near-maximum-choice-v1",
        "selected": selected,
        "selected_probability": values[selected],
        "highest_options": [k for (k, v) in values.items() if v == maximum],
        "maximum_probability": maximum,
        "gap": gap,
        "tolerance": tolerance,
        "accepted": gap <= tolerance + 1e-12,
        "raw_choice_and_probabilities_preserved": True,
    }


def valid_choice_total(total):
    return math.isfinite(total) and abs(total - 1.0) <= CHOICE_SUM_TOLERANCE + 1e-12
