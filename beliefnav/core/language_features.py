import re, math

STOP = set(
    "a an the and or to of in on at by with from into through across towards toward out up down you your youll will be is are was were it that this there then have has do does walk walking go going turn turning stop stopping wait continue finish head pass passing past next near straight right left again point area middle".split()
)
ALIASES = {
    "couch": "sofa",
    "couches": "sofa",
    "sofas": "sofa",
    "armchair": "chair",
    "chairs": "chair",
    "beds": "bed",
    "doors": "door",
    "doorway": "door",
    "doorways": "door",
    "staircase": "stairs",
    "stairway": "stairs",
    "stair": "stairs",
    "corridor": "hallway",
    "hall": "hallway",
    "television": "tv",
    "tables": "table",
    "arched": "arch",
    "archway": "arch",
    "bedrooms": "bedroom",
    "bathrooms": "bathroom",
}


def clauses(instruction):
    parts = [
        p.strip()
        for p in re.split(
            "[.!?]+|,\\s*(?=(?:stop|turn|walk|go|head|continue|wait)\\b)", instruction, flags=re.I
        )
        if p.strip()
    ]
    result = []
    for p in parts:
        if result and re.match("(?:you(?:'ll| will)|it |there )", p, re.I):
            result[-1] += ". " + p
        else:
            result.append(p)
    return result or [instruction]


def features(text):
    if not text or "DESCRIPTION UNAVAILABLE" in text or "OBSERVATION WITHHELD" in text:
        return set()
    text = (
        text.lower()
        .replace("living room", "living_room")
        .replace("living area", "living_room")
        .replace("dining room", "dining_room")
        .replace("dining area", "dining_room")
    )
    tokens = [ALIASES.get(t, t) for t in re.findall("[a-z_]+", text) if t not in STOP]
    result = {t for t in tokens if t not in {"floor", "wall", "ceiling", "room"}}
    result.update((a + " " + b for (a, b) in zip(tokens, tokens[1:])))
    return result


def support(task, seen, idf):
    if not task or not seen:
        return 1.0
    return 1.0 + math.fsum((idf[x] for x in sorted(task & seen))) / math.fsum(
        (idf[x] for x in sorted(task))
    )
