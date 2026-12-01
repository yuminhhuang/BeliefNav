import json
import os
import sys
import traceback
from ..prompt_config import check_worker

stream = sys.stdout
sys.stdout = sys.stderr
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
family = sys.argv[1]
model = None
for line in sys.stdin:
    try:
        request = json.loads(line)
        if request["method"] == "close":
            break
        check_worker(request)
        cfg = request["config"]
        if family == "visual":
            from .visual import VisualJev, CameraVisualJev, ScoreVisual

            if model is None:
                model = VisualJev(cfg)
            methods = {
                "stage": VisualJev.review,
                "camera": CameraVisualJev.review,
                "score": ScoreVisual.review,
            }
            response = methods[request["role"]](model, request)
        elif family == "qwen":
            from .qwen import LocalVLM, Descriptor

            if model is None:
                model = Descriptor(cfg)
            model.config = cfg
            methods = {"caption": LocalVLM.review, "summary": Descriptor.review}
            response = methods[request["role"]](model, request)
        else:
            raise ValueError("Unknown model process")
        stream.write(
            "@BELIEFNAV@" + json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n"
        )
        stream.flush()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        stream.write(
            "@BELIEFNAV@" + json.dumps({"error": type(exc).__name__ + ": " + str(exc)}) + "\n"
        )
        stream.flush()
