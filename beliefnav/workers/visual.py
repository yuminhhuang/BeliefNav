from ..prompt_config import render as prompt_text
import hashlib, json, sys, time
from pathlib import Path


def contact_sheet(paths, observations, destination):
    from PIL import Image, ImageDraw

    if len(paths) != len(observations) or not 1 <= len(paths) <= 4:
        raise ValueError("Expected one to four matching causal observations")
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    width = max((im.width for im in images))
    height = sum((im.height + 28 for im in images))
    sheet = Image.new("RGB", (width, height), (16, 19, 25))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for i, (im, obs) in enumerate(zip(images, observations)):
        draw.text(
            (8, y + 6),
            f"H{obs['decision_step']} | {('CURRENT' if i == len(images) - 1 else 'PAST')}",
            fill="white",
        )
        sheet.paste(im, ((width - im.width) // 2, y + 28))
        y += im.height + 28
    sheet.save(destination, format="PNG")
    return sheet


class VisualJev:
    def __init__(self, cfg):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor

        sys.path.insert(0, str(Path(cfg["repository"]) / "code"))
        from vdm.models.vdm_model import VDM

        torch.set_num_threads(cfg["cpu_threads"])
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 unavailable; no silent quantization/CPU/API fallback")
        device = torch.device(cfg["device"])
        if torch.cuda.mem_get_info(device)[0] < cfg["min_free_gpu_gib"] * 1024**3:
            raise RuntimeError("Insufficient free GPU memory; no unrelated process will be stopped")
        (self.cfg, self.torch) = (cfg, torch)
        self.model = VDM(
            cfg["model_dir"],
            device=cfg["device"],
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            with_heads=False,
        )
        self.model.processor = AutoProcessor.from_pretrained(
            cfg["model_dir"], local_files_only=True, max_pixels=cfg["max_pixels"]
        )
        self.model.tokenizer = self.model.processor.tokenizer
        self.model._option_ids = self.model._build_option_ids()
        self.model.backbone = PeftModel.from_pretrained(
            self.model.backbone, cfg["adapter_dir"], local_files_only=True
        ).eval()
        self.model.requires_grad_(False)

    def review(self, request):
        import importlib.metadata

        (cfg, torch) = (self.cfg, self.torch)
        ctx = request["context"]
        (questions, option_ids) = ([], [])
        for item in ctx["questions"].values():
            if item["type"] != "choice" or not 2 <= len(item["criteria"]) <= 16:
                raise ValueError("Visual Jev only supports Choice with 2–16 supplied options")
            option_ids.append(list(item["criteria"]))
            questions.append(
                {
                    "qtype": "choice",
                    "instruction": item["instructions"],
                    "candidates": [f"{k}: {v}" for (k, v) in item["criteria"].items()],
                }
            )
        shared = build_shared_context(ctx)
        started = time.monotonic()
        image = contact_sheet(
            request["image_paths"], ctx["observations"], ctx["contact_sheet_path"]
        )
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            group = self.model.prepare_group(image, questions, shared_context=shared)
            if int(group.image_grid_thw.prod().item() // 4) > cfg["max_pixels"] // 1024:
                raise ValueError(
                    "Processor exceeded the explicit paper pixel budget; no model decision consumed"
                )
            if max((group.prefix_len + len(s) for s in group.suffix_ids)) > 8192:
                raise ValueError(
                    "Navigation review exceeds explicit 8192-token safety cap; no truncation"
                )
            runner = self.model.run_prefix_share_batch
            output = runner(group)
        (answers, logits) = ({}, {})
        for i, key in enumerate(ctx["questions"]):
            scores = output["lm_option_logits"][i, : group.n_options[i]].float()
            probs = torch.softmax(scores, dim=-1).cpu().tolist()
            ps = dict(zip(option_ids[i], probs))
            answers[key] = {"type": "choice", "choice": max(ps, key=ps.get), "probabilities": ps}
            logits[key] = dict(zip(option_ids[i], scores.cpu().tolist()))
        torch.cuda.synchronize()
        return {
            "answers": answers,
            "candidate_logits": logits,
            "device": cfg["device"],
            "dtype": str(self.model.dtype),
            "max_pixels": cfg["max_pixels"],
            "visual_tokens": int(group.image_grid_thw.prod().item() // 4),
            "execution_path": cfg["execution_path"],
            "question_count": len(questions),
            "prefix_tokens": group.prefix_len,
            "suffix_tokens": [len(s) for s in group.suffix_ids],
            "usage": {
                "input_tokens": group.prefix_len + sum((len(s) for s in group.suffix_ids)),
                "output_tokens": 0,
            },
            "inference_seconds": time.monotonic() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "shared_context": shared,
            "choice_prompt_version": ctx.get("choice_prompt_version"),
            "contact_sheet_sha256": hashlib.sha256(
                Path(ctx["contact_sheet_path"]).read_bytes()
            ).hexdigest(),
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("torch", "transformers", "peft", "torchvision", "tokenizers")
            },
            "calibrated": False,
            "paid_api_calls": 0,
        }


def build_shared_context(ctx):
    return prompt_text("visual_worker.stage_context") + json.dumps(
        ctx["state"], ensure_ascii=False, separators=(",", ":")
    )


class CameraVisualJev(VisualJev):
    def review(self, request):
        from PIL import Image

        (cfg, torch) = (self.cfg, self.torch)
        ctx = request["context"]
        if ctx.get("camera_choice_protocol") != "camera-choice-direction-v1" or set(
            ctx["questions"]
        ) != {"camera_view"}:
            raise ValueError("Expected exactly one numbered camera Choice")
        question = ctx["questions"]["camera_view"]
        keys = [str(i) for i in range(1, 13)]
        if (
            question["type"] != "choice"
            or list(question["criteria"]) != keys
            or len(request["image_paths"]) != 1
        ):
            raise ValueError("Expected camera IDs 1-12 and the verified visual sheet")
        shared = prompt_text("visual_worker.camera_context") + json.dumps(
            ctx["state"], ensure_ascii=False, separators=(",", ":")
        )
        started = time.monotonic()
        with Image.open(request["image_paths"][0]) as source:
            image = source.convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            group = self.model.prepare_group(
                image,
                [
                    {
                        "qtype": "choice",
                        "instruction": question["instructions"],
                        "candidates": [f"{k}: {question['criteria'][k]}" for k in keys],
                    }
                ],
                shared_context=shared,
            )
            tokens = int(group.image_grid_thw.prod().item() // 4)
            if (
                tokens > cfg["max_pixels"] // 1024
                or max((group.prefix_len + len(s) for s in group.suffix_ids)) > 8192
            ):
                raise ValueError("Camera Choice exceeds fixed pixel/token budget; no truncation")
            runner = self.model.run_prefix_share_batch
            output = runner(group)
            scores = output["lm_option_logits"][0, :12].float()
            probabilities = dict(zip(keys, torch.softmax(scores, dim=-1).cpu().tolist()))
        torch.cuda.synchronize()
        return {
            "answers": {
                "camera_view": {
                    "type": "choice",
                    "choice": max(probabilities, key=probabilities.get),
                    "probabilities": probabilities,
                }
            },
            "candidate_logits": dict(zip(keys, scores.cpu().tolist())),
            "device": cfg["device"],
            "dtype": str(self.model.dtype),
            "max_pixels": cfg["max_pixels"],
            "visual_tokens": tokens,
            "question_count": 1,
            "execution_path": cfg["execution_path"],
            "shared_context": shared,
            "camera_choice_protocol": ctx["camera_choice_protocol"],
            "readout_positions": {chr(65 + i): key for (i, key) in enumerate(keys)},
            "usage": {
                "input_tokens": group.prefix_len + sum((len(s) for s in group.suffix_ids)),
                "output_tokens": 0,
            },
            "inference_seconds": time.monotonic() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "contact_sheet_sha256": hashlib.sha256(
                Path(request["image_paths"][0]).read_bytes()
            ).hexdigest(),
            "calibrated": False,
            "paid_api_calls": 0,
        }


class ScoreVisual(VisualJev):
    def review(self, request):
        from PIL import Image

        (ctx, cfg, torch) = (request["context"], self.cfg, self.torch)
        slot = ctx.get("slot")
        if ctx.get("node_score_protocol") != "node-score-pipeline-v1" or set(ctx["questions"]) != {
            slot
        }:
            raise ValueError("Expected exactly one fork-location or observed-ghost Choice")
        q = ctx["questions"][slot]
        keys = list(q["criteria"])
        if (
            q["type"] != "choice"
            or not 2 <= len(keys) <= 16
            or keys != [str(i + 1) for i in range(len(keys))]
            or (len(request["image_paths"]) != 1)
        ):
            raise ValueError("Expected complete numbered options 1-N and one evidence sheet")
        layout = (
            prompt_text("visual_worker.fork_layout")
            if slot == "fork_location"
            else prompt_text("visual_worker.observed_layout")
        )
        shared = (
            layout
            + prompt_text("visual_worker.panel_order")
            + json.dumps(ctx["state"], ensure_ascii=False)
        )
        with Image.open(request["image_paths"][0]) as source:
            image = source.convert("RGB")
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            group = self.model.prepare_group(
                image,
                [
                    {
                        "qtype": "choice",
                        "instruction": q["instructions"],
                        "candidates": [f"{k}: {q['criteria'][k]}" for k in keys],
                    }
                ],
                shared_context=shared,
            )
            tokens = int(group.image_grid_thw.prod().item() // 4)
            if (
                tokens > cfg["max_pixels"] // 1024
                or max((group.prefix_len + len(s) for s in group.suffix_ids)) > 8192
            ):
                raise ValueError("Choice exceeds fixed image/token budget; no truncation")
            run = self.model.run_prefix_share_batch
            logits = run(group)["lm_option_logits"][0, : len(keys)].float()
            ps = dict(zip(keys, torch.softmax(logits, dim=-1).cpu().tolist()))
        torch.cuda.synchronize()
        return {
            "answers": {
                slot: {"type": "choice", "choice": max(ps, key=ps.get), "probabilities": ps}
            },
            "candidate_logits": dict(zip(keys, logits.cpu().tolist())),
            "paid_api_calls": 0,
            "question_count": 1,
            "visual_tokens": tokens,
            "max_pixels": cfg["max_pixels"],
            "shared_context": shared,
            "dtype": str(self.model.dtype),
            "execution_path": cfg["execution_path"],
            "readout_positions": {chr(65 + i): k for (i, k) in enumerate(keys)},
            "inference_seconds": time.monotonic() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "contact_sheet_sha256": hashlib.sha256(
                Path(request["image_paths"][0]).read_bytes()
            ).hexdigest(),
            "calibrated": False,
        }
