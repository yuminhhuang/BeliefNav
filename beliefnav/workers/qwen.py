import json, time
from .output_json import parse_review_output
from ..prompt_config import render as prompt_text


class LocalVLM:
    def __init__(self, config):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        torch.set_num_threads(config["cpu_threads"])
        device = "cuda:0"
        if (
            not torch.cuda.is_available()
            or torch.cuda.mem_get_info(torch.device(device))[0]
            < config["min_free_gpu_gib"] * 1024**3
        ):
            raise RuntimeError("Insufficient free GPU memory for Qwen")
        self.device = device
        (self.config, self.torch) = (config, torch)
        self.processor = AutoProcessor.from_pretrained(
            config["model_dir"],
            local_files_only=True,
            min_pixels=56 * 56,
            max_pixels=config["max_pixels"],
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config["model_dir"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            device_map={"": device},
        )
        self.model.eval()
        self.model.requires_grad_(False)

    def review(self, request):
        from PIL import Image

        content = [{"type": "text", "text": json.dumps(request["context"], ensure_ascii=False)}]
        images = []
        for observation, path in zip(request["context"]["observations"], request["image_paths"]):
            content += [
                {
                    "type": "text",
                    "text": prompt_text(
                        "qwen_worker.image_label", step=observation["decision_step"]
                    ),
                },
                {"type": "image"},
            ]
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        messages = [
            {"role": "system", "content": request["prompt"]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=images, padding=True, return_tensors="pt").to(
            self.device
        )
        started = time.monotonic()
        with self.torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=self.config["max_new_tokens"]
            )
        completion = ids[0, inputs["input_ids"].shape[-1] :]
        decoded = self.processor.decode(
            completion, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        truncated = (
            len(completion) >= self.config["max_new_tokens"] and int(completion[-1]) not in eos
        )
        response = {
            "raw_output": decoded,
            "device": self.device,
            "truncated": truncated,
            "generation_seconds": time.monotonic() - started,
            "usage": {
                "input_tokens": int(inputs["input_ids"].shape[-1]),
                "output_tokens": len(completion),
            },
        }
        if not truncated:
            try:
                (response["result"], response["formatting"]) = parse_review_output(decoded)
            except (json.JSONDecodeError, ValueError):
                response["error"] = (
                    "Local VLM did not return strict JSON; no navigation action is permitted."
                )
        return response


class Descriptor(LocalVLM):
    def _attempt(self, prompt_text, ctx):
        started = time.monotonic()
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)},
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] > 8192:
            raise ValueError("Descriptor input exceeds 8192 tokens; no truncation")
        with self.torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=self.config["max_new_tokens"]
            )
        completion = ids[0, inputs["input_ids"].shape[-1] :]
        decoded = self.processor.decode(
            completion, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        truncated = (
            len(completion) >= self.config["max_new_tokens"] and int(completion[-1]) not in eos
        )
        response = {
            "raw_output": decoded,
            "device": self.device,
            "truncated": truncated,
            "paid_api_calls": 0,
            "prompt": prompt_text,
            "max_new_tokens": self.config["max_new_tokens"],
            "max_description_chars": self.config["max_description_chars"],
            "generation_seconds": time.monotonic() - started,
            "usage": {
                "input_tokens": int(inputs["input_ids"].shape[-1]),
                "output_tokens": len(completion),
            },
        }
        if truncated:
            response.update(
                error="Descriptor generation reached its token limit.", error_code="truncated"
            )
        else:
            try:
                (result, formatting) = parse_review_output(decoded)
            except (json.JSONDecodeError, ValueError):
                response.update(
                    error="Descriptor is not a complete JSON object.", error_code="invalid_json"
                )
            else:
                reason = (
                    "invalid_schema"
                    if set(result) != {"description"}
                    or not isinstance(result.get("description"), str)
                    else "empty_description"
                    if not result["description"].strip()
                    else "description_too_long"
                    if len(result["description"]) > self.config["max_description_chars"]
                    else None
                )
                if reason:
                    response.update(
                        error="Descriptor content failed strict validation.", error_code=reason
                    )
                else:
                    response.update(result=result, formatting=formatting)
        return response

    def review(self, request):
        ctx = request["context"]
        if (
            request["image_paths"]
            or set(ctx) != {"observations", "unordered_caption_set"}
            or ctx["observations"]
        ):
            raise ValueError("Expected only the unordered captions of one observed position")
        captions = ctx["unordered_caption_set"]
        if (
            not isinstance(captions, list)
            or not 1 <= len(captions) <= 12
            or any((not isinstance(c, str) or not c.strip() for c in captions))
            or (captions != sorted(set(captions)))
        ):
            raise ValueError("Expected 1-12 sorted deduplicated camera descriptions")
        response = self._attempt(request["prompt"], ctx)
        return dict(
            response, attempts=[response], retry_count=0, total_usage=dict(response["usage"])
        )
