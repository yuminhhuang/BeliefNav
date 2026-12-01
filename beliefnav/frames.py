from .prompt_config import render as prompt_text
import hashlib
import io
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def direction_name(yaw):
    return ("front", "left", "back", "right")[(yaw + 1) // 3 % 4]


def save_views(cache, branch, images, history):
    if len(images) != 12:
        raise ValueError("Camera Choice requires exactly 12 actual views")
    index = len(branch["trace"]["high_level_trace"])
    directory = Path(cache) / "branches" / branch["id"] / "direction_frames"
    directory.mkdir(parents=True, exist_ok=True)
    views = []
    for yaw, image in enumerate(images):
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        raw = buffer.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        path = directory / f"H{index}_camera{yaw + 1}_{sha[:20]}.png"
        if not path.exists():
            path.write_bytes(raw)
        views.append(
            {
                "camera_id": str(yaw + 1),
                "yaw_index": yaw,
                "direction": direction_name(yaw),
                "decision_step": index,
                "sha256": sha,
                "path": str(path),
                "url": f"/cache/branches/{branch['id']}/direction_frames/{path.name}",
            }
        )
    return {"views": views, "history": [f for f in history if f["decision_step"] < index]}


def camera_sheet(views, history, destination):
    (width, tile, header) = (896, 224, 36)
    past_height = 180 if history else 0
    sheet = Image.new("RGB", (width, past_height + 34 + 3 * (tile + header)), (16, 19, 25))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    if history:
        cell = width // len(history)
        for i, f in enumerate(history):
            draw.text((i * cell + 4, 2), f"PAST H{f['decision_step']}", fill="white", font=font)
            with Image.open(f["path"]) as image:
                image = image.convert("RGB")
                image.thumbnail((cell - 8, 145))
                sheet.paste(image, (i * cell + (cell - image.width) // 2, 30))
    draw.text(
        (4, past_height + 4),
        prompt_text("image_labels.camera_instruction"),
        fill="white",
        font=font,
    )
    for i, f in enumerate(views):
        (x, y) = (i % 4 * tile, past_height + 34 + i // 4 * (tile + header))
        draw.text(
            (x + 5, y + 5), f"{f['camera_id']}. {f['direction'].upper()}", fill="white", font=font
        )
        with Image.open(f["path"]) as image:
            sheet.paste(image.convert("RGB").resize((tile, tile)), (x, y + header))
    sheet.save(destination, format="PNG")
    return sheet
