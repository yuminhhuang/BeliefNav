import copy
import hashlib
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_rays(source, rays, destination):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.open(source).convert("RGB")
    (width, height) = image.size
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    for index, ray in enumerate(rays):
        fraction = ray["image_x_fraction_from_left"]
        if not 0 <= fraction <= 1:
            raise ValueError("Candidate ray outside source camera")
        x = round(fraction * (width - 1))
        for y in range(28, height - 12, 12):
            draw.line((x, y, x, min(y + 5, height - 13)), fill=(255, 220, 0), width=1)
        draw.polygon([(x - 5, 20), (x + 5, 20), (x, 27)], fill=(255, 220, 0))
        draw.polygon(
            [(x - 5, height - 5), (x + 5, height - 5), (x, height - 12)], fill=(255, 220, 0)
        )
        label = "R" + str(index + 1)
        left = max(0, min(width - 28, x - 12))
        draw.rectangle((left, 1, left + 26, 18), fill=(20, 20, 20))
        draw.text((left + 3, 2), label, font=font, fill=(255, 220, 0))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG")
    return {
        "source_sha256": sha(source),
        "rendered_sha256": sha(destination),
        "size": [width, height],
        "rays": copy.deepcopy(rays),
        "semantics": "horizontal ray guides only; no endpoint, depth or traversability assertion",
    }
