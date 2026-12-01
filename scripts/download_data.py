from __future__ import annotations
import argparse
import binascii
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Dict, Iterable
import zlib
import requests

ARCHIVE_URL = "https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files/resolve/main/extra_files.zip?download=true"
R2R_EVAL_MEMBERS = (
    "extra_files/data/ddppo-models/gibson-2plus-resnet50.pth",
    "extra_files/data/wp_pred/check_cwp_bestdist_hfov90",
    "extra_files/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz",
    "extra_files/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth",
    "extra_files/pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt",
)
CLIP_URL = "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


class RangeClient:
    def __init__(self, url: str, timeout: int = 60) -> None:
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers.update({"User-Agent": "ETP-R1-local-eval/1.0"})

    def get(self, start: int, end: int) -> bytes:
        expected = end - start + 1
        out = bytearray()
        cursor = start
        attempts = 0
        while len(out) < expected:
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={cursor}-{end}"}, timeout=(20, self.timeout)
                )
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(
                        f"server ignored byte range {cursor}-{end}: HTTP {response.status_code}"
                    )
                payload = response.content
                if not payload:
                    raise RuntimeError("empty byte-range response")
                out.extend(payload)
                cursor += len(payload)
                attempts = 0
            except (requests.RequestException, RuntimeError) as exc:
                attempts += 1
                if attempts > 8:
                    raise RuntimeError(f"failed to read archive range {cursor}-{end}") from exc
                time.sleep(min(2**attempts, 30))
        if len(out) != expected:
            raise RuntimeError(f"range length mismatch: wanted {expected}, got {len(out)}")
        return bytes(out)

    def download(self, start: int, size: int, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        downloaded = destination.stat().st_size if destination.exists() else 0
        if downloaded > size:
            raise RuntimeError(f"oversized partial download: {destination}")
        mode = "ab" if downloaded else "wb"
        last_report = downloaded
        with destination.open(mode) as output:
            while downloaded < size:
                end = min(start + size - 1, start + downloaded + 64 * 2**20 - 1)
                attempts = 0
                while True:
                    try:
                        response = self.session.get(
                            self.url,
                            headers={"Range": f"bytes={start + downloaded}-{end}"},
                            stream=True,
                            timeout=(20, self.timeout),
                        )
                        response.raise_for_status()
                        if response.status_code != 206:
                            raise RuntimeError(f"server ignored range: HTTP {response.status_code}")
                        before = downloaded
                        for chunk in response.iter_content(chunk_size=4 * 2**20):
                            if not chunk:
                                continue
                            output.write(chunk)
                            downloaded += len(chunk)
                        if downloaded == before:
                            raise RuntimeError("empty streamed range")
                        break
                    except (requests.RequestException, RuntimeError) as exc:
                        attempts += 1
                        if attempts > 8:
                            raise RuntimeError(
                                f"download failed at {downloaded}/{size} bytes"
                            ) from exc
                        time.sleep(min(2**attempts, 30))
                if downloaded - last_report >= 128 * 2**20 or downloaded == size:
                    print(f"    {downloaded / 2**30:.2f}/{size / 2**30:.2f} GiB", flush=True)
                    last_report = downloaded
        if downloaded != size:
            raise RuntimeError(f"download size mismatch for {destination}")


def _zip64_values(extra: bytes, usize: int, csize: int, offset: int):
    cursor = 0
    while cursor + 4 <= len(extra):
        (field_id, field_size) = struct.unpack_from("<HH", extra, cursor)
        field = extra[cursor + 4 : cursor + 4 + field_size]
        if field_id == 1:
            p = 0
            if usize == 4294967295:
                usize = struct.unpack_from("<Q", field, p)[0]
                p += 8
            if csize == 4294967295:
                csize = struct.unpack_from("<Q", field, p)[0]
                p += 8
            if offset == 4294967295:
                offset = struct.unpack_from("<Q", field, p)[0]
            return (usize, csize, offset)
        cursor += 4 + field_size
    return (usize, csize, offset)


def read_archive_directory(client: RangeClient):
    first = client.get(0, 0)
    response = client.session.get(client.url, headers={"Range": "bytes=0-0"}, timeout=(20, 60))
    response.raise_for_status()
    total_size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
    del first, response
    tail_size = min(total_size, 1024 * 1024)
    tail_start = total_size - tail_size
    tail = client.get(tail_start, total_size - 1)
    eocd_at = tail.rfind(b"PK\x05\x06")
    if eocd_at < 0:
        raise RuntimeError("ZIP end-of-directory record not found")
    eocd = struct.unpack_from("<4s4H2LH", tail, eocd_at)
    (entries, central_size, central_offset) = (eocd[4], eocd[5], eocd[6])
    if entries == 65535 or central_offset == 4294967295:
        locator_at = tail.rfind(b"PK\x06\x07", 0, eocd_at)
        if locator_at < 0:
            raise RuntimeError("ZIP64 locator not found")
        zip64_offset = struct.unpack_from("<4sLQL", tail, locator_at)[2]
        record = client.get(zip64_offset, zip64_offset + 55)
        values = struct.unpack_from("<4sQ2H2L4Q", record)
        (entries, central_size, central_offset) = (values[7], values[8], values[9])
    central = client.get(central_offset, central_offset + central_size - 1)
    members: Dict[str, dict] = {}
    cursor = 0
    for _ in range(entries):
        values = struct.unpack_from("<4s6H3I5H2I", central, cursor)
        if values[0] != b"PK\x01\x02":
            raise RuntimeError(f"invalid central-directory record at {cursor}")
        (flag, method, crc) = (values[3], values[4], values[7])
        (csize, usize) = (values[8], values[9])
        (name_len, extra_len, comment_len) = (values[10], values[11], values[12])
        offset = values[16]
        name_bytes = central[cursor + 46 : cursor + 46 + name_len]
        encoding = "utf-8" if flag & 2048 else "cp437"
        name = name_bytes.decode(encoding)
        extra = central[cursor + 46 + name_len : cursor + 46 + name_len + extra_len]
        (usize, csize, offset) = _zip64_values(extra, usize, csize, offset)
        members[name] = {
            "compressed_size": csize,
            "size": usize,
            "offset": offset,
            "method": method,
            "crc32": crc,
        }
        cursor += 46 + name_len + extra_len + comment_len
    return (total_size, members)


def _crc_and_size(path: Path):
    crc = 0
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(8 * 2**20):
            crc = binascii.crc32(chunk, crc)
            size += len(chunk)
    return (crc & 4294967295, size)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 2**20):
            digest.update(chunk)
    return digest.hexdigest()


def verify_downloaded_assets(root: Path) -> None:
    manifest_path = root / "data/r2r_eval_asset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing asset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["selected_members"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid asset manifest path")
        path = root / relative
        (crc, size) = _crc_and_size(path)
        if size != int(entry["size"]) or crc != int(entry["crc32"]):
            raise RuntimeError(f"asset validation failed: {path} (size={size}, crc32={crc:08x})")
        print(f"[verified] {entry['path']}")
    clip_sha256 = manifest.get("clip_sha256")
    if clip_sha256:
        clip_path = root / "data/clip/ViT-B-32.pt"
        digest = _sha256(clip_path)
        if digest != clip_sha256:
            raise RuntimeError(f"CLIP SHA256 mismatch: expected {clip_sha256}, got {digest}")
        print("[verified] data/clip/ViT-B-32.pt")
    print("[done] all R2R-CE evaluation assets passed offline validation")


def extract_member(client: RangeClient, member: str, meta: dict, root: Path):
    relative = Path(member).relative_to("extra_files")
    target = root / relative
    if target.exists():
        (crc, size) = _crc_and_size(target)
        if size == meta["size"] and crc == meta["crc32"]:
            print(f"[skip] {relative} (verified)")
            return target
        raise RuntimeError(f"existing file failed validation: {target}")
    header = client.get(meta["offset"], meta["offset"] + 29)
    values = struct.unpack("<4s5H3I2H", header)
    if values[0] != b"PK\x03\x04":
        raise RuntimeError(f"bad local ZIP header for {member}")
    (name_len, extra_len) = (values[-2], values[-1])
    data_start = meta["offset"] + 30 + name_len + extra_len
    compressed = target.with_name(target.name + ".deflate.part")
    print(f"[download] {relative} ({meta['compressed_size'] / 2**30:.2f} GiB compressed)")
    client.download(data_start, meta["compressed_size"], compressed)
    target.parent.mkdir(parents=True, exist_ok=True)
    unpacked = target.with_name(target.name + ".unpacked.part")
    crc = 0
    size = 0
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if meta["method"] == 8 else None
    if meta["method"] not in (0, 8):
        raise RuntimeError(f"unsupported ZIP compression method {meta['method']}")
    with compressed.open("rb") as source, unpacked.open("wb") as output:
        while chunk := source.read(8 * 2**20):
            payload = decompressor.decompress(chunk) if decompressor else chunk
            output.write(payload)
            crc = binascii.crc32(payload, crc)
            size += len(payload)
        if decompressor:
            payload = decompressor.flush()
            output.write(payload)
            crc = binascii.crc32(payload, crc)
            size += len(payload)
    crc &= 4294967295
    if size != meta["size"] or crc != meta["crc32"]:
        raise RuntimeError(f"validation failed for {member}: size={size}, crc32={crc:08x}")
    os.replace(unpacked, target)
    compressed.unlink()
    print(f"[ok] {relative} ({size / 2**30:.2f} GiB)")
    return target


def download_regular_file(url: str, target: Path, sha256: str) -> None:
    if target.exists():
        digest = _sha256(target)
        if digest == sha256:
            print(f"[skip] {target.relative_to(target.parents[2])} (verified)")
            return
        raise RuntimeError(f"existing file failed SHA256 validation: {target}")
    session = requests.Session()
    session.trust_env = False
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    downloaded = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
    with session.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        mode = "ab" if downloaded and response.status_code == 206 else "wb"
        with part.open(mode) as output:
            for chunk in response.iter_content(chunk_size=4 * 2**20):
                if chunk:
                    output.write(chunk)
    digest = _sha256(part)
    if digest != sha256:
        raise RuntimeError(f"SHA256 mismatch for {target}: {digest}")
    os.replace(part, target)
    print(f"[ok] {target} ({target.stat().st_size / 2**20:.1f} MiB)")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root", type=Path, default=Path(__file__).resolve().parents[1], help="Project root"
    )
    parser.add_argument("--archive-url", default=ARCHIVE_URL)
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify all manifest assets locally without any network request",
    )
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    if args.verify_only:
        verify_downloaded_assets(root)
        return 0
    client = RangeClient(args.archive_url)
    (total_size, members) = read_archive_directory(client)
    selected = []
    pins = json.loads((Path(__file__).resolve().parents[1] / "configs/assets.json").read_text())
    for member in R2R_EVAL_MEMBERS:
        if member not in members:
            raise RuntimeError(f"required member is absent from archive: {member}")
        if any(members[member][key] != value for key, value in pins[member].items()):
            raise RuntimeError("Public asset differs from the fixed release: " + member)
        path = extract_member(client, member, members[member], root)
        selected.append({"member": member, "path": str(path.relative_to(root)), **members[member]})
    if not args.skip_clip:
        download_regular_file(CLIP_URL, root / "data/clip/ViT-B-32.pt", CLIP_SHA256)
    manifest = {
        "source": args.archive_url,
        "archive_size": total_size,
        "proxy_environment_used": False,
        "selected_members": selected,
        "clip_source": None if args.skip_clip else CLIP_URL,
        "clip_sha256": None if args.skip_clip else CLIP_SHA256,
    }
    manifest_path = root / "data/r2r_eval_asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
