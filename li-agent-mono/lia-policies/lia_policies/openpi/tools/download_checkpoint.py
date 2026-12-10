"""Download and verify the pinned public pi05 checkpoint object generations."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("pi05_libero.gcs.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    listing = json.loads(args.manifest.read_text())
    prefix = "checkpoints/pi05_libero/"

    def fetch(item):
        if not item["name"].startswith(prefix):
            raise ValueError("manifest object is outside the pinned checkpoint")
        relative = item["name"].removeprefix(prefix)
        if ".." in Path(relative).parts or Path(relative).is_absolute():
            raise ValueError("invalid checkpoint path")
        target = args.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if not target.exists():
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urllib.request.urlopen(
                urllib.request.Request(item["mediaLink"], headers=headers), timeout=60
            ) as response:
                if offset and response.status != 206:
                    raise RuntimeError("checkpoint range resume unsupported")
                with partial.open("ab" if offset else "wb") as stream:
                    while data := response.read(8 * 1024 * 1024):
                        stream.write(data)
            if partial.stat().st_size != int(item["size"]):
                raise ValueError("checkpoint object size mismatch: " + relative)
            partial.rename(target)
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with target.open("rb") as stream:
            while data := stream.read(8 * 1024 * 1024):
                sha.update(data)
                md5.update(data)
        if (
            target.stat().st_size != int(item["size"])
            or sha.hexdigest() != item["lia_sha256"]
            or (
                item.get("md5Hash")
                and base64.b64encode(md5.digest()).decode() != item["md5Hash"]
            )
        ):
            raise ValueError("checkpoint upstream size/checksum mismatch: " + relative)
        print("VERIFIED", relative, flush=True)
        return {
            "path": relative,
            "size_bytes": target.stat().st_size,
            "sha256": sha.hexdigest(),
            "generation": item["generation"],
            "upstream_md5_base64": item.get("md5Hash"),
            "upstream_crc32c_base64": item.get("crc32c"),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(fetch, listing["items"]))
    receipt = {
        "uri": "gs://openpi-assets/checkpoints/pi05_libero/",
        "upstream_config": "pi05_libero",
        "files": receipts,
    }
    target = args.output / "source-receipt.json"
    # Keep an existing verified receipt byte-identical: running readers and
    # model-server trace identity continue to refer to the same immutable file.
    if target.exists():
        if json.loads(target.read_text()) != receipt:
            raise ValueError("existing checkpoint receipt differs from pinned manifest")
    else:
        target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "CHECKPOINT_VERIFIED",
        len(receipts),
        sum(row["size_bytes"] for row in receipts),
        flush=True,
    )


if __name__ == "__main__":
    main()
