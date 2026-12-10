"""Load local SAM3 weights on the GPU and optionally segment an RGB image."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from .sam3_model import Sam3TextSegmenter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="", help="Overrides LIA_SAM3_CHECKPOINT"
    )
    parser.add_argument(
        "--image", type=Path, help="Run real inference on this RGB image"
    )
    parser.add_argument("--prompt", default="lemon")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument(
        "--output", type=Path, default=Path("data/logs/perception/sam3")
    )
    args = parser.parse_args()
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    segmenter = Sam3TextSegmenter(model_checkpoint_path=args.checkpoint)
    checkpoint = Path(segmenter.model_checkpoint_path)
    if not checkpoint.is_file():
        parser.error("Set --checkpoint or LIA_SAM3_CHECKPOINT to a local sam3.pt file")
    from PIL import Image
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    # Read input before allocating the model so invalid paths fail immediately.
    rgb = None
    if args.image is not None:
        with Image.open(args.image) as image:
            rgb = np.asarray(image.convert("RGB"))
    start = time.monotonic()
    segmenter.load(confidence=args.confidence)
    torch.cuda.synchronize()
    report = dict(
        checkpoint=str(checkpoint.resolve()),
        torch=torch.__version__,
        torchvision=version("torchvision"),
        sam3=version("sam3"),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        load_seconds=time.monotonic() - start,
        inference_ran=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if rgb is not None:
        start = time.monotonic()
        result = segmenter.segment_rgb(
            rgb, prompt=args.prompt, confidence=args.confidence
        )
        torch.cuda.synchronize()
        report.update(
            inference_ran=True,
            image=str(args.image.resolve()),
            prompt=args.prompt,
            inference_seconds=time.monotonic() - start,
            confidence=result.confidence,
            mask_pixels=int(np.count_nonzero(result.mask)),
        )
        mask_path = args.output / "mask.png"
        Image.fromarray(result.mask).save(mask_path)
        overlay = rgb.copy()
        selected = result.mask > 0
        overlay[selected] = (rgb[selected] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(
            np.uint8
        )
        Image.fromarray(overlay).save(args.output / "overlay.png")
        report["mask"] = str(mask_path.resolve())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
