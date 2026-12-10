from __future__ import annotations

import os
from dataclasses import dataclass
import importlib.util
import inspect
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SegmentationResult:
    mask: Any
    confidence: float


@dataclass(frozen=True)
class InstanceSegmentationResult:
    masks: tuple[Any, ...]
    confidences: tuple[float, ...]


class NoInstanceFoundError(RuntimeError):
    """Raised when SAM3 runs successfully but finds no matching instance."""


class Sam3TextSegmenter:
    """Lazy SAM3 image segmenter.

    Heavy ML dependencies are imported only when the first segmentation request
    arrives. This keeps ROS package discovery and tests independent from the
    model environment.
    """

    def __init__(
        self,
        use_cuda_autocast: bool = True,
        hf_hub_offline: bool = True,
        model_checkpoint_path: str = "",
        model_config_path: str = "",
    ):
        self.use_cuda_autocast = use_cuda_autocast
        self.hf_hub_offline = hf_hub_offline
        self.model_checkpoint_path = model_checkpoint_path or os.environ.get(
            "LIA_SAM3_CHECKPOINT", ""
        )
        self.model_config_path = model_config_path
        self._model = None
        self._processor = None

    def load(self, confidence: float) -> None:
        if self._processor is not None:
            return
        if self.hf_hub_offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        _require_runtime_dependencies()

        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if self.use_cuda_autocast and not torch.cuda.is_available():
            raise RuntimeError(
                "SAM3 配置为 use_cuda_autocast=true，但当前 Python 环境里 "
                "torch.cuda.is_available() 为 false。请确认安装了 CUDA 版 torch "
                "并且 GPU 可见。use_cuda_autocast 只控制混合精度，不切换模型设备。"
            )

        self._model = build_sam3_image_model(
            **_supported_model_builder_kwargs(
                build_sam3_image_model,
                checkpoint_path=self.model_checkpoint_path,
                config_path=self.model_config_path,
            )
        )
        self._processor = Sam3Processor(self._model, confidence_threshold=confidence)

    def segment_rgb(
        self, rgb_image, prompt: str, confidence: float
    ) -> SegmentationResult:
        instances = self.segment_instances_rgb(
            rgb_image,
            prompt=prompt,
            confidence=confidence,
        )
        best_index = max(
            range(len(instances.masks)),
            key=lambda index: int(np.count_nonzero(instances.masks[index])),
        )
        return SegmentationResult(
            mask=instances.masks[best_index],
            confidence=instances.confidences[best_index],
        )

    def segment_instances_rgb(
        self,
        rgb_image,
        prompt: str,
        confidence: float,
    ) -> InstanceSegmentationResult:
        self.load(confidence=confidence)
        self._processor.set_confidence_threshold(float(confidence))

        import torch
        from PIL import Image

        image = Image.fromarray(rgb_image)
        if self.use_cuda_autocast:
            context = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            context = torch.autocast("cpu", enabled=False)

        with torch.inference_mode(), context:
            state = self._processor.set_image(image)
            state = self._processor.set_text_prompt(prompt=prompt, state=state)

        masks = state["masks"]
        if masks is None or masks.numel() == 0:
            raise NoInstanceFoundError(f"no instance found for text prompt: {prompt!r}")

        masks_cpu = masks.detach().cpu()
        instance_masks = []
        confidences = []
        for index, candidate in enumerate(masks_cpu):
            candidate_mask = candidate.squeeze().numpy()
            if int(np.count_nonzero(candidate_mask)) == 0:
                continue
            instance_masks.append(candidate_mask.astype("uint8") * 255)
            confidences.append(_score_for_mask(state, index, default=confidence))

        if not instance_masks:
            raise NoInstanceFoundError(
                f"SAM3 returned only empty masks for text prompt: {prompt!r}"
            )

        return InstanceSegmentationResult(
            masks=tuple(instance_masks),
            confidences=tuple(confidences),
        )


def _score_for_mask(state: dict[str, Any], index: int, *, default: float) -> float:
    scores = state.get("scores")
    if scores is None:
        return float(default)
    try:
        return float(scores[index].detach().cpu().item())
    except (AttributeError, IndexError, TypeError, ValueError):
        return float(default)


def _require_runtime_dependencies() -> None:
    missing = [
        module_name
        for module_name in ("torch", "sam3")
        if importlib.util.find_spec(module_name) is None
    ]
    if not missing:
        return
    missing_text = ", ".join(missing)
    raise RuntimeError(
        "缺少 SAM3 运行依赖: "
        f"{missing_text}。请在启动 ROS 节点的同一个运行环境（Pixi 或 Docker）中"
        "安装 torch、SAM3 及其依赖，并配置可用的模型权重。"
    )


def _supported_model_builder_kwargs(
    build_sam3_image_model,
    *,
    checkpoint_path: str,
    config_path: str,
) -> dict[str, str]:
    signature = inspect.signature(build_sam3_image_model)
    parameters = signature.parameters
    kwargs = {}
    if checkpoint_path:
        for name in ["checkpoint_path", "ckpt_path", "checkpoint"]:
            if name in parameters:
                kwargs[name] = checkpoint_path
                break
        else:
            raise RuntimeError(
                "SAM3 model builder does not expose a checkpoint path argument"
            )
    if config_path:
        for name in ["config_path", "model_config_path", "config"]:
            if name in parameters:
                kwargs[name] = config_path
                break
        else:
            raise RuntimeError(
                "SAM3 model builder does not expose a config path argument"
            )
    return kwargs
