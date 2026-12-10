#!/usr/bin/env python3
"""Verify the model-only OpenPI environment without touching robot hardware."""

import json

import jax
import jax.numpy as jnp
import openpi
import openpi_client
import torch


def main() -> None:
    devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not devices:
        raise RuntimeError("JAX 未发现 CUDA GPU")
    jax_result = (jnp.ones((256, 256), dtype=jnp.bfloat16) @
                  jnp.ones((256, 256), dtype=jnp.bfloat16)).block_until_ready()
    if float(jax_result[0, 0]) != 256.0:
        raise RuntimeError("JAX BF16 GPU 运算结果异常")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 未发现 CUDA GPU")
    torch_result = (torch.ones((256, 256), device="cuda", dtype=torch.bfloat16) @
                    torch.ones((256, 256), device="cuda", dtype=torch.bfloat16))
    if float(torch_result[0, 0]) != 256.0:
        raise RuntimeError("PyTorch BF16 GPU 运算结果异常")
    print(json.dumps({
        "status": "ready",
        "jax": jax.__version__,
        "jax_devices": [str(device) for device in devices],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "openpi": openpi.__file__,
        "openpi_client": openpi_client.__file__,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
