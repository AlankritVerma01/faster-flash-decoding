"""Optional synthetic CUDA check. Run from the FFD root. No model is needed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "ffd_core/kernels"))
from paged_decode_kernel import CUDAGraphDecodeRunnerQ2FP8Unified, attn_forward_decode_quantized

PAGE = 128


def inputs(batch, key_capacity, value_capacity, valid):
    fp16 = dict(device="cuda", dtype=torch.float16)
    return dict(
        q=torch.ones(batch, 1, 1, 128, **fp16),
        k_q=torch.full((batch, key_capacity, 1, 32), 255, device="cuda", dtype=torch.uint8),
        k_scale=torch.ones(batch, 1, 128, **fp16),
        v=torch.zeros(batch, value_capacity, 1, 128, **fp16),
        seq_len=valid, use_fp8_residual=False,
    )


def check(label, out, expected):
    passed = torch.allclose(out, torch.full_like(out, expected), atol=0.001, rtol=0)
    print(f"{label}: mean={out.float().mean().item():.4f}, expected={expected}, "
          f"{'PASS' if passed else 'FAIL'}")
    return passed


def main():
    # All keys are identical. Every retained token gets equal weight.
    data = inputs(1, 256, 256, 128)
    data["v"][:, :128] = 1
    data["v"][:, 128:] = 3
    runner = CUDAGraphDecodeRunnerQ2FP8Unified(**data)
    results = [check("graph valid prefix", runner.replay_only(), 1)]

    # Even the old address stays inside V storage. The shifted window sees
    # half of row one's valid prefix and half of its zero-filled padding.
    data = inputs(2, 256, 192, 128)
    data["v"][1, :128] = 2
    out = attn_forward_decode_quantized(**data)
    results.append(check("V batch stride", out[1], 2))

    data = inputs(1, 129 * PAGE, 129 * PAGE, 129 * PAGE)
    data["v"][:, -PAGE:] = 129
    results.append(check("no tail", attn_forward_decode_quantized(**data), 1))
    data["k_new"] = torch.zeros_like(data["v"][:, :PAGE])
    data["v_new"] = torch.zeros_like(data["k_new"])
    data["current_len"] = 0  # reserve a tail slot but give it zero attention mass
    results.append(check("tail slot", attn_forward_decode_quantized(**data), 1))
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
