# Reproduce from a local FFD checkout

Copy this directory to the checkout root. With Python 3.11+ and PyTorch installed, run this command on either tree. Python 3.10 requires the `tomli` backport. The checks use small CPU tensors and read the checkout you pass as the argument.

```sh
python repro/check.py .
```

| Check | Released code | After `git apply fix.patch` |
|---|---|---|
| Warm-up / capture, valid prefix 128 | 256 / 256 | 128 / 128 |
| Start of the second V row, in elements | 256 | 192 |
| Missing full pages, 129 pages and 128 workers, no tail slot | None | None |
| Same input with a reserved tail slot | Page 128 | None |
| Shipped decode reference, zero scores, values 1, 4, 7 | 1 | 4 |
| Fallback prefill, 32 Q heads and 8 KV heads | Head mismatch | Matches the expected grouped averages |
| Causal fallback, same heads, 1 or 2 queries at end of cache | Wrong values | Matches each query’s prefix average |
| Noncausal fallback, same heads | Matches | Matches |
| Dependency list belongs to | `project.urls` | `project` |

The first three defects concern CUDA. On CPU the script evaluates the relevant call arguments, pointer offsets and split bounds from the selected source. The attention checks execute the release’s reference and fallback functions with CPU SDPA. The last check parses the real TOML. Both runs’ stdout and the wheel metadata are in [cpu.log](cpu.log).

## Optional CUDA confirmation

From the checkout root with CUDA PyTorch and Triton installed, run `python repro/paged_cuda.py`. It uses synthetic tensors. All value addresses in the fixtures are inside their allocations, including on the released code. The split fixture binds a tail buffer with zero valid tokens, so a tail slot exists and its contribution is zero.

| Check | Expected mean before | Expected mean after |
|---|---:|---:|
| Captured graph reading a padded value buffer | 2 | 1 |
| Second row with unequal K/V capacities | 1 | 2 |
| Last-page sentinel with no tail slot | 1 | 1 |
| Same sentinel with a tail slot | 0 | 1 |

These CUDA outputs were measured on an L4 (PyTorch 2.8.0, Triton 3.4.0) and match the table. The script exits unsuccessfully if any element misses the expected patched value. For the separate fast kernel, run the release’s `python scripts/test_kernel_correctness.py` before and after changing the reference.
