"""CPU checks for a trusted FFD checkout. Pass its root as the sole argument."""
import ast
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()


def definition(tree, name):
    return next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)


def evaluate(node, env):
    return eval(compile(ast.Expression(node), "<upstream expression>", "eval"), env)


def rhs(tree, name):
    return next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name)


def paged():
    tree = ast.parse((root / "ffd_core/kernels/paged_decode_kernel.py").read_text())
    runner = definition(tree, "CUDAGraphDecodeRunnerQ2FP8Unified")
    wrapper = definition(tree, "attn_forward_decode_quantized")
    stage = definition(tree, "attn_forward_stage1_persistent_unified")
    calls = sorted((n for n in ast.walk(runner) if isinstance(n, ast.Call)
                    and getattr(n.func, "id", "") == wrapper.name), key=lambda n: n.lineno)
    assert len(calls) == 2
    lengths = []
    for call in calls:
        args = {kw.arg: evaluate(kw.value, {"kwargs": {"seq_len": 128}})
                for kw in call.keywords if kw.arg == "seq_len"}
        lengths.append(evaluate(rhs(wrapper, "T_valid"), {"kwargs": args, "T_buffer": 256}))
    print("graph warm-up / capture lengths:", *lengths, "(valid 128)")

    # Bind the actual host launch arguments to the stage signature.
    launch = definition(wrapper, "_launch_persistent").body[0].value
    args = dict(zip((arg.arg for arg in stage.args.args), launch.args))
    args.update({kw.arg: kw.value for kw in launch.keywords if kw.arg})
    v = torch.empty(2, 192, 1, 1)
    zero = torch.zeros(1, dtype=torch.long)
    env = dict(v=0, pid_b=1, pid_hkv=0, HKV=1, V=1, offs_t_sb=zero, v_offs=zero)
    host = {"T_buffer": 256, "v": v}
    for name in ("T_BUFFER", "V_BATCH_STRIDE"):
        if name in args:
            env[name] = evaluate(args[name], host)
    offset = evaluate(rhs(stage, "v_ptrs"), env).item()
    print("V row offset:", offset, "(expected", str(v.stride(0)) + ")")

    for tail in (0, 128):
        host = dict(num_splits=128, NTB=129, T_new=tail)
        host["eff_splits"] = evaluate(rhs(wrapper, "eff_splits"), host)
        host["max_splits"] = evaluate(rhs(wrapper, "max_splits"), host)
        grid = evaluate(launch.func.slice, dict(host, B=1, HKV=1))[0]
        tl = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, num_programs=lambda axis: grid)
        env = dict(tl=tl, NTB=129, NUM_SPLITS=evaluate(args["NUM_SPLITS"], host))
        env["blocks_per_split"] = evaluate(rhs(stage, "blocks_per_split"), env)
        covered = []
        for split in range(grid):
            env["pid_split"] = split
            env["start_tb"] = evaluate(rhs(stage, "start_tb"), env)
            covered.extend(range(env["start_tb"], evaluate(rhs(stage, "end_tb"), env)))
        assert len(covered) == len(set(covered))
        missing = sorted(set(range(129)).difference(covered))
        print(f"missing pages ({host['NTB']} pages, {grid} splits, tail capacity {tail}):", missing)


def attention():
    test = runpy.run_path(str(root / "scripts/test_kernel_correctness.py"))
    q = torch.zeros(1, 1, 1, 1)
    k = torch.zeros(1, 1, 3, 1)
    v = torch.tensor([1., 4., 7.]).reshape_as(k)
    out = test["flash_attn_reference"](q, k, v, 1., 1)
    print("decode reference:", out.item(), "(expected 4.0)")

    # Load just the fallback and its helpers. Importing the model would require Triton.
    tree = ast.parse((root / "ffd_core/modeling/llama.py").read_text())
    handler = next(h for h in ast.walk(tree) if isinstance(h, ast.ExceptHandler)
                   and any(getattr(n, "name", None) == "flash_attn_func" for n in h.body))
    module = ast.Module(body=[definition(tree, "repeat_kv"), *handler.body], type_ignores=[])
    ns = {"torch": torch}
    exec(compile(module, "llama.py", "exec"), ns)
    fallback = ns["flash_attn_func"]
    for q_len, heads, causal in [(3, 32, True), (1, 8, True), (2, 8, True), (2, 8, False)]:
        # Each KV head has a different offset, so the reference checks the grouping too.
        q = torch.zeros(1, q_len, heads, 1)
        k = torch.zeros(1, 3, 8, 1)
        values = v.reshape(1, 3, 1, 1) + torch.arange(8).reshape(1, 1, 8, 1)
        prefix_lengths = range(3 - q_len + 1, 4) if causal else [3] * q_len
        means = [values[:, :length].mean(1) for length in prefix_lengths]
        expected = torch.stack(means, 1).repeat_interleave(heads // 8, 2)
        try:
            out = fallback(q, k, values, causal=causal)
        except RuntimeError as exc:
            if "size of tensor" not in str(exc):
                raise
            result = "head mismatch"
        else:
            result = "ok" if torch.allclose(out, expected) else "wrong values"
        print(f"fallback Q={q_len}, heads={heads}/8, causal={causal}: {result}")


if __name__ == "__main__":
    paged()
    attention()
    metadata = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    print("dependency list in:", "project" if "dependencies" in metadata
          else "project.urls" if "dependencies" in metadata["urls"] else "neither")
