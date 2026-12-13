#!/usr/bin/env python
"""Serving-path dense/native benchmark with per-iteration batch tracing.

Run one arm per process. Pin CUDA_VISIBLE_DEVICES to GPU 4 or 5 and use a fresh
VLLM_CACHE_ROOT for each model/configuration. The native arm loads the selected
native_codebook modules from source in-process; it never modifies site-packages.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("dense", "native"), required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-dir")
    parser.add_argument("--prompts", type=int, default=100)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--max-num-seqs", type=int,
                        choices=(1, 8, 16, 24, 32, 48, 64, 100, 500),
                        required=True)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.85)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--json-out", required=True)
    return parser.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_native_modules(source_dir):
    import vllm.model_executor.layers.quantization as quant_package

    source_dir = Path(source_dir).resolve()
    loaded = {}
    for name in ("native_codebook_triton", "native_codebook"):
        path = source_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"vllm.model_executor.layers.quantization.{name}", path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(quant_package, name, module)
        loaded[name] = module
    return loaded


def run(args):
    # Respect the physical-device restriction before importing torch/vLLM.
    requested = str(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, requested):
        raise RuntimeError("CUDA_VISIBLE_DEVICES conflicts with --gpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = requested
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    if "H20" not in props.name:
        raise RuntimeError(f"Expected H20, got {props.name}")

    native = {}
    if args.arm == "native":
        if not args.source_dir:
            raise RuntimeError("--source-dir is required for --arm native")
        native = load_native_modules(args.source_dir)

    # Report runtime/source identities after loading, before model construction.
    import vllm
    print(f"arm={args.arm} gpu={props.name} physical_gpu={requested}")
    print(f"python={sys.executable} torch={torch.__version__} vllm={vllm.__file__}")
    for name, module in native.items():
        print(f"{name}={module.__file__} sha256={sha256(module.__file__)}")
    print(f"workload: prompts={args.prompts} input={args.input_len} "
          f"output={args.output_len} max_num_seqs={args.max_num_seqs} "
          f"max_model_len={args.max_model_len} TP=1 dtype=bf16 graph=on")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dataset = RandomDataset(random_seed=0)
    samples = dataset.sample(
        tokenizer,
        num_requests=args.prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        no_oversample=True,
    )
    prompt_list = [sample.prompt for sample in samples]
    prompt_lens = [len(tokenizer(prompt)["input_ids"]) for prompt in prompt_list]
    if set(prompt_lens) != {args.input_len}:
        raise RuntimeError(f"Prompt lengths are not fixed: {sorted(set(prompt_lens))}")

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=False,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )
    runner = None
    patched = []
    try:
        executor = llm.llm_engine.model_executor
        runner = executor.driver_worker.model_runner
        if not isinstance(runner, GPUModelRunner):
            raise RuntimeError(f"Unexpected runner type: {type(runner)}")

        original = {
            "execute_model": runner.execute_model,
            "gather_batch_req_state": runner.gather_batch_req_state,
            "prepare_inputs": runner.prepare_inputs,
        }
        trace_enabled = False
        current = None
        records = []

        def gather_wrapper(self, scheduler_output, dummy_run):
            state, uniform = original["gather_batch_req_state"](
                scheduler_output, dummy_run
            )
            if trace_enabled and current is not None and state is not None:
                counts = state.num_scheduled_tokens
                prefill_mask = state.is_prefilling_np
                current.update(
                    actual_rows=int(state.num_tokens),
                    actual_reqs=int(len(counts)),
                    prefill_reqs=int(prefill_mask.sum()),
                    decode_reqs=int((~prefill_mask).sum()),
                    prefill_rows=int(counts[prefill_mask].sum()),
                    decode_rows=int(counts[~prefill_mask].sum()),
                    has_prefill=bool(state.has_prefill),
                )
            return state, uniform

        def prepare_wrapper(self, scheduler_output, state, batch_desc,
                            num_active_loras):
            batch = original["prepare_inputs"](
                scheduler_output, state, batch_desc, num_active_loras
            )
            if trace_enabled and current is not None:
                current["padded_rows"] = int(batch.num_tokens_after_padding)
                current["graph_mode"] = str(batch_desc.cg_mode)
            return batch

        def execute_wrapper(self, scheduler_output, *call_args, **call_kwargs):
            nonlocal current
            if not trace_enabled:
                return original["execute_model"](
                    scheduler_output, *call_args, **call_kwargs
                )
            # Kernel-path counters (task 2.2): clear before the iteration,
            # snapshot after, so each record owns exactly its own calls —
            # never inferred from max_num_seqs.
            if native.get("native_codebook") is not None:
                native["native_codebook"].nc_path_calls_clear()
            current = {
                "scheduler_rows": int(scheduler_output.total_num_scheduled_tokens),
                "scheduler_reqs": len(scheduler_output.num_scheduled_tokens),
                "spec_tokens": sum(len(tokens) for tokens in
                                   scheduler_output.scheduled_spec_decode_tokens.values()),
            }
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = original["execute_model"](
                scheduler_output, *call_args, **call_kwargs
            )
            end.record()
            current["_start_event"] = start
            current["_end_event"] = end
            if native.get("native_codebook") is not None:
                current["nc_path_calls"] = (
                    native["native_codebook"].nc_path_call_counts() or None)
                native["native_codebook"].nc_path_calls_clear()
            records.append(current)
            current = None
            return result

        for name, wrapper in (
            ("execute_model", execute_wrapper),
            ("gather_batch_req_state", gather_wrapper),
            ("prepare_inputs", prepare_wrapper),
        ):
            setattr(runner, name, types.MethodType(wrapper, runner))
            patched.append(name)

        params_one = SamplingParams(temperature=0.0, max_tokens=1,
                                    ignore_eos=True)
        params_long = SamplingParams(temperature=0.0, max_tokens=args.output_len,
                                     ignore_eos=True)
        # Compile/capture and warm the two exact output shapes outside timing.
        llm.generate(prompt_list, params_one, use_tqdm=False)
        torch.cuda.synchronize()
        llm.generate(prompt_list, params_long, use_tqdm=False)
        torch.cuda.synchronize()

        samples_one, samples_long = [], []
        for run_idx in range(args.runs):
            arms = [("one", params_one), ("long", params_long)]
            if run_idx % 2:
                arms.reverse()
            sample = {}
            for name, params in arms:
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = llm.generate(prompt_list, params, use_tqdm=False)
                torch.cuda.synchronize()
                sample[name] = {
                    "wall_s": time.perf_counter() - start,
                    "output_tokens": sum(len(req.outputs[0].token_ids)
                                          for req in outputs),
                }
            samples_one.append(sample["one"])
            samples_long.append(sample["long"])
            print(f"run {run_idx + 1}: T1={sample['one']['wall_s']:.3f}s "
                  f"T{args.output_len}={sample['long']['wall_s']:.3f}s", flush=True)

        # One extra unprofiled replay for scheduler/phase metadata. CUDA graph
        # replay still calls execute_model, so these counts are per iteration.
        trace_enabled = True
        llm.generate(prompt_list, params_long, use_tqdm=False)
        torch.cuda.synchronize()
        trace_enabled = False
        for row in records:
            row["forward_event_ms"] = row["_start_event"].elapsed_time(
                row["_end_event"]
            )
            del row["_start_event"], row["_end_event"]

        profile_result = {}
        if args.profile:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                llm.generate(prompt_list, params_long, use_tqdm=False)
                torch.cuda.synchronize()
            events = [event for event in prof.key_averages()
                      if event.device_time_total > 0]
            buckets, calls = {}, {}
            for event in events:
                name = event.key.lower()
                if "_nc_expand_kernel" in name:
                    bucket = "nc_expand"
                elif any(tag in name for tag in ("_nc_group_kernel", "_nc_gemv_kernel",
                                                 "_nc_reduce_kernel")):
                    bucket = "nc_gemv"
                elif "_nc_fused_decode_gemm_kernel" in name:
                    bucket = "nc_fused_gemm"
                elif any(tag in name for tag in ("cublas", "cutlass", "gemm", "matmul")):
                    bucket = "gemm"
                elif any(tag in name for tag in ("attention", "gdn", "mamba", "flash")):
                    bucket = "attention"
                else:
                    bucket = "other"
                buckets[bucket] = buckets.get(bucket, 0.0) + event.device_time_total / 1e3
                calls[bucket] = calls.get(bucket, 0) + event.count
            profile_result = {"kernel_cumulative_ms":
                              sum(event.device_time_total for event in events) / 1e3,
                              "buckets_ms": buckets, "calls": calls}

        t1 = statistics.median(item["wall_s"] for item in samples_one)
        tlong = statistics.median(item["wall_s"] for item in samples_long)
        tpot = (tlong - t1) / (args.output_len - 1)

        phase_groups = {
            "pure_prefill": [item for item in records
                             if item.get("prefill_rows", 0) > 0
                             and item.get("decode_rows", 0) == 0],
            "pure_decode": [item for item in records
                            if item.get("decode_rows", 0) > 0
                            and item.get("prefill_rows", 0) == 0],
            "mixed": [item for item in records
                      if item.get("decode_rows", 0) > 0
                      and item.get("prefill_rows", 0) > 0],
        }

        def summarize(rows):
            if not rows:
                return {"iterations": 0}
            return {
                "iterations": len(rows),
                "forward_ms_mean": statistics.mean(row["forward_event_ms"]
                                                     for row in rows),
                "forward_ms_median": statistics.median(row["forward_event_ms"]
                                                         for row in rows),
                "actual_rows_mean": statistics.mean(row.get("actual_rows", 0)
                                                      for row in rows),
                "padded_rows_mean": statistics.mean(row.get("padded_rows", 0)
                                                      for row in rows),
                "decode_rows_mean": statistics.mean(row.get("decode_rows", 0)
                                                      for row in rows),
                "prefill_rows_mean": statistics.mean(row.get("prefill_rows", 0)
                                                       for row in rows),
            }

        result = {
            "arm": args.arm,
            "model": args.model,
            "gpu": props.name,
            "gpu_physical_id": args.gpu,
            "python": sys.executable,
            "torch": torch.__version__,
            "vllm": vllm.__file__,
            "native_codebook": ({"path": native["native_codebook"].__file__,
                                 "sha256": sha256(native["native_codebook"].__file__)}
                                if native else None),
            "native_codebook_triton": ({"path": native["native_codebook_triton"].__file__,
                                        "sha256": sha256(native["native_codebook_triton"].__file__)}
                                       if native else None),
            "workload": {"prompts": args.prompts, "input_len": args.input_len,
                         "output_len": args.output_len,
                         "max_num_seqs": args.max_num_seqs,
                         "max_model_len": args.max_model_len, "dtype": "bfloat16",
                         "tp": 1, "cuda_graph": True, "prefix_caching": False},
            "prompt_lens": {"min": min(prompt_lens), "max": max(prompt_lens),
                            "total": sum(prompt_lens)},
            "timing": {
                "T1_samples_s": [item["wall_s"] for item in samples_one],
                "Tlong_samples_s": [item["wall_s"] for item in samples_long],
                "T1_median_s": t1,
                "Tlong_median_s": tlong,
                "TPOT_ms_per_output_token": 1000 * tpot,
                "aggregate_output_tok_s": args.prompts * args.output_len / tlong,
                "delta_wall_ms_per_output_token":
                    1000 * (tlong - t1) / (args.prompts * (args.output_len - 1)),
            },
            "phase_forward_trace": {
                name: summarize(rows) for name, rows in phase_groups.items()
            },
            "nc_path_by_batch": (
                native["native_codebook"].nc_path_by_batch()
                if native.get("native_codebook") else None
            ),
            "iterations": records,
            "profile": profile_result,
        }
        Path(args.json_out).write_text(json.dumps(result, indent=2))
        print(f"TTFT={1000*t1:.2f}ms TPOT={1000*tpot:.2f}ms "
              f"aggregate_out_tok/s={args.prompts * args.output_len / tlong:.2f}")
        print("phase forward trace:", json.dumps(result["phase_forward_trace"], indent=2))
    finally:
        trace_enabled = False
        for name in reversed(patched):
            setattr(runner, name, original[name])
        executor = getattr(llm.llm_engine, "model_executor", None)
        shutdown = getattr(executor, "shutdown", None)
        if shutdown is not None:
            shutdown()
        del llm
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    # Set the visible physical device before importing torch or initializing CUDA.
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, str(args.gpu)):
        raise RuntimeError("CUDA_VISIBLE_DEVICES conflicts with --gpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.arm == "native" and not args.source_dir:
        raise RuntimeError("--source-dir is required for native arm")
    run(args)


if __name__ == "__main__":
    main()
