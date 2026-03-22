"""
run_experiment.py — Generates deliverables 4(a) and 4(b) for CS265 Phase 1.

Deliverable 4(a): Computation and memory profiling statistics + static analysis
  → Runs the profiler on Resnet152 and BERT, prints stats tables.

Deliverable 4(b): Peak memory consumption vs mini-batch size bar graph (w/o AC)
  → Sweeps batch sizes for each model, plots the results.

Usage:
    python run_experiment.py
    python run_experiment.py --models Resnet152 BERT
    python run_experiment.py --batch-sizes 1 2 4 8
"""

import argparse
import gc
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from benchmarks import Experiment, model_batch_sizes
from graph_tracer import compile


# ------------------------------------------------------------------ #
#  Deliverable 4(a) — Profiling statistics                            #
# ------------------------------------------------------------------ #

def run_profiling(model_name: str, batch_size: int) -> None:
    """
    Trace and profile one model.

    This calls compile() which:
      1. Traces train_step with FakeTensors → builds the FX graph
      2. Calls graph_transformation() on that graph → runs the profiler
      3. Returns a compiled callable backed by the (unmodified) graph

    After this call you will see:
      - A printed tabular summary of the FX graph
      - The per-node stats table from GraphProfiler.print_stats()
      - A saved PNG file: peak_memory_breakdown_<model>.png
    """
    print(f"\n{'#'*70}")
    print(f"#  PROFILING: {model_name}  (batch size = {batch_size})")
    print(f"{'#'*70}\n")

    exp = Experiment(model_name, batch_size)
    exp.init_opt_states()

    # Wrap graph_transformation to save the plot with a model-specific name
    original_transform = exp.graph_transformation
    import torch.fx as fx
    from typing import Any

    def named_transform(gm: fx.GraphModule, args: Any) -> fx.GraphModule:
        result = original_transform(gm, args)
        # Rename the output plot to include the model name
        import os
        src = "peak_memory_breakdown.png"
        dst = f"peak_memory_breakdown_{model_name}.png"
        if os.path.exists(src):
            os.rename(src, dst)
            print(f"Renamed plot → {dst}")
        return result

    compiled_fn = compile(exp.train_step, named_transform)
    compiled_fn(exp.model, exp.optimizer, exp.example_inputs)


# ------------------------------------------------------------------ #
#  Deliverable 4(b) — Peak memory vs batch size                       #
# ------------------------------------------------------------------ #

def measure_peak_memory(model_name: str, batch_size: int) -> float:
    """
    Run one profiling pass and return peak live-tensor memory in MB.

    'Peak memory' here = the maximum total live bytes across all node
    execution snapshots in a single training iteration.

    This is *without* activation checkpointing, which is the baseline
    required for deliverable 4(b).
    """
    from graph_prof import GraphProfiler

    peak_mb = 0.0
    try:
        exp = Experiment(model_name, batch_size)
        exp.init_opt_states()

        # We need to intercept the graph inside graph_transformation
        # to get a handle on the GraphProfiler after it has been run.
        captured = {}

        import torch.fx as fx
        from typing import Any

        def capturing_transform(gm: fx.GraphModule, args: Any) -> fx.GraphModule:
            profiler = GraphProfiler(gm)
            with torch.no_grad():
                for _ in range(2):  # warmup
                    profiler.run(*args)
                profiler.reset_stats()
                profiler.run(*args)  # one measurement pass
            profiler.aggregate_stats()
            captured['profiler'] = profiler
            return gm

        compiled_fn = compile(exp.train_step, capturing_transform)
        compiled_fn(exp.model, exp.optimizer, exp.example_inputs)

        profiler = captured.get('profiler')
        if profiler and profiler._mem_snapshots:
            snap = profiler._mem_snapshots[-1]
            peak_bytes = max(sum(s) for s in snap)
            peak_mb = peak_bytes / 1e6

    except Exception as e:
        print(f"  [WARN] {model_name} batch={batch_size} failed: {e}")
        peak_mb = float('nan')
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return peak_mb


def plot_peak_memory_vs_batchsize(
    results: Dict[str, Dict[int, float]],
    batch_sizes: List[int],
    output_file: str = "peak_memory_vs_batchsize.png",
) -> None:
    """
    Bar chart: peak memory (MB) on Y-axis vs mini-batch size on X-axis.
    One group of bars per model, one bar per batch size.

    This is deliverable 4(b) — the same plot will later be extended to
    show w/ and w/o activation checkpointing side by side.
    """
    n_models = len(results)
    n_batches = len(batch_sizes)
    bar_width = 0.8 / n_models
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']

    fig, ax = plt.subplots(figsize=(max(10, n_batches * 2), 6))

    for i, (model_name, mem_by_bs) in enumerate(results.items()):
        xs = [j + i * bar_width for j in range(n_batches)]
        ys = [mem_by_bs.get(bs, 0.0) for bs in batch_sizes]
        ax.bar(xs, ys, width=bar_width, label=model_name,
               color=colors[i % len(colors)], alpha=0.85)

    tick_positions = [j + bar_width * (n_models - 1) / 2 for j in range(n_batches)]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(bs) for bs in batch_sizes])
    ax.set_xlabel("Mini-batch size")
    ax.set_ylabel("Peak memory (MB)")
    ax.set_title("Peak Memory Consumption vs Mini-Batch Size (w/o Activation Checkpointing)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {output_file}")


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+",
        default=["Resnet152", "BERT"],
        help="Models to profile for 4(a)"
    )
    parser.add_argument(
        "--batch-sizes", nargs="+", type=int,
        default=[1, 2, 4, 8],
        help="Batch sizes to sweep for 4(b) — keep small on Mac (no GPU)"
    )
    parser.add_argument(
        "--skip-4a", action="store_true",
        help="Skip profiling stats (4a) and only run the batch-size sweep (4b)"
    )
    args = parser.parse_args()

    # ---- Deliverable 4(a) ------------------------------------------------ #
    if not args.skip_4a:
        print("\n" + "="*70)
        print("DELIVERABLE 4(a): Per-node profiling stats + static analysis")
        print("="*70)
        for model_name in args.models:
            default_bs = model_batch_sizes.get(model_name, 4)
            run_profiling(model_name, default_bs)

    # ---- Deliverable 4(b) ------------------------------------------------ #
    print("\n" + "="*70)
    print("DELIVERABLE 4(b): Peak memory vs mini-batch size sweep")
    print("="*70)

    results: Dict[str, Dict[int, float]] = {}

    for model_name in args.models:
        results[model_name] = {}
        for bs in args.batch_sizes:
            print(f"  Measuring {model_name}, batch_size={bs} ...")
            peak = measure_peak_memory(model_name, bs)
            results[model_name][bs] = peak
            print(f"    → peak memory: {peak:.2f} MB")

    plot_peak_memory_vs_batchsize(results, args.batch_sizes)

    # Also print a summary table
    print("\nSummary (peak memory in MB):")
    header = f"{'Model':<15}" + "".join(f"  bs={bs:>3}" for bs in args.batch_sizes)
    print(header)
    print("-" * len(header))
    for model_name, mem_by_bs in results.items():
        row = f"{model_name:<15}" + "".join(
            f"  {mem_by_bs.get(bs, float('nan')):>7.1f}" for bs in args.batch_sizes
        )
        print(row)
