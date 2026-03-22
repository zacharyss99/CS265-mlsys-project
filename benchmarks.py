"""
benchmarks.py — Experiment harness for CS265 Phase 1

Supports: Transformer, Resnet18, Resnet50, Resnet152, BERT
Runs on: CUDA (cluster) or CPU/MPS (Mac) — auto-detected

Usage:
    python benchmarks.py                    # runs Resnet18 by default
    python benchmarks.py --model Resnet152  # run a specific model
    python benchmarks.py --model BERT
"""

import argparse
import importlib
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.fx as fx
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
)
from torchvision.models import resnet18, resnet50, resnet152  # added resnet152

# HuggingFace BERT — install with: pip install transformers
try:
    from transformers import BertConfig, BertForSequenceClassification
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("WARNING: transformers not installed. BERT model unavailable. Run: pip install transformers")

from graph_prof import GraphProfiler
from graph_tracer import SEPFunction, compile


# ------------------------------------------------------------------ #
#  Device detection — works on CUDA cluster and Mac (MPS / CPU)       #
# ------------------------------------------------------------------ #

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


# ------------------------------------------------------------------ #
#  Model registry                                                      #
# ------------------------------------------------------------------ #

model_names: List[str] = [
    "Transformer",
    "Resnet18",
    "Resnet50",
    "Resnet152",   # added
    "BERT",        # added
]

model_batch_sizes: Dict[str, int] = {
    "Transformer": 4,
    "Resnet18":    16,
    "Resnet50":    4,
    "Resnet152":   4,   # same as Resnet50 — large model
    "BERT":        4,
}


# ------------------------------------------------------------------ #
#  Experiment class                                                    #
# ------------------------------------------------------------------ #

class Experiment:
    """
    Encapsulates a single model + optimizer + example inputs.

    Call compile(exp.train_step, exp.graph_transformation) to trace the
    training iteration into an FX graph, profile it, and run it.
    """

    def __init__(self, model_name: str, batch_size: int):
        assert model_name in model_names, \
            f"Unknown model '{model_name}'. Choose from: {model_names}"

        dev = get_device()
        self.model_name = model_name
        self.batch_size = batch_size
        print(f"[Experiment] model={model_name}, batch_size={batch_size}, device={dev}")

        # Adam with fused/capturable only works on CUDA; use SGD on CPU/MPS
        use_cuda = (dev.type == "cuda")

        def _make_optimizer(params, lr):
            if use_cuda:
                return optim.Adam(params, lr=lr, fused=True, capturable=True)
            else:
                return optim.SGD(params, lr=lr)

        # ---- Transformer ------------------------------------------------- #
        if self.model_name == "Transformer":
            vocab_size = 2048
            bsz, seq_len = self.batch_size, 256
            with torch.device(dev):
                model_args = ModelArgs(
                    n_layers=8,
                    n_heads=4,
                    vocab_size=vocab_size,
                    max_seq_len=seq_len,
                    dropout_p=0.1,
                )
                self.model = Transformer(model_args)
            src = torch.randint(0, vocab_size, (bsz, seq_len), device=dev)
            tgt = torch.randint(0, vocab_size, (bsz, seq_len), device=dev)
            self.example_inputs = (src, tgt)

            def transformer_train_step(model, opt, example_inputs):
                loss = self.loss_fn(model(example_inputs[0]), example_inputs[1])
                loss = SEPFunction.apply(loss)
                loss.backward()
                opt.step()
                opt.zero_grad()

            self.train_step = transformer_train_step
            self.optimizer = _make_optimizer(self.model.parameters(), lr=1e-2)

        # ---- ResNets (18, 50, 152) --------------------------------------- #
        elif self.model_name in ("Resnet18", "Resnet50", "Resnet152"):
            inp = torch.randn(self.batch_size, 3, 224, 224, device=dev)
            num_classes = 10
            target = torch.randint(0, num_classes, (self.batch_size,), device=dev)
            self.example_inputs = (inp, target)

            with torch.device(dev):
                if self.model_name == "Resnet18":
                    self.model = resnet18(num_classes=num_classes)
                elif self.model_name == "Resnet50":
                    self.model = resnet50(num_classes=num_classes)
                else:
                    self.model = resnet152(num_classes=num_classes)

            def resnet_train_step(model, opt, example_inputs):
                loss = self.loss_fn(model(example_inputs[0]), example_inputs[1])
                loss = SEPFunction.apply(loss)
                loss.backward()
                opt.step()
                opt.zero_grad()

            self.train_step = resnet_train_step
            self.optimizer = _make_optimizer(self.model.parameters(), lr=1e-2)

        # ---- BERT --------------------------------------------------------- #
        elif self.model_name == "BERT":
            assert HF_AVAILABLE, "Install transformers: pip install transformers"
            seq_len = 128
            num_labels = 10

            # Use a smaller BERT config to keep memory manageable on Mac
            # Full BERT-base has 12 layers and 768 hidden dim; we use 6 layers here
            config = BertConfig(
                num_hidden_layers=6,
                num_attention_heads=8,
                hidden_size=512,
                intermediate_size=2048,
                num_labels=num_labels,
                max_position_embeddings=seq_len,
            )
            # BertForSequenceClassification = BERT encoder + linear classification head
            # This gives us a scalar loss directly, which is what we need
            self.model = BertForSequenceClassification(config).to(dev)

            input_ids      = torch.randint(0, config.vocab_size, (self.batch_size, seq_len), device=dev)
            attention_mask = torch.ones(self.batch_size, seq_len, dtype=torch.long, device=dev)
            labels         = torch.randint(0, num_labels, (self.batch_size,), device=dev)
            self.example_inputs = (input_ids, attention_mask, labels)

            def bert_train_step(model, opt, example_inputs):
                input_ids, attention_mask, labels = example_inputs
                # HuggingFace models return a ModelOutput; .loss is cross-entropy
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = SEPFunction.apply(outputs.loss)
                loss.backward()
                opt.step()
                opt.zero_grad()

            self.train_step = bert_train_step
            self.optimizer = _make_optimizer(self.model.parameters(), lr=1e-4)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def loss_fn(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
        )

    def init_opt_states(self) -> None:
        """
        Run one fake optimizer step so Adam's internal state (exp_avg, exp_avg_sq, step)
        is initialized. Without this, those tensors don't exist yet and the compiler
        can't trace them as inputs to the graph.
        """
        for param in self.model.parameters():
            if param.requires_grad:
                param.grad = torch.rand_like(param)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def graph_transformation(self, gm: fx.GraphModule, args: Any) -> fx.GraphModule:
        """
        Passed to compile(). Called once on the first iteration with the traced
        FX graph. We use it to run the profiler.

        Workflow:
          1. Warmup: 2 iterations to let caches/JIT settle (stats discarded)
          2. Profile: 3 iterations whose measurements are averaged
          3. Print stats and save plots
        """
        print(gm.graph.print_tabular())
        warm_up_iters, profile_iters = 2, 3
        graph_profiler = GraphProfiler(gm)

        with torch.no_grad():
            for _ in range(warm_up_iters):
                graph_profiler.run(*args)
            graph_profiler.reset_stats()
            for _ in range(profile_iters):
                graph_profiler.run(*args)
        graph_profiler.aggregate_stats()
        graph_profiler.print_stats()
        from starter_code import select_nodes_to_recompute, generalized_activation_checkpointing
        nodes_to_recompute = select_nodes_to_recompute(graph_profiler)
        gm = generalized_activation_checkpointing(gm, graph_profiler, nodes_to_recompute)

        return gm

    def get_peak_memory_mb(self) -> float:
        """
        Run one profiling pass and return the peak live-tensor memory in MB.
        Used by run_experiment.py to sweep over batch sizes for deliverable 4(b).
        """
        graph_profiler = GraphProfiler(self.module_)
        flat_inps = self._flat_inps_
        with torch.no_grad():
            for _ in range(2):  # warmup
                graph_profiler.run(*flat_inps)
            graph_profiler.reset_stats()
            graph_profiler.run(*flat_inps)
        graph_profiler.aggregate_stats()
        # Peak = max total live bytes across all node snapshots
        if graph_profiler._mem_snapshots:
            snap = graph_profiler._mem_snapshots[-1]
            peak_bytes = max(sum(s) for s in snap)
            return peak_bytes / 1e6
        return 0.0

    def run(self) -> None:
        """Quick sanity-check run (no profiling)."""
        self.train_step(self.model, self.optimizer, self.example_inputs)
        print("Successful single iteration.")


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Resnet18", choices=model_names)
    args = parser.parse_args()

    model_name = args.model
    exp = Experiment(model_name, model_batch_sizes[model_name])
    exp.init_opt_states()
    compiled_fn = compile(exp.train_step, exp.graph_transformation)
    compiled_fn(exp.model, exp.optimizer, exp.example_inputs)
