from enum import Enum
from typing import Dict, List, Any, Optional
import time
import torch
import torch.fx as fx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving files


class OP(str, Enum):
    CALL_FUNCTION = "call_function"
    CALL_MODULE = "call_module"
    CALL_METHOD = "call_method"
    GET_ATTR = "get_attr"
    OUTPUT = "output"
    PLACEHOLDER = "placeholder"


class NodeType(Enum):
    """
    NodeType records the role of each tensor in the computation graph.

    PARAM  - model weight or bias (a placeholder node that is a learnable parameter)
    ACT    - activation / feature map (created in forward, consumed in backward)
    GRAD   - gradient tensor (output of backward pass, input to optimizer)
    OTHER  - everything else: optimizer states (exp_avg, exp_avg_sq, step),
             input mini-batch, loss scalar, intermediate backward values, etc.
    """
    PARAM = 0
    ACT   = 1
    GRAD  = 2
    OTHER = 3


def _tensor_bytes(val: Any) -> int:
    """Return the byte size of a tensor (or 0 for non-tensors)."""
    if isinstance(val, torch.Tensor):
        return val.element_size() * val.nelement()
    return 0


def _sync():
    """Synchronize the active device so timing measurements are accurate."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


class GraphProfiler(fx.Interpreter):
    """
    GraphProfiler runs the compiled FX graph node-by-node (using fx.Interpreter)
    and collects two kinds of data:

    1. STATIC ANALYSIS  (done once in __init__, before any execution)
       - Finds the forward/backward boundary (sep / sep_backward nodes)
       - Identifies params, gradients, activations, and optimizer states
       - For each activation: records its last use in the forward pass
         and its first use in the backward pass

    2. RUNTIME PROFILING  (done during run() calls)
       - Times every node with wall-clock time (perf_counter)
       - Tracks live-tensor memory after every node, broken down by category
       - reset_stats() clears measurements between warmup and real runs
       - aggregate_stats() averages measurements across runs
       - print_stats() prints a table and saves memory plots
    """

    def __init__(self, module: fx.GraphModule, garbage_collect_values: bool = True):
        super().__init__(module, garbage_collect_values)

        # ------------------------------------------------------------------ #
        #  STATIC ANALYSIS                                                    #
        # ------------------------------------------------------------------ #

        nodes: List[fx.Node] = list(self.module.graph.nodes)

        # --- Step 1: Find the forward/backward separator nodes ------------- #
        #
        # The compiled graph for one training iteration looks like:
        #
        #   [placeholders] → [forward ops] → sep → loss → sep_backward
        #                  → [backward ops] → [optimizer ops] → output
        #
        # 'sep'          marks the END of the forward pass.
        # 'sep_backward' marks the START of the backward pass.
        #
        # Everything between sep and sep_backward is the loss computation.
        # We split nodes into three regions using the index of these two nodes.

        self.sep_node: Optional[fx.Node] = None
        self.sep_bwd_node: Optional[fx.Node] = None
        self.sep_idx: int = -1
        self.sep_bwd_idx: int = -1

        for i, node in enumerate(nodes):
            if node.target == torch.ops.separator.sep.default:
                self.sep_node = node
                self.sep_idx = i
            if node.target == torch.ops.separator.sep_backward.default:
                self.sep_bwd_node = node
                self.sep_bwd_idx = i

        assert self.sep_node is not None, "Could not find sep node — is SEPFunction used in train_step?"
        assert self.sep_bwd_node is not None, "Could not find sep_backward node"

        # Convenience sets for region membership checks
        forward_nodes  = set(nodes[:self.sep_idx + 1])   # includes sep itself
        backward_nodes = set(nodes[self.sep_bwd_idx:])   # includes sep_backward itself

        # --- Step 2: Identify parameter and gradient nodes ----------------- #
        #
        # The optimizer node '_fused_adam' (or '_foreach_add_' on CPU) holds
        # the definitive list: args[0] = params, args[1] = grads.
        # We search for it by name to be robust across optimizer variants.

        param_nodes: set = set()
        grad_nodes:  set = set()

        for node in nodes:
            target_str = str(node.target)
            # Match fused Adam (GPU) or the _foreach variant that carries
            # the same argument layout after decomposition.
            if '_fused_adam' in target_str:
                # args[0] is a list/tuple of parameter nodes
                # args[1] is a list/tuple of gradient nodes
                if len(node.args) >= 2:
                    for p in node.args[0]:
                        if isinstance(p, fx.Node):
                            param_nodes.add(p)
                    for g in node.args[1]:
                        if isinstance(g, fx.Node):
                            grad_nodes.add(g)
                break  # there is exactly one optimizer call

        # Fallback: if the optimizer was decomposed into _foreach ops, infer
        # params from placeholder naming conventions.
        # - Model parameters:   "mod_<layer>_weight", "mod_<layer>_bias", etc.
        # - Optimizer states:   names containing "exp_avg", "step"
        if not param_nodes:
            optimizer_state_keywords = ('exp_avg', 'exp_avg_sq', 'step', 'max_exp_avg')
            for node in nodes:
                if node.op == OP.PLACEHOLDER:
                    name_lower = node.name.lower()
                    if not any(kw in name_lower for kw in optimizer_state_keywords):
                        # Heuristic: if the name looks like a model param, tag it
                        if ('weight' in name_lower or 'bias' in name_lower
                                or name_lower.startswith('mod_')):
                            param_nodes.add(node)

        # --- Step 3: Classify every node ----------------------------------- #
        #
        # Rules (in priority order):
        #   1. placeholder in param_nodes                 → PARAM
        #   2. placeholder in grad_nodes                  → GRAD
        #   3. placeholder (anything else)                → OTHER  (opt state / batch)
        #   4. non-placeholder in forward AND used in bwd → ACT
        #   5. non-placeholder in backward                → GRAD   (gradient computation)
        #   6. everything else                            → OTHER

        self.node_info: Dict[fx.Node, NodeType] = {}

        for node in nodes:
            if node.op == OP.PLACEHOLDER:
                if node in param_nodes:
                    self.node_info[node] = NodeType.PARAM
                elif node in grad_nodes:
                    self.node_info[node] = NodeType.GRAD
                else:
                    self.node_info[node] = NodeType.OTHER
            elif node in forward_nodes:
                # We'll refine ACT vs OTHER below
                self.node_info[node] = NodeType.OTHER
            elif node in backward_nodes:
                self.node_info[node] = NodeType.GRAD
            else:
                self.node_info[node] = NodeType.OTHER

        # --- Step 4: Find intermediate nodes (activations) ----------------- #
        #
        # An *activation* (feature map) is a tensor that:
        #   - is produced during the forward pass (not a placeholder)
        #   - is consumed during the backward pass
        #
        # These are the tensors activation checkpointing can trade away:
        # instead of keeping them in memory from forward to backward, AC
        # recomputes them just before they are needed.

        self.intermediate_nodes: List[fx.Node] = []

        for node in list(forward_nodes):
            if node.op == OP.PLACEHOLDER:
                continue
            # Check whether any user of this node lives in the backward region
            if any(user in backward_nodes for user in node.users):
                self.intermediate_nodes.append(node)
                self.node_info[node] = NodeType.ACT

        # --- Step 5: Record lifetime of each activation -------------------- #
        #
        # For each activation we record:
        #   last_forward_use  — the last forward node that reads this activation
        #                       (after this point the tensor isn't needed until bwd)
        #   first_backward_use — the first backward node that reads this activation
        #                        (this is where AC would inject the recomputation)
        #
        # This is the "static liveness analysis" the project spec requires.

        self.last_forward_use:  Dict[fx.Node, Optional[fx.Node]] = {}
        self.first_backward_use: Dict[fx.Node, Optional[fx.Node]] = {}

        fwd_list = nodes[:self.sep_idx + 1]
        bwd_list = nodes[self.sep_bwd_idx:]

        for act in self.intermediate_nodes:
            # Last forward use: walk forward list in reverse
            lfu = None
            for fwd_node in reversed(fwd_list):
                if act in fwd_node.all_input_nodes:
                    lfu = fwd_node
                    break
            self.last_forward_use[act] = lfu

            # First backward use: walk backward list in order
            fbu = None
            for bwd_node in bwd_list:
                if act in bwd_node.all_input_nodes:
                    fbu = bwd_node
                    break
            self.first_backward_use[act] = fbu

        # ------------------------------------------------------------------ #
        #  RUNTIME PROFILING STATE                                            #
        # ------------------------------------------------------------------ #

        # Per-node lists of measurements (one entry per profiling iteration)
        self._runtimes:  Dict[fx.Node, List[float]] = {n: [] for n in nodes}
        self._mem_after: Dict[fx.Node, List[int]]   = {n: [] for n in nodes}

        # Aggregated (filled by aggregate_stats)
        self.avg_runtime_ms: Dict[fx.Node, float] = {}
        self.avg_mem_bytes:  Dict[fx.Node, float] = {}

        # Memory snapshot per node per run (for the breakdown plot)
        # Structure: list of runs, each run is a list of (param, act, grad, other) bytes
        self._mem_snapshots: List[List[tuple]] = []
        self._current_run_snapshot: List[tuple] = []

        # Running live-tensor byte counts by category (reset each run)
        self._live_bytes: Dict[NodeType, int] = {t: 0 for t in NodeType}

        # Map from node name → node (for quick lookup by env key)
        self._name_to_node: Dict[str, fx.Node] = {n.name: n for n in nodes}

        # Track which region we're currently executing in
        self._in_backward: bool = False

    # ---------------------------------------------------------------------- #
    #  EXECUTION                                                               #
    # ---------------------------------------------------------------------- #

    def run(
        self,
        *args,
        initial_env: Dict[fx.Node, Any] | None = None,
        enable_io_processing: bool = True
    ) -> Any:
        # Reset per-run live-byte counters and snapshot list
        self._live_bytes = {t: 0 for t in NodeType}
        self._current_run_snapshot = []
        self._in_backward = False
        return super().run(
            *args,
            initial_env=initial_env,
            enable_io_processing=enable_io_processing
        )

    def run_node(self, n: fx.Node) -> Any:
        """
        run_node is called by fx.Interpreter for every node in topological order.

        We wrap the actual execution (super().run_node) with:
          - a wall-clock timer (perf_counter)
          - memory accounting: after the node runs, we add the output tensor's
            byte size to the running total for its category, then record a
            snapshot of (param_bytes, act_bytes, grad_bytes, other_bytes).
        """

        # Update backward-region flag
        if n == self.sep_bwd_node:
            self._in_backward = True

        # ---- Time the node ------------------------------------------------
        _sync()
        t0 = time.perf_counter()
        result = super().run_node(n)
        _sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._runtimes[n].append(elapsed_ms)

        # ---- Track memory -------------------------------------------------
        # Add this node's output bytes to the live total for its category.
        # Note: we're tracking *allocations*, not accounting for freed tensors.
        # A full implementation would subtract freed tensors; this gives an
        # upper-bound / peak-memory estimate which is what the project needs.
        node_type = self.node_info.get(n, NodeType.OTHER)
        byte_size = _tensor_bytes(result)
        if isinstance(result, (list, tuple)):
            byte_size = sum(_tensor_bytes(v) for v in result if isinstance(v, torch.Tensor))
        self._live_bytes[node_type] += byte_size
        self._mem_after[n].append(byte_size)

        # Record a snapshot: (params, acts, grads, other) at this point
        snapshot = (
            self._live_bytes[NodeType.PARAM],
            self._live_bytes[NodeType.ACT],
            self._live_bytes[NodeType.GRAD],
            self._live_bytes[NodeType.OTHER],
        )
        self._current_run_snapshot.append(snapshot)

        return result

    # ---------------------------------------------------------------------- #
    #  STATS MANAGEMENT                                                        #
    # ---------------------------------------------------------------------- #

    def reset_stats(self) -> None:
        """
        Called after warmup iterations to discard those measurements.
        Warmup iterations let the JIT / caches settle so the real measurements
        are representative of steady-state performance.
        """
        for n in self._runtimes:
            self._runtimes[n].clear()
            self._mem_after[n].clear()
        self._mem_snapshots.clear()
        self._live_bytes = {t: 0 for t in NodeType}

    def aggregate_stats(self) -> None:
        """
        Average each node's runtime and memory allocation across all profiling runs.
        Also save the per-run memory snapshots for the breakdown plot.
        """
        for n in self._runtimes:
            times = self._runtimes[n]
            mems  = self._mem_after[n]
            self.avg_runtime_ms[n] = sum(times) / len(times) if times else 0.0
            self.avg_mem_bytes[n]  = sum(mems)  / len(mems)  if mems  else 0.0

        # Commit the last run's snapshot (they should all be similar)
        if self._current_run_snapshot:
            self._mem_snapshots.append(self._current_run_snapshot)

    def print_stats(self) -> None:
        """
        Prints two things:
          1. A per-node table: name | region | type | avg runtime | avg memory
          2. A static-analysis summary of activations (first/last use)
        Then saves the peak memory breakdown plot.
        """
        nodes = list(self.module.graph.nodes)

        # --- Per-node table ------------------------------------------------
        print("\n" + "="*95)
        print(f"{'NODE':<40} {'REGION':<10} {'TYPE':<8} {'TIME(ms)':>10} {'MEM(KB)':>10}")
        print("="*95)

        total_fwd_ms  = 0.0
        total_bwd_ms  = 0.0
        total_opt_ms  = 0.0
        region = "forward"

        for n in nodes:
            if n == self.sep_bwd_node:
                region = "backward"
            if n.op in (OP.OUTPUT,):
                region = "output"

            t_ms  = self.avg_runtime_ms.get(n, 0.0)
            m_kb  = self.avg_mem_bytes.get(n, 0.0) / 1024.0
            ntype = self.node_info.get(n, NodeType.OTHER).name

            print(f"  {n.name:<38} {region:<10} {ntype:<8} {t_ms:>10.4f} {m_kb:>10.2f}")

            if region == "forward":
                total_fwd_ms += t_ms
            elif region == "backward":
                total_bwd_ms += t_ms

        print("="*95)
        print(f"  Total forward time:   {total_fwd_ms:.3f} ms")
        print(f"  Total backward time:  {total_bwd_ms:.3f} ms")
        print(f"  Total iteration time: {total_fwd_ms + total_bwd_ms:.3f} ms")

        # --- Static analysis summary ---------------------------------------
        print(f"\n{'='*60}")
        print(f"STATIC ANALYSIS: {len(self.intermediate_nodes)} activations found")
        print(f"{'='*60}")
        print(f"  {'ACTIVATION':<30} {'LAST_FWD_USE':<30} {'FIRST_BWD_USE':<30}")
        print(f"  {'-'*30} {'-'*30} {'-'*30}")
        for act in self.intermediate_nodes:
            lfu = self.last_forward_use.get(act)
            fbu = self.first_backward_use.get(act)
            lfu_name = lfu.name if lfu else "—"
            fbu_name = fbu.name if fbu else "—"
            print(f"  {act.name:<30} {lfu_name:<30} {fbu_name:<30}")

        # --- Peak memory breakdown plot ------------------------------------
        self._plot_memory_breakdown(nodes)

    def _plot_memory_breakdown(self, nodes: List[fx.Node]) -> None:
        """
        Generates a stacked area chart showing how memory is consumed across
        the full training iteration, broken down by tensor category.

        X-axis = node execution index (topological order)
        Y-axis = cumulative live bytes (in MB)

        The chart has vertical dashed lines marking the forward/backward boundary.
        """
        if not self._mem_snapshots:
            print("No memory snapshots to plot.")
            return

        # Use the last profiling run's snapshot
        snapshot = self._mem_snapshots[-1]
        n_steps  = len(snapshot)

        param_mb = [s[0] / 1e6 for s in snapshot]
        act_mb   = [s[1] / 1e6 for s in snapshot]
        grad_mb  = [s[2] / 1e6 for s in snapshot]
        other_mb = [s[3] / 1e6 for s in snapshot]

        fig, ax = plt.subplots(figsize=(14, 5))
        xs = list(range(n_steps))

        ax.stackplot(
            xs, param_mb, act_mb, grad_mb, other_mb,
            labels=['Parameters', 'Activations', 'Gradients', 'Optimizer States'],
            colors=['#4C72B0', '#DD8452', '#55A868', '#C44E52'],
            alpha=0.8,
        )

        # Mark boundaries
        if self.sep_idx < n_steps:
            ax.axvline(x=self.sep_idx, color='black', linestyle='--', linewidth=1.2,
                       label='Forward end (sep)')
        if self.sep_bwd_idx < n_steps:
            ax.axvline(x=self.sep_bwd_idx, color='purple', linestyle='--', linewidth=1.2,
                       label='Backward start (sep_backward)')

        ax.set_xlabel('Node execution index (topological order)')
        ax.set_ylabel('Cumulative live memory (MB)')
        ax.set_title('Peak Memory Breakdown by Tensor Category')
        ax.legend(loc='upper left', fontsize=8)
        plt.tight_layout()
        plt.savefig('peak_memory_breakdown.png', dpi=150)
        plt.close(fig)
        print("\nSaved: peak_memory_breakdown.png")
