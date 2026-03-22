import logging
import os
from functools import wraps
from typing import Any, List, Dict

import torch
import torch.fx as fx
import torch.multiprocessing as mp
import torch.nn as nn
from torch._functorch.partitioners import _extract_graph_with_inputs_outputs
from torch._functorch._aot_autograd.descriptors import SavedForBackwardsAOTOutput
from activation_checkpoint import replace_subsequent_uses_of


def _output_descs(n: int):
    """Create outputs_descs required by _extract_graph_with_inputs_outputs in PyTorch >=2.10."""
    return [SavedForBackwardsAOTOutput(i) for i in range(n)]

from graph_prof import GraphProfiler
from graph_tracer import SEPFunction, compile

# This is the dummy model that is for use in starter code. But we will
# experiment with Resnet and Transformer model.


class DummyModel(nn.Module):
    def __init__(self, layers: int, dim: int):
        super().__init__()
        modules = []
        for _ in range(layers):
            modules.extend([nn.Linear(dim, dim), nn.ReLU()])
        self.mod = nn.Sequential(*modules)

    def forward(self, x):
        return self.mod(x)


# We wrap the loss with a separator function to call a
# dummy function 'SEPFunction', which is the separator function, that will call
# an identity operator at the end of the forward pass. This identity operator
# will get recorded in the computational graph and will inform you where the
# backward pass ends.


# This is the train_step function that takes in a model, optimizer and an input
# mini batch and calls the forward pass, loss function and the optimizer step. A
# computational graph corresponding to a train_step will be captured by the
# compiler.


def train_step(
    model: torch.nn.Module, optim: torch.optim.Optimizer, batch: torch.Tensor
):
    loss =  model(batch).sum()
    loss = SEPFunction.apply(loss) #SEPFunction is a no-op identity function that just passes loss through unchanged.
    #its purpose is to plant a marker node in the FX graph -- separator that tells profiler
    #everything before me is the forward pass, everythign after me is the backward pass
    loss.backward()
    optim.step()
    optim.zero_grad()


#helper function 1: _find_recomp_sources
#given node we want to recompute, find minimal set of nodes
#that mustt already be in memory for the recomputation to run

#HOW? walk backwards through the node's input dependency graph and
#stop at 1. placeholder nodes: model weights, input batch, optimizer states
#2. retaijend intermediate nodes: activations we decided not to 
#recompute. since they're kept, they're available

#keep recursing through everything else (operations that are used in forward but not backward)

#the returned list becomes the inputs argument to _extract_graph_with_inputs_outputs, which then traces the minimal sub-graph
#from those inputs to the target output
#
def _find_recomp_sources(target_node: fx.Node,
                         intermediate_nodes_set: set,
                         recompute_set: set,
                         ) -> List[fx.Node]:
    sources: List[fx.Node] = []
    seen: set = set()

    def dfs(n: fx.Node) -> None:
        if n in seen:
            return
        seen.add(n)

        if n.op == "placeholder":
            # always kept in memory if a placeholder, stop here and record as a source
            sources.append(n)
            return
        if n in intermediate_nodes_set and n not in recompute_set:
            # if intermediate node, the activation is being retained (not recomputed)
            sources.append(n)
            return

        # not a stopping point: keep walking backwards into this node's inputs.
        # this is for all intermediate forward ops (like mm, add)
        # that are not themselves activations with backward users
        for inp in n.all_input_nodes:
            dfs(inp)

    # start recursion from the target node
    dfs(target_node)

    # remove duplicates while preserving order
    return list(dict.fromkeys(sources))
                                
                                
#SECOND HELPER select_nodes_to_recompute
#decides which activations to recompute  using greedy alg in MuTWO paper
# metric is recompute_ratio = avg_mem_bytes / avg_runtime_ms
# higher ratio - more memory freed per millisecond of recompute cost
# sort descending so best (cheapest) memory savings come first 

#LOOP: greedily add nodes to the recompute set until peak memory is under
#mem_budget_fraction * current_peak

#EDGE CASE: if node A depends on node B and B is already in recompute_set,
#recomputing A would silently recompute B again. We skip these to
#keep Phase 1 simple. The check: after _find_recomp_sources, if any returned
#source is in recompute_set, skip this candidate

def select_nodes_to_recompute(
            profiler: GraphProfiler,
            mem_budget_fraction: float = 0.80,
) -> List[fx.Node]:
            #current_peak - memory_freed <= 0.80 * current_peak
            #which simplifies to memory_freed >= 0.20 * current_peak so 20% reduction in peak memory
            #lower the fraction, the more aggressive the checkpointing
            
            #return the list of intermediate nodes to recompute
            

    if not profiler._mem_snapshots:
          return []
    # _mem_snapshots[-1] = list of (param_bytes, act_bytes, grad_bytes, other_bytes)
    snapshot = profiler._mem_snapshots[-1]
    current_peak = max(sum(s) for s in snapshot)
    mem_budget = current_peak * mem_budget_fraction

    candidates = [
          n for n in profiler.intermediate_nodes
          if profiler.avg_runtime_ms.get(n,0.0) > 0.0
    ]

    candidates.sort(
          key = lambda n: profiler.avg_mem_bytes.get(n,0.0) / profiler.avg_runtime_ms[n],
          reverse=True,)
    

    intermediate_nodes_set = set(profiler.intermediate_nodes)
    recompute_set: set = set()
    selected: List[fx.Node] = []
    memory_freed = 0.0

    for node in candidates:
          #exit early if we've already hit memory budget goal!
          if current_peak - memory_freed <= mem_budget:
                break
          
          sources = _find_recomp_sources(node, intermediate_nodes_set, recompute_set)
          if any(s in recompute_set for s in sources):
                continue 
          
          selected.append(node)
          recompute_set.add(node)
          memory_freed += profiler.avg_mem_bytes.get(node,0.0)
        
        #print statements from Claude
          print(f"Selected nodes for recomputation: {selected}")
          print(f"Total memory freed: {memory_freed} bytes")

    return selected

# Below is a user defined function that accepts a graph module and arguments of
# used to run the graph. You can essentially do any operation, graph
# modification, profiling etc. inside this function. Subsequent to modifications
# or graph analysis, the function expects you to return the modified graph back.
# In the given example, we just print the graph, and then initilize the graph
# profiler. The graph profiler extends the class fx.Interpreter, that allows you
# to run the graph node by node, more explanation in graph_prof.py.


#THIRD HELPER gneeralized_activation_checkpointing
#rewrite the FX graph so that each selected activation is discarded
# after its last forward use and recomputed just before its first backward use
# direct generalization of the hardcoded example in
#activation_checkpoint.py the logic is identical - only the inputs
# which nodes to recompute, where to insert, which sources come from the
#profiler instead of being discarded 

#how it works:
#1. look up first_backward_use from profiler - this is where to insert
#2. call _find_recomp_sources - these are the nodes that must be in memory in order for the recomputation of this activation to happen
#3. _extract_graph_with_inputs_outputs - carves out the minimal recompute
#subgraph from sources -> target
#4. inserting_before(first_bw_use) + node_copy - splice sub-graph into main graph
#5. replace_subsequent_uses_of - redirect backward users from old node to new

#ORDERING: process nodes in topological order (position in grapj)
#ensures name_to_node is always up to date when a later node references
# an earlier one that was already recomputed


def generalized_activation_checkpointing(
        gm: fx.GraphModule,
        profiler: GraphProfiler,
        nodes_to_recompute: List[fx.Node],
) -> fx.GraphModule:
    if not nodes_to_recompute:
        return gm
    # name_to_node: maps node name -> current node in gm.graph
    # updated as we insert new nodes so later insertion see the right state
    name_to_node: Dict[str, fx.Node] = {n.name: n for n in gm.graph.nodes}

    intermediate_nodes_set = set(profiler.intermediate_nodes)
    recompute_set = set(nodes_to_recompute)
    # process in topological order by position in graph
    node_order = {n: i for i, n in enumerate(gm.graph.nodes)}
    sorted_nodes = sorted(nodes_to_recompute, key=lambda n: node_order.get(n, 0))
    for target_node in sorted_nodes:
        first_bw_use = profiler.first_backward_use.get(target_node)
        if first_bw_use is None:
            continue
        sources = _find_recomp_sources(target_node, intermediate_nodes_set, recompute_set)
        if not sources:
            continue

        # map each source through name_to_node to get current live version
        source_nodes = [name_to_node[s.name] for s in sources]

        # extract minimal sub-graph needed to recompute the target_node from sources
        recompute_subgraph = _extract_graph_with_inputs_outputs(
            joint_graph=gm.graph,
            inputs=source_nodes,
            outputs=[name_to_node[target_node.name]],
            outputs_descs=_output_descs(1),
            ignore_must_be_in_fw_bw=True,
        )

        # insert sub-graph nodes into main graph just before first_bw_use
        with gm.graph.inserting_before(name_to_node[first_bw_use.name]):
            for n in recompute_subgraph.nodes:
                # skip placeholder nodes b/c they map to existing nodes via arg_transform
                if n.op in ("placeholder", "output"):
                    continue
                new_node = gm.graph.node_copy(
                    n,
                    arg_transform=lambda arg, m=name_to_node: m[arg.name],
                )

                # if this is the target node being recomputed, redirect all
                # subsequent users (backward pass users) from old saved
                # activation to newly recomputed node
                # replace_subsequent_uses_of only touches users that appear AFTER
                # new_node in graph order, forward-pass users keep original
                if n.name == target_node.name:
                    old_node = name_to_node[target_node.name]
                    replace_subsequent_uses_of(gm.graph, old_node=old_node, new_node=new_node)
                name_to_node[n.name] = new_node

    gm.graph.lint()
    gm.recompile()
    return gm
#Claude suggested a bug fix; og code called graph_profiler.aggregate_stats() inside
#the profiling loop instead of graph_profiler.run(*args). This meant no actual
#profiling data 

def graph_transformation(gm: fx.GraphModule, args: Any) -> fx.GraphModule:
    print(gm.graph)
    graph_profiler = GraphProfiler(gm)
    warm_up_iters, profile_iters = 2, 3

    with torch.no_grad():
        for _ in range(warm_up_iters):
            graph_profiler.run(*args)        # warmup: let GPU caches settle
        graph_profiler.reset_stats()         # discard warmup measurements
        for _ in range(profile_iters):
            graph_profiler.run(*args)        # FIXED: was aggregate_stats() — wrong
    graph_profiler.aggregate_stats()         # average across profiling runs
    graph_profiler.print_stats()

    # MuTWO greedy selection: which activations should we recompute?
    nodes_to_recompute = select_nodes_to_recompute(graph_profiler, mem_budget_fraction=0.80)

    # Rewrite the graph to discard selected activations after forward
    # and recompute them just before their first backward use.
    gm = generalized_activation_checkpointing(gm, graph_profiler, nodes_to_recompute)

    return gm




# We first initialize the model, pass it to the wrapper model, then create a
# random input mini-batch and initilize the optimizer. We then call the compile
# function that takes in two arguments, a train_step function and a
# graph_transformation function. The train_step function is the one that will be
# traced by the compiler and a computational graph for the same will be created.
# This computational graph is then passed to the graph_transformation function
# to do any graph profiling, modifications and optimizations. This modified
# graph is stored and will be returned as the compiled function. In essence we
# do the following inside the compile function:

# def compile (train_step, graph_transformation):
#     @wraps(train_step)
#     def inner(*args, **kwargs):
#         if not_compiled:
#             original_graph, input_args = graph_tracer(train_step)
#             modified_graph = graph_transformation(original_graph, input_args)
#         output = modified_graph(*args, **kwargs)
#         return output
#     return inner


def experiment():
    logging.getLogger().setLevel(logging.DEBUG)
    torch.manual_seed(20)
    batch_size = 1000
    layers = 10
    dim = 100
    num_iters = 5

    device_str = "cuda" if torch.cuda.is_available() else "cpu"  # fixed: was 'cuda:0'
    use_cuda = (device_str == "cuda")
    model = DummyModel(dim=dim, layers=layers).to(device_str)
    batch = torch.randn(batch_size, dim).to(device_str)
    # Adam requires capturable=True to trace on CUDA; use SGD on CPU (no scalar step issue)
    if use_cuda:
        optim = torch.optim.Adam(
            model.parameters(), lr=0.01, fused=True, capturable=True,
        )
    else:
        optim = torch.optim.SGD(model.parameters(), lr=0.01)

    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.rand_like(param, device=device_str)

    optim.step()
    optim.zero_grad()

    compiled_fn = compile(train_step, graph_transformation)
    compiled_fn(model, optim, batch)


if __name__ == "__main__":
    experiment()
