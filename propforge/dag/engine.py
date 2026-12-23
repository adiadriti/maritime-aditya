"""Deterministic Directed Acyclic Graph (DAG) engine with content-hash caching & dirty invalidation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np


def _canonical_bytes(value: Any) -> bytes:
    """Serialize nested parameter slices deterministically for SHA-256 hashing."""

    def _norm(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, float):
            # Canonicalize float representation to 15 significant digits in float64
            return round(obj, 14) if np.isfinite(obj) else str(obj)
        if isinstance(obj, np.generic):
            return _norm(obj.item())
        if isinstance(obj, np.ndarray):
            return {
                "__ndarray__": True,
                "dtype": str(obj.dtype),
                "shape": list(obj.shape),
                "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest(),
            }
        if hasattr(obj, "model_dump"):
            return _norm(obj.model_dump(mode="json"))
        if isinstance(obj, dict):
            return {str(k): _norm(obj[k]) for k in sorted(obj.keys(), key=str)}
        if isinstance(obj, (list, tuple)):
            return [_norm(x) for x in obj]
        return str(obj)

    return json.dumps(_norm(value), sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class DAGNodeReceipt:
    """Telemetry receipt for a single DAG node evaluation."""

    node_id: str
    label: str
    status: str  # "Cached" | "Pass" | "Rule Violation" | "Recomputing"
    cache_hit: bool
    elapsed_ms: float
    content_hash: str
    parents: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "status": self.status,
            "cache_hit": self.cache_hit,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "content_hash": self.content_hash[:16],
            "parents": list(self.parents),
            "summary": dict(self.summary),
        }


@dataclass
class DAGRunReport:
    """Aggregated outputs and telemetry across a topological DAG execution."""

    outputs: Dict[str, Any]
    receipts: List[DAGNodeReceipt]
    total_ms: float
    recomputed_nodes: List[str]
    cached_nodes: List[str]

    def receipt_map(self) -> Dict[str, DAGNodeReceipt]:
        return {r.node_id: r for r in self.receipts}

    def as_tree_list(self) -> List[Dict[str, Any]]:
        return [r.as_dict() for r in self.receipts]


@dataclass
class _NodeSpec:
    node_id: str
    label: str
    parents: Tuple[str, ...]
    param_extractor: Callable[[Any], Any]
    compute_fn: Callable[[Any, Dict[str, Any]], Any]
    status_fn: Optional[Callable[[Any], Tuple[str, Dict[str, Any]]]] = None


class PropForgeDAG:
    """Deterministic content-addressed Dependency Graph for parametric CAD/CAE evaluation.

    Guarantees:
    - Topological execution ordering via `networkx.DiGraph` (acyclic invariant verified on registration).
    - SHA-256 content-hash node caching over `(node_id, node_param_slice, parent_hashes)`.
    - Explicit dirty-node invalidation (`invalidate`) cascading strictly to transitive descendants.
    - Per-node sub-millisecond execution telemetry (`elapsed_ms`, `cache_hit`, `status`).
    """

    def __init__(self) -> None:
        self._graph = nx.DiGraph()
        self._nodes: Dict[str, _NodeSpec] = {}
        self._cache: Dict[Tuple[str, str], Any] = {}
        self._last_hash_by_node: Dict[str, str] = {}
        self._forced_dirty: Set[str] = set()
        self._registration_order: List[str] = []

    @property
    def graph(self) -> nx.DiGraph:
        return self._graph

    def register_node(
        self,
        node_id: str,
        *,
        label: str,
        parents: Sequence[str],
        param_extractor: Callable[[Any], Any],
        compute_fn: Callable[[Any, Dict[str, Any]], Any],
        status_fn: Optional[Callable[[Any], Tuple[str, Dict[str, Any]]]] = None,
    ) -> None:
        """Register a DAG feature node and verify acyclicity."""
        for p in parents:
            if p not in self._nodes:
                raise KeyError(f"Parent node '{p}' must be registered before child '{node_id}'")
        self._graph.add_node(node_id, label=label)
        for p in parents:
            self._graph.add_edge(p, node_id)
        if not nx.is_directed_acyclic_graph(self._graph):
            self._graph.remove_node(node_id)
            raise ValueError(f"Registering node '{node_id}' introduced a cycle in PropForgeDAG")

        self._nodes[node_id] = _NodeSpec(
            node_id=node_id,
            label=label,
            parents=tuple(parents),
            param_extractor=param_extractor,
            compute_fn=compute_fn,
            status_fn=status_fn,
        )
        if node_id not in self._registration_order:
            self._registration_order.append(node_id)

    def topological_order(self) -> List[str]:
        """Return deterministic topological execution order preserving registration tie-breaks."""
        order_rank = {nid: idx for idx, nid in enumerate(self._registration_order)}
        return list(nx.lexicographical_topological_sort(self._graph, key=lambda n: order_rank.get(n, 9999)))

    def descendants_of(self, node_ids: Iterable[str]) -> Set[str]:
        """Return `node_ids` union all transitive downstream dependent nodes."""
        dirty: Set[str] = set()
        for nid in node_ids:
            if nid not in self._nodes:
                raise KeyError(f"Unknown DAG node '{nid}'")
            dirty.add(nid)
            dirty.update(nx.descendants(self._graph, nid))
        return dirty

    def invalidate(self, *node_ids: str) -> Set[str]:
        """Mark specific node(s) and all downstream descendants dirty, evicting their active cache keys."""
        affected = self.descendants_of(node_ids)
        for nid in affected:
            self._forced_dirty.add(nid)
            prev_h = self._last_hash_by_node.pop(nid, None)
            if prev_h is not None:
                self._cache.pop((nid, prev_h), None)
        return affected

    def clear_cache(self) -> None:
        self._cache.clear()
        self._last_hash_by_node.clear()
        self._forced_dirty.clear()

    def evaluate(
        self,
        context: Any,
        *,
        target_nodes: Optional[Sequence[str]] = None,
    ) -> DAGRunReport:
        """Execute the DAG for `context` (e.g. `PropellerSpec`), reusing cached nodes whose hash is unchanged."""
        t_total_start = time.perf_counter()
        topo = self.topological_order()
        if target_nodes is not None:
            needed: Set[str] = set()
            for t_nid in target_nodes:
                if t_nid not in self._nodes:
                    raise KeyError(f"Unknown target DAG node '{t_nid}'")
                needed.add(t_nid)
                needed.update(nx.ancestors(self._graph, t_nid))
            topo = [nid for nid in topo if nid in needed]

        outputs: Dict[str, Any] = {}
        node_hashes: Dict[str, str] = {}
        receipts: List[DAGNodeReceipt] = []
        recomputed: List[str] = []
        cached: List[str] = []

        for nid in topo:
            spec = self._nodes[nid]
            t0 = time.perf_counter()
            param_slice = spec.param_extractor(context)
            parent_hashes = [node_hashes[p] for p in spec.parents]
            hasher = hashlib.sha256()
            hasher.update(nid.encode("utf-8"))
            hasher.update(b"|")
            hasher.update(_canonical_bytes(param_slice))
            for ph in parent_hashes:
                hasher.update(b"|")
                hasher.update(ph.encode("ascii"))
            digest = hasher.hexdigest()
            node_hashes[nid] = digest
            cache_key = (nid, digest)

            is_forced = nid in self._forced_dirty
            if not is_forced and cache_key in self._cache:
                val, cached_rule_status, cached_summary = self._cache[cache_key]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                outputs[nid] = val
                cached.append(nid)
                display_status = "Rule Violation" if cached_rule_status == "Rule Violation" else "Cached"
                receipts.append(
                    DAGNodeReceipt(
                        node_id=nid,
                        label=spec.label,
                        status=display_status,
                        cache_hit=True,
                        elapsed_ms=dt_ms,
                        content_hash=digest,
                        parents=list(spec.parents),
                        summary=cached_summary,
                    )
                )
            else:
                self._forced_dirty.discard(nid)
                parent_inputs = {p: outputs[p] for p in spec.parents}
                val = spec.compute_fn(context, parent_inputs)
                if spec.status_fn is not None:
                    rule_status, summary = spec.status_fn(val)
                else:
                    rule_status, summary = ("Pass", {})
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._cache[cache_key] = (val, rule_status, summary)
                self._last_hash_by_node[nid] = digest
                outputs[nid] = val
                recomputed.append(nid)
                receipts.append(
                    DAGNodeReceipt(
                        node_id=nid,
                        label=spec.label,
                        status=rule_status,
                        cache_hit=False,
                        elapsed_ms=dt_ms,
                        content_hash=digest,
                        parents=list(spec.parents),
                        summary=summary,
                    )
                )

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return DAGRunReport(
            outputs=outputs,
            receipts=receipts,
            total_ms=round(total_ms, 3),
            recomputed_nodes=recomputed,
            cached_nodes=cached,
        )
