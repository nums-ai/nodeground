"""Verify standardized graph tensors against the immutable benchmark lock."""

import hashlib
import json

import torch

from nodeground.paths import PACKAGE_ROOT


GRAPH_TENSOR_FIELDS = ("x", "y", "edge_index", "edge_attr", "edge_weight")


def _canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def tensor_sha256(tensor):
    """Use the released lock's dtype, shape and contiguous CPU byte encoding."""
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(_canonical_json({"shape": list(value.shape)}))
    digest.update(memoryview(value.view(torch.uint8).reshape(-1).numpy()).cast("B"))
    return digest.hexdigest()


def graph_fingerprint(graph):
    """Fingerprint the same tensor fields and metadata as the released lock."""
    tensors = {
        name: {"shape": list(value.shape), "dtype": str(value.dtype),
               "sha256": tensor_sha256(value)}
        for name in GRAPH_TENSOR_FIELDS
        if isinstance(value := getattr(graph, name, None), torch.Tensor)
    }
    payload = {"num_nodes": int(graph.num_nodes or 0), "tensors": tensors}
    return {**payload, "sha256": hashlib.sha256(_canonical_json(payload)).hexdigest()}


def _benchmark_lock(benchmark):
    if benchmark != "v1":
        raise ValueError(f"Unsupported dataset identity benchmark: {benchmark!r}")
    path = PACKAGE_ROOT / "benchmarks" / "locks" / "v1.lock.json"
    lock = json.loads(path.read_text())
    if (lock.get("schema_version") != "nodeground.benchmark-lock.v1"
            or lock.get("benchmark") != benchmark):
        raise ValueError(f"Invalid dataset identity benchmark lock: {path}")
    payload = {key: value for key, value in lock.items() if key != "lock_sha256"}
    if hashlib.sha256(_canonical_json(payload)).hexdigest() != lock.get("lock_sha256"):
        raise ValueError(f"Dataset identity benchmark lock checksum mismatch: {path}")
    return lock


def verify_dataset_identity(graph, *, dataset, benchmark):
    """Reject changed graph content, including changes with the same node count."""
    lock = _benchmark_lock(benchmark)
    if dataset not in lock["datasets"]:
        raise ValueError(f"Dataset {dataset!r} is absent from the {benchmark} benchmark lock")
    expected = lock["datasets"][dataset]["graph"]
    actual = graph_fingerprint(graph)
    if actual != expected:
        fields = sorted(name for name in set(actual["tensors"]) | set(expected["tensors"])
                        if actual["tensors"].get(name) != expected["tensors"].get(name))
        if actual["num_nodes"] != expected["num_nodes"]:
            fields.append("num_nodes")
        raise ValueError(
            f"Loaded dataset {dataset!r} differs from the released {benchmark} benchmark "
            f"graph ({', '.join(fields) or 'graph fingerprint'}). "
            "Check the dataset cache and source version before retrying."
        )
