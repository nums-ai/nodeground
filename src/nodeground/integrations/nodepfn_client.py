"""Host configuration and subprocess client for nodepfn."""

from __future__ import annotations

from nodeground.integrity import sha256
from nodeground.models.foundation.settings import (
    NODEPFN_CHECKPOINT_FILE,
    NODEPFN_CHECKPOINT_SHA256,
    NODEPFN_CHECKPOINT_URL,
    NODEPFN_SOURCE_ZIP_URL,
    NODEPFN_TAG,
)
from nodeground.models.foundation.checkpoint_cache import download_url_to_path


import importlib

import json


import os


import shutil


import subprocess

import sys

import tempfile


import zipfile

from dataclasses import dataclass

from pathlib import Path

from typing import Any

import numpy as np

import torch


from torch import Tensor

from torch_geometric.data import Data


from nodeground.models.foundation.checkpoint_cache import (
    foundation_model_cache_dir,
    local_foundation_checkpoint_path,
    require_download_allowed,
)

from nodeground.paths import PACKAGE_ROOT, WORKSPACE_ROOT


from nodeground.runtime.resources import ResourceMetrics


from collections.abc import Callable


@dataclass(frozen=True)
class NodePFNTrialResult:
    predictions: Tensor
    logits: Tensor
    num_parameters: int
    hparams: dict[str, Any]


class NodePFNSubprocessError(RuntimeError):
    """Raised when an isolated NodePFN trial process fails."""

    def __init__(
        self, message: str, *, returncode: int | None = None, work_dir: Path | None = None
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.work_dir = Path(work_dir) if work_dir is not None else None


def nodepfn_cache_dir() -> Path:
    return foundation_model_cache_dir("nodepfn")


def _find_nodepfn_repo_root(root: Path) -> Path:
    root = Path(root)
    candidates = (
        [root, *[path for path in root.iterdir() if path.is_dir()]] if root.exists() else []
    )
    for candidate in candidates:
        if (candidate / "nodepfn" / "scripts" / "transformer_prediction_interface.py").exists():
            return candidate
        if (candidate / "scripts" / "transformer_prediction_interface.py").exists():
            return candidate
    raise RuntimeError(f"Could not find NodePFN source tree under {root}.")


def resolve_nodepfn_source(args: Any) -> Path:
    explicit_path = getattr(args, "nodepfn_source_path", None)
    if explicit_path:
        source_root = _find_nodepfn_repo_root(Path(explicit_path))
        return source_root

    cache_root = Path(getattr(args, "nodepfn_source_cache_dir", nodepfn_cache_dir() / "source"))
    tag_root = cache_root / NODEPFN_TAG
    source_root = tag_root / "repo"
    try:
        return _find_nodepfn_repo_root(source_root)
    except RuntimeError:
        pass

    archive_path = tag_root / f"NodePFN-{NODEPFN_TAG}.zip"
    require_download_allowed(args, source_root)
    download_url_to_path(NODEPFN_SOURCE_ZIP_URL, archive_path)
    tmp_root = tag_root / "extract_tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(tmp_root)
    extracted_root = _find_nodepfn_repo_root(tmp_root)
    if source_root.exists():
        shutil.rmtree(source_root)
    source_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(extracted_root), str(source_root))
    shutil.rmtree(tmp_root)
    return _find_nodepfn_repo_root(source_root)


def _nodepfn_python_root(source_root: Path) -> Path:
    source_root = Path(source_root)
    if (source_root / "nodepfn" / "scripts" / "transformer_prediction_interface.py").exists():
        return source_root / "nodepfn"
    if (source_root / "scripts" / "transformer_prediction_interface.py").exists():
        return source_root
    raise RuntimeError(
        f"NodePFN source at {source_root} does not contain the official scripts package."
    )


def load_nodepfn_classifier_class(source_root: Path):
    python_root = str(_nodepfn_python_root(Path(source_root)))
    if python_root not in sys.path:
        sys.path.insert(0, python_root)
    importlib.invalidate_caches()
    module = importlib.import_module("scripts.transformer_prediction_interface")
    classifier_cls = getattr(module, "NodePFNClassifier", None)
    if classifier_cls is None:
        raise RuntimeError("Official NodePFN source did not expose NodePFNClassifier.")
    return classifier_cls


def resolve_nodepfn_checkpoint(args: Any) -> Path:
    explicit_path = getattr(args, "nodepfn_checkpoint_path", None)
    expected_sha = str(getattr(args, "nodepfn_checkpoint_sha256", None) or NODEPFN_CHECKPOINT_SHA256)
    if explicit_path:
        checkpoint_path = Path(explicit_path)
        digest = sha256(checkpoint_path) if checkpoint_path.exists() else ""
        if checkpoint_path.exists() and digest != expected_sha:
            raise RuntimeError(
                f"NodePFN checkpoint SHA256 mismatch for {checkpoint_path}: "
                f"expected {expected_sha}, got {digest}."
            )
        return checkpoint_path

    local_path = local_foundation_checkpoint_path("nodepfn", NODEPFN_CHECKPOINT_FILE, args=args)
    if local_path is not None:
        digest = sha256(local_path)
        if expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"NodePFN local checkpoint SHA256 mismatch for {local_path}: "
                f"expected {expected_sha}, got {digest}."
            )
        return local_path

    cache_dir = Path(
        getattr(args, "nodepfn_checkpoint_cache_dir", nodepfn_cache_dir() / "checkpoints")
    )
    checkpoint_path = cache_dir / NODEPFN_CHECKPOINT_FILE
    if checkpoint_path.exists():
        digest = sha256(checkpoint_path)
        if digest == expected_sha:
            return checkpoint_path
        require_download_allowed(args, checkpoint_path)
        checkpoint_path.unlink()
    if not checkpoint_path.exists():
        require_download_allowed(args, checkpoint_path)
        download_url_to_path(NODEPFN_CHECKPOINT_URL, checkpoint_path)
    digest = sha256(checkpoint_path)
    if digest != expected_sha:
        raise RuntimeError(
            f"NodePFN checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
        )
    return checkpoint_path


def _repo_root() -> Path:
    return WORKSPACE_ROOT


def _nodepfn_subprocess_timeout(args: Any) -> int | None:
    raw_timeout = int(getattr(args, "nodepfn_subprocess_timeout_sec", 0) or 0)
    return raw_timeout if raw_timeout > 0 else None


def _tail_text(text: str, *, limit: int = 4000) -> str:
    normalized = str(text or "")
    if len(normalized) <= int(limit):
        return normalized
    return normalized[-int(limit) :]


def _returncode_name(returncode: int | None) -> str:
    if returncode is None:
        return "unknown"
    code = int(returncode)
    if code == -11:
        return "SIGSEGV"
    if code == -9:
        return "SIGKILL"
    if code == -15:
        return "SIGTERM"
    if code < 0:
        return f"signal {-code}"
    return f"exit code {code}"


def _tensor_to_numpy_bool(mask: Tensor | None, *, num_nodes: int) -> np.ndarray:
    if mask is None:
        return np.zeros((int(num_nodes),), dtype=np.bool_)
    mask_cpu = mask.detach().cpu()
    if mask_cpu.dtype == torch.bool:
        return mask_cpu.view(-1).numpy().astype(np.bool_, copy=False)
    dense = np.zeros((int(num_nodes),), dtype=np.bool_)
    indices = mask_cpu.view(-1).long().numpy()
    indices = indices[(indices >= 0) & (indices < int(num_nodes))]
    dense[indices] = True
    return dense


def _write_nodepfn_trial_bundle(
    work_dir: Path,
    *,
    args: Any,
    graph: Data,
    labels: Tensor,
    train_mask: Tensor | None,
    num_classes: int,
    class_count: int,
    source_root: Path,
    checkpoint_path: Path,
    device: Any,
    trial_configuration: Callable[[Any], dict[str, Any]],
) -> None:
    x = graph.x.detach().cpu().to(torch.float32).numpy().astype(np.float32, copy=False)
    edge_index = graph.edge_index.detach().cpu().long().numpy().astype(np.int64, copy=False)
    y = labels.view(-1).detach().cpu().long().numpy().astype(np.int64, copy=False)
    num_nodes = int(getattr(graph, "num_nodes", x.shape[0]) or x.shape[0])
    train_mask_np = _tensor_to_numpy_bool(train_mask, num_nodes=num_nodes)
    val_mask_np = _tensor_to_numpy_bool(getattr(graph, "val_mask", None), num_nodes=num_nodes)
    y = np.where(train_mask_np | val_mask_np, y, -1)
    np.savez_compressed(
        work_dir / "input.npz",
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask_np,
    )
    config = {
        "args": trial_configuration(args),
        "device": _nodepfn_device_string(device),
        "num_nodes": int(num_nodes),
        "num_classes": int(num_classes),
        "class_count": int(class_count),
        "source_root": str(Path(source_root)),
        "checkpoint_path": str(Path(checkpoint_path)),
    }
    (work_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )


def _nodepfn_subprocess_env(seed: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONFAULTHANDLER"] = "1"
    env["PYTHONHASHSEED"] = str(int(seed))
    root = str(PACKAGE_ROOT.parent)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_nodepfn_trial_subprocess(
    *,
    args: Any,
    graph: Data,
    labels: Tensor,
    train_mask: Tensor | None,
    num_classes: int,
    class_count: int,
    source_root: Path,
    checkpoint_path: Path,
    device: Any,
    trial_configuration: Callable[[Any], dict[str, Any]],
    effective_hparams: Callable[[Any], dict[str, Any]],
) -> tuple[NodePFNTrialResult, ResourceMetrics, ResourceMetrics]:
    python_path = str(getattr(args, "nodepfn_subprocess_python", None) or sys.executable)
    command = [
        python_path,
        "-m",
        "nodeground.integrations.nodepfn_trial",
        "--work-dir",
    ]
    with tempfile.TemporaryDirectory(prefix="node_ground_nodepfn_") as tmp_dir:
        work_dir = Path(tmp_dir)
        _write_nodepfn_trial_bundle(
            work_dir,
            args=args,
            graph=graph,
            labels=labels,
            train_mask=train_mask,
            num_classes=int(num_classes),
            class_count=int(class_count),
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            device=device,
            trial_configuration=trial_configuration,
        )
        full_command = [*command, str(work_dir)]
        try:
            completed = subprocess.run(
                full_command,
                cwd=str(_repo_root()),
                env=_nodepfn_subprocess_env(int(getattr(args, "seed", 0))),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=_nodepfn_subprocess_timeout(args),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout if isinstance(exc.stdout, str) else ""
            raise NodePFNSubprocessError(
                "NodePFN subprocess timed out. "
                f"Timeout: {_nodepfn_subprocess_timeout(args)} sec. "
                f"STDOUT tail:\n{_tail_text(output)}",
                returncode=None,
                work_dir=work_dir,
            ) from exc

        if completed.stdout:
            print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
        if int(completed.returncode) != 0:
            signal_name = _returncode_name(int(completed.returncode))
            raise NodePFNSubprocessError(
                "NodePFN subprocess failed. "
                f"Reason: {signal_name}. "
                f"Exit code: {int(completed.returncode)}. "
                f"STDOUT tail:\n{_tail_text(completed.stdout)}",
                returncode=int(completed.returncode),
                work_dir=work_dir,
            )

        output_path = work_dir / "output.npz"
        metadata_path = work_dir / "metadata.json"
        if not output_path.exists():
            raise NodePFNSubprocessError(
                "NodePFN subprocess finished successfully but did not write output.npz.",
                returncode=0,
                work_dir=work_dir,
            )
        with np.load(output_path) as payload:
            predictions = torch.from_numpy(np.asarray(payload["predictions"])).long()
            logits = torch.from_numpy(np.asarray(payload["logits"])).to(torch.float32)
            num_parameters = int(np.asarray(payload["num_parameters"]).reshape(-1)[0])
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        )

    if predictions.numel() != int(labels.numel()):
        raise RuntimeError(
            f"NodePFN subprocess returned predictions for {int(predictions.numel())} nodes, "
            f"expected {int(labels.numel())}."
        )
    if logits.dim() != 2 or logits.size(0) != int(labels.numel()):
        raise RuntimeError(
            f"NodePFN subprocess returned logits with shape {tuple(logits.shape)}, "
            f"expected ({int(labels.numel())}, num_classes)."
        )
    train_resource = ResourceMetrics.from_dict(metadata.get("train_resource"))
    inference_resource = ResourceMetrics.from_dict(metadata.get("inference_resource"))
    hparams = effective_hparams(args)
    result = NodePFNTrialResult(
        predictions=predictions.detach().cpu().long(),
        logits=logits.detach().cpu().to(torch.float32),
        num_parameters=int(num_parameters),
        hparams=dict(hparams),
    )
    return result, train_resource, inference_resource


def _nodepfn_device_string(device: Any) -> str:
    torch_device = device if isinstance(device, torch.device) else torch.device(device or "cpu")
    if torch_device.type == "cuda":
        return str(torch_device)
    return "cpu"
