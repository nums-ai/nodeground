"""Host configuration and subprocess client for graphpfn."""

from __future__ import annotations

from nodeground.integrity import sha256
from nodeground.integrations.configuration import configured_path, load_external_env
from nodeground.models.foundation.settings import (
    GRAPHPFN_CHECKPOINT_FILE,
    GRAPHPFN_CHECKPOINT_SHA256,
    GRAPHPFN_CHECKPOINT_URL,
)
from nodeground.models.foundation.checkpoint_cache import download_url_to_path


import json


import os

import subprocess

import tempfile

from collections.abc import Mapping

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

from nodeground.models.foundation.external import (
    as_bool as _as_bool,
)

from nodeground.models.foundation.external import (
    configured_device,
    configured_timeout,
    fill_train_context_logits,
    prepend_pythonpath,
)


from nodeground.models.foundation.external import (
    mask_to_numpy as _mask_to_numpy,
)


from nodeground.models.foundation.external import (
    tail_text as _tail_text,
)

from nodeground.paths import INTEGRATIONS_CONFIG_ROOT, PACKAGE_ROOT


from nodeground.runtime.metrics import (
    predict_node_labels_from_logits,
)


@dataclass(frozen=True)
class GraphPFNICLOutput:
    predictions: Tensor
    logits: Tensor
    num_parameters: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GraphPFNExternalConfig:
    python_path: Path
    source_dir: Path
    checkpoint_path: Path
    device: str
    timeout_sec: int


def graphpfn_cache_dir() -> Path:
    return foundation_model_cache_dir("graphpfn")


def graphpfn_default_env_path() -> Path:
    return INTEGRATIONS_CONFIG_ROOT / "graphpfn.env"


def load_graphpfn_external_env(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    return load_external_env(
        prefix="GRAPHPFN",
        service_name="GraphPFN",
        default_env_path=graphpfn_default_env_path(),
        environ=environ,
    )


def _graphpfn_setup_help() -> str:
    return (
        "Configure the external official GraphPFN 1.3 environment first: copy "
        "`examples/integrations/graphpfn.env.example` to "
        "`~/.config/nodeground/integrations/graphpfn.env`, set "
        "GRAPHPFN_PYTHON and "
        "GRAPHPFN_SOURCE_DIR, then run `nodeground check --method graphpfn`."
    )


def _configured_graphpfn_source_path(args: Any, env: Mapping[str, str]) -> Path | None:
    return configured_path(
        args,
        env,
        argument="graphpfn_source_path",
        environment_key="GRAPHPFN_SOURCE_DIR",
    )


def _configured_graphpfn_python_path(args: Any, env: Mapping[str, str]) -> Path | None:
    return configured_path(
        args,
        env,
        argument="graphpfn_python_path",
        environment_key="GRAPHPFN_PYTHON",
    )


def _graphpfn_env_device(env: Mapping[str, str], run_device: Any) -> str:
    return configured_device(
        env,
        environment_key="GRAPHPFN_DEVICE",
        run_device=run_device,
    )


def _graphpfn_env_timeout(env: Mapping[str, str]) -> int:
    return configured_timeout(
        env,
        environment_key="GRAPHPFN_SUBPROCESS_TIMEOUT_SEC",
    )


def _find_graphpfn_repo_root(root: Path) -> Path:
    root = Path(root)
    candidates = (
        [root, *[path for path in root.iterdir() if path.is_dir()]] if root.exists() else []
    )
    for candidate in candidates:
        if (candidate / "src" / "graphpfn" / "__init__.py").exists() and (
            candidate / "pyproject.toml"
        ).exists():
            return candidate
    raise RuntimeError(f"Could not find a GraphPFN 1.3 source tree under {root}.")


def _resolve_graphpfn_checkpoint(
    args: Any,
    *,
    env: Mapping[str, str],
) -> Path:
    expected_sha = str(getattr(args, "graphpfn_checkpoint_sha256", None) or GRAPHPFN_CHECKPOINT_SHA256)
    explicit_path = getattr(args, "graphpfn_checkpoint_path", None)
    if explicit_path:
        checkpoint_path = Path(explicit_path).expanduser()
        digest = sha256(checkpoint_path) if checkpoint_path.exists() else ""
        if checkpoint_path.exists() and expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"GraphPFN checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
            )
        return checkpoint_path

    env_checkpoint_path = env.get("GRAPHPFN_CHECKPOINT_PATH")
    if env_checkpoint_path:
        checkpoint_path = Path(env_checkpoint_path).expanduser()
        digest = sha256(checkpoint_path) if checkpoint_path.exists() else ""
        if checkpoint_path.exists() and expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"GraphPFN checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
            )
        return checkpoint_path

    local_path = local_foundation_checkpoint_path("graphpfn", GRAPHPFN_CHECKPOINT_FILE, args=args)
    if local_path is not None:
        digest = sha256(local_path)
        if expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"GraphPFN local checkpoint SHA256 mismatch for {local_path}: expected {expected_sha}, got {digest}."
            )
        return local_path

    cache_dir = Path(
        getattr(args, "graphpfn_checkpoint_cache_dir", graphpfn_cache_dir() / "checkpoints")
    )
    checkpoint_path = cache_dir / GRAPHPFN_CHECKPOINT_FILE
    if checkpoint_path.exists():
        digest = sha256(checkpoint_path)
        if digest == expected_sha:
            return checkpoint_path
        require_download_allowed(args, checkpoint_path)
        checkpoint_path.unlink()
    if not checkpoint_path.exists():
        require_download_allowed(args, checkpoint_path)
        download_url_to_path(GRAPHPFN_CHECKPOINT_URL, checkpoint_path)
    digest = sha256(checkpoint_path)
    if digest != expected_sha:
        raise RuntimeError(
            f"GraphPFN checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
        )
    return checkpoint_path


def resolve_graphpfn_external_config(
    args: Any,
    *,
    run_device: Any = "cpu",
    source_root: Path | None = None,
    checkpoint_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> GraphPFNExternalConfig:
    env = load_graphpfn_external_env(environ)
    python_path = _configured_graphpfn_python_path(args, env)
    configured_source = (
        Path(source_root)
        if source_root is not None
        else _configured_graphpfn_source_path(args, env)
    )
    missing = []
    if python_path is None:
        missing.append("GRAPHPFN_PYTHON")
    if configured_source is None:
        missing.append("GRAPHPFN_SOURCE_DIR")
    if missing:
        raise RuntimeError(
            f"GraphPFN external environment is missing {', '.join(missing)}. {_graphpfn_setup_help()}"
        )

    python_path = Path(python_path).expanduser()
    if not python_path.exists() or not os.access(python_path, os.X_OK):
        raise RuntimeError(
            f"GRAPHPFN_PYTHON is not executable: {python_path}. {_graphpfn_setup_help()}"
        )
    source_dir = _find_graphpfn_repo_root(Path(configured_source).expanduser())
    if checkpoint_path is None:
        checkpoint_path = _resolve_graphpfn_checkpoint(args, env=env)
    else:
        checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.exists():
        raise RuntimeError(
            f"GraphPFN checkpoint does not exist: {checkpoint_path}. "
            "Set GRAPHPFN_CHECKPOINT_PATH or allow NodeGround to populate its cache."
        )
    return GraphPFNExternalConfig(
        python_path=python_path,
        source_dir=source_dir,
        checkpoint_path=Path(checkpoint_path),
        device=_graphpfn_env_device(env, run_device),
        timeout_sec=_graphpfn_env_timeout(env),
    )


def _graphpfn_subprocess_env(source_dir: Path) -> dict[str, str]:
    child_env = prepend_pythonpath(os.environ, Path(source_dir) / "src")
    child_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return child_env


def _graphpfn_task_type(task_type: str) -> str:
    return "binclass" if str(task_type).strip().lower() == "binary" else "multiclass"


def _fill_train_context_logits(
    logits: Tensor,
    labels: Tensor,
    train_mask: Tensor | None,
    *,
    num_classes: int,
) -> Tensor:
    return fill_train_context_logits(
        logits,
        labels,
        train_mask,
        num_classes=num_classes,
        padding_value=0.0,
    )


class GraphPFNExternalICLRunner:
    def __init__(
        self,
        *,
        source_root: Path,
        checkpoint_path: Path,
        args: Any,
        device: Any,
    ) -> None:
        self.args = args
        self.external_config = resolve_graphpfn_external_config(
            args,
            run_device=device,
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
        )
        self.num_parameters = 0

    def _write_input_bundle(
        self,
        work_dir: Path,
        *,
        graph: Data,
        labels: Tensor,
        train_mask: Tensor | None,
        val_mask: Tensor | None,
        test_mask: Tensor | None,
        dataset_name: str,
        task_type: str,
        num_classes: int,
    ) -> None:
        x = graph.x.detach().cpu().to(torch.float32).numpy().astype(np.float32)
        edge_index = graph.edge_index.detach().cpu().long().numpy().astype(np.int64)
        y = labels.view(-1).detach().cpu().long().numpy().astype(np.int64)
        train_mask_np = _mask_to_numpy(train_mask, labels)
        val_mask_np = _mask_to_numpy(val_mask, labels)
        test_mask_np = _mask_to_numpy(test_mask, labels, labeled_only=False)
        y = np.where(train_mask_np | val_mask_np, y, -1)
        np.savez_compressed(
            work_dir / "input.npz",
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask_np,
            val_mask=val_mask_np,
            test_mask=test_mask_np,
        )
        config = {
            "dataset_name": str(dataset_name),
            "graphpfn_task_type": _graphpfn_task_type(task_type),
            "num_classes": int(num_classes),
            "num_nodes": int(getattr(graph, "num_nodes", x.shape[0]) or x.shape[0]),
            "device": str(self.external_config.device),
            "source_dir": str(self.external_config.source_dir),
            "checkpoint_path": str(self.external_config.checkpoint_path),
            "seed": int(getattr(self.args, "seed", 0)),
            "graphpfn_amp": _as_bool(getattr(self.args, "graphpfn_amp", True)),
            "graphpfn_n_random_features": int(getattr(self.args, "graphpfn_n_random_features", 8)),
            "graphpfn_ensemble_n_members": int(
                getattr(self.args, "graphpfn_ensemble_n_members", 10)
            ),
            "graphpfn_shuffle_features": _as_bool(
                getattr(self.args, "graphpfn_shuffle_features", True)
            ),
            "graphpfn_shuffle_targets": _as_bool(
                getattr(self.args, "graphpfn_shuffle_targets", True)
            ),
            "graphpfn_pca_dim": int(getattr(self.args, "graphpfn_pca_dim", 64)),
        }
        (work_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _run_subprocess(self, work_dir: Path) -> None:
        script_path = PACKAGE_ROOT / "integrations" / "graphpfn_external_icl.py"
        timeout_sec = int(self.external_config.timeout_sec)
        completed = subprocess.run(
            [str(self.external_config.python_path), str(script_path), "--work-dir", str(work_dir)],
            cwd=str(self.external_config.source_dir),
            env=_graphpfn_subprocess_env(self.external_config.source_dir),
            capture_output=True,
            text=True,
            timeout=(timeout_sec if timeout_sec > 0 else None),
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "GraphPFN 1.3 external ICL subprocess failed. "
                f"Exit code: {completed.returncode}. "
                f"STDOUT tail:\n{_tail_text(completed.stdout)}\n"
                f"STDERR tail:\n{_tail_text(completed.stderr)}\n{_graphpfn_setup_help()}"
            )

    def predict(
        self,
        *,
        graph: Data,
        labels: Tensor,
        train_mask: Tensor | None,
        val_mask: Tensor | None,
        test_mask: Tensor | None,
        dataset_name: str,
        task_type: str,
        num_classes: int,
    ) -> GraphPFNICLOutput:
        with tempfile.TemporaryDirectory(prefix="node_ground_graphpfn_") as tmp_dir:
            work_dir = Path(tmp_dir)
            self._write_input_bundle(
                work_dir,
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                dataset_name=dataset_name,
                task_type=task_type,
                num_classes=num_classes,
            )
            self._run_subprocess(work_dir)
            output_path = work_dir / "output.npz"
            metadata_path = work_dir / "metadata.json"
            if not output_path.exists():
                raise RuntimeError("GraphPFN 1.3 external ICL subprocess did not write output.npz.")
            with np.load(output_path) as payload:
                logits = torch.from_numpy(np.asarray(payload["logits"])).to(torch.float32)
                predictions = torch.from_numpy(np.asarray(payload["predictions"])).long()
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {}
            )

        if logits.size(0) != int(labels.numel()):
            raise RuntimeError(
                f"GraphPFN 1.3 returned logits for {logits.size(0)} nodes, expected {int(labels.numel())}."
            )
        logits = _fill_train_context_logits(logits, labels, train_mask, num_classes=num_classes)
        if predictions.numel() != int(labels.numel()):
            raise RuntimeError(
                f"GraphPFN 1.3 returned predictions for {predictions.numel()} nodes, expected {int(labels.numel())}."
            )
        predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
        self.num_parameters = int(metadata.get("num_parameters", 0))
        return GraphPFNICLOutput(
            predictions=predictions,
            logits=logits,
            num_parameters=self.num_parameters,
            metadata=dict(metadata),
        )
