"""Host configuration and subprocess client for g2tfm."""

from __future__ import annotations

from nodeground.integrity import sha256
from nodeground.integrations.configuration import configured_path, load_external_env
from nodeground.models.foundation.settings import (
    G2TFM_CHECKPOINT_FILE,
    G2TFM_CHECKPOINT_SHA256,
    G2TFM_CHECKPOINT_URL,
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


from collections.abc import Callable


G2TFM_DIRECT_MODE = "g2tfm_tabpfnv2_icl_frozen"

G2TFM_ECOC_MODE = "g2tfm_tabpfnv2_icl_ecoc_frozen"

G2TFM_ECOC_ALPHABET_SIZE = 10

G2TFM_ECOC_REDUNDANCY = 4

G2TFM_ECOC_RETRIES = 50

G2TFM_LOGIT_FLOOR = -1.0e9

G2TFM_EPS_PROBA = 1.0e-12

G2TFM_SDPA_OFFICIAL = "official_flash_efficient"

G2TFM_SDPA_MATH = "math"

@dataclass(frozen=True)
class G2TFMExternalConfig:
    python_path: Path
    source_dir: Path
    checkpoint_path: Path
    device: str
    timeout_sec: int


@dataclass(frozen=True)
class G2TFMICLOutput:
    predictions: Tensor
    logits: Tensor
    num_parameters: int
    metadata: dict[str, Any]


def g2tfm_default_env_path() -> Path:
    return INTEGRATIONS_CONFIG_ROOT / "g2tfm.env"


def g2tfm_cache_dir() -> Path:
    return foundation_model_cache_dir("g2tfm")


def load_g2tfm_external_env(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    return load_external_env(
        prefix="G2TFM",
        service_name="G2T-FM",
        default_env_path=g2tfm_default_env_path(),
        environ=environ,
    )


def _g2tfm_setup_help() -> str:
    return (
        "Configure the external official G2T-FM environment first: copy "
        "`examples/integrations/g2tfm.env.example` to "
        "`~/.config/nodeground/integrations/g2tfm.env`, set "
        "G2TFM_PYTHON and "
        "G2TFM_SOURCE_DIR, then run `nodeground check --method g2tfm`. "
        "See docs/foundation-models.md."
    )


def _configured_g2tfm_source_path(args: Any, env: Mapping[str, str]) -> Path | None:
    return configured_path(
        args,
        env,
        argument="g2tfm_source_path",
        environment_key="G2TFM_SOURCE_DIR",
    )


def _configured_g2tfm_python_path(args: Any, env: Mapping[str, str]) -> Path | None:
    return configured_path(
        args,
        env,
        argument="g2tfm_python_path",
        environment_key="G2TFM_PYTHON",
    )


def _g2tfm_env_device(env: Mapping[str, str], run_device: Any) -> str:
    return configured_device(
        env,
        environment_key="G2TFM_DEVICE",
        run_device=run_device,
    )


def _g2tfm_env_timeout(env: Mapping[str, str]) -> int:
    return configured_timeout(
        env,
        environment_key="G2TFM_SUBPROCESS_TIMEOUT_SEC",
    )


def _find_g2tfm_repo_root(root: Path) -> Path:
    root = Path(root)
    candidates = (
        [root, *[path for path in root.iterdir() if path.is_dir()]] if root.exists() else []
    )
    for candidate in candidates:
        if (
            (candidate / "bin" / "g2t_tabpfnv2.py").exists()
            and (candidate / "lib" / "graph" / "data.py").exists()
            and (candidate / "pyproject.toml").exists()
        ):
            return candidate
    raise RuntimeError(f"Could not find G2T-FM source tree under {root}.")


def _resolve_g2tfm_checkpoint(
    args: Any,
    *,
    env: Mapping[str, str],
) -> Path:
    explicit_path = getattr(args, "g2tfm_classifier_checkpoint_path", None)
    expected_sha = str(
        getattr(args, "g2tfm_classifier_checkpoint_sha256", None) or G2TFM_CHECKPOINT_SHA256
    )
    if explicit_path:
        checkpoint_path = Path(explicit_path).expanduser()
        digest = sha256(checkpoint_path) if checkpoint_path.exists() else ""
        if checkpoint_path.exists() and expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"G2T-FM checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
            )
        return checkpoint_path
    env_checkpoint_path = env.get("G2TFM_CLASSIFIER_CHECKPOINT_PATH")
    if env_checkpoint_path:
        checkpoint_path = Path(env_checkpoint_path).expanduser()
        digest = sha256(checkpoint_path) if checkpoint_path.exists() else ""
        if checkpoint_path.exists() and expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"G2T-FM checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
            )
        return checkpoint_path

    local_path = local_foundation_checkpoint_path("g2tfm", G2TFM_CHECKPOINT_FILE, args=args)
    if local_path is not None:
        digest = sha256(local_path)
        if expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"G2T-FM local checkpoint SHA256 mismatch for {local_path}: expected {expected_sha}, got {digest}."
            )
        return local_path

    cache_dir = Path(getattr(args, "g2tfm_checkpoint_cache_dir", g2tfm_cache_dir() / "checkpoints"))
    checkpoint_path = cache_dir / G2TFM_CHECKPOINT_FILE
    if not checkpoint_path.exists():
        require_download_allowed(args, checkpoint_path)
        download_url_to_path(G2TFM_CHECKPOINT_URL, checkpoint_path)
    digest = sha256(checkpoint_path)
    if expected_sha and digest != expected_sha:
        raise RuntimeError(
            f"G2T-FM checkpoint SHA256 mismatch for {checkpoint_path}: expected {expected_sha}, got {digest}."
        )
    return checkpoint_path


def resolve_g2tfm_external_config(
    args: Any,
    *,
    run_device: Any = "cpu",
    source_root: Path | None = None,
    checkpoint_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> G2TFMExternalConfig:
    env = load_g2tfm_external_env(environ)
    python_path = _configured_g2tfm_python_path(args, env)
    configured_source = (
        Path(source_root) if source_root is not None else _configured_g2tfm_source_path(args, env)
    )
    missing = []
    if python_path is None:
        missing.append("G2TFM_PYTHON")
    if configured_source is None:
        missing.append("G2TFM_SOURCE_DIR")
    if missing:
        raise RuntimeError(
            f"G2T-FM external environment is missing {', '.join(missing)}. {_g2tfm_setup_help()}"
        )

    python_path = Path(python_path).expanduser()
    if not python_path.exists():
        raise RuntimeError(f"G2TFM_PYTHON does not exist: {python_path}. {_g2tfm_setup_help()}")
    if not os.access(python_path, os.X_OK):
        raise RuntimeError(f"G2TFM_PYTHON is not executable: {python_path}. {_g2tfm_setup_help()}")

    source_dir = _find_g2tfm_repo_root(Path(configured_source).expanduser())
    if checkpoint_path is None:
        checkpoint_path = _resolve_g2tfm_checkpoint(args, env=env)
    else:
        checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.exists():
        raise RuntimeError(
            f"G2T-FM classifier checkpoint does not exist: {checkpoint_path}. "
            "Set G2TFM_CLASSIFIER_CHECKPOINT_PATH or allow NodeGround to populate its cache."
        )

    return G2TFMExternalConfig(
        python_path=python_path,
        source_dir=source_dir,
        checkpoint_path=Path(checkpoint_path),
        device=_g2tfm_env_device(env, run_device),
        timeout_sec=_g2tfm_env_timeout(env),
    )


def _g2tfm_subprocess_device_and_env(
    device: Any,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    device_str = str(device)
    try:
        parsed = torch.device(device_str)
    except (TypeError, RuntimeError):
        return device_str, {}
    if parsed.type != "cuda":
        return device_str, {}

    env = os.environ if environ is None else environ
    visible_raw = str(env.get("CUDA_VISIBLE_DEVICES", "") or "").strip()
    visible_ids = [part.strip() for part in visible_raw.split(",") if part.strip()]
    requested_idx = 0 if parsed.index is None else int(parsed.index)
    if visible_ids and 0 <= requested_idx < len(visible_ids):
        selected_visible = visible_ids[requested_idx]
    else:
        selected_visible = str(requested_idx)
    return "cuda:0", {"CUDA_VISIBLE_DEVICES": selected_visible}


def _g2tfm_subprocess_env(source_dir: Path, *, device: Any | None = None) -> dict[str, str]:
    child_env = prepend_pythonpath(os.environ, source_dir)
    if device is not None:
        _subprocess_device, env_updates = _g2tfm_subprocess_device_and_env(
            device, environ=child_env
        )
        child_env.update(env_updates)
    return child_env


def _g2tfm_subprocess_has_invalid_sdpa_failure(
    completed: subprocess.CompletedProcess, work_dir: Path
) -> bool:
    text = f"{completed.stdout or ''}\n{completed.stderr or ''}"
    metadata_path = Path(work_dir) / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            text += f"\n{metadata.get('error', '')}\n{metadata.get('traceback', '')}"
        except (OSError, json.JSONDecodeError):
            pass
    return (
        "CUDA error: invalid configuration argument" in text
        and "scaled_dot_product_attention" in text
    )


def _set_g2tfm_math_sdpa_retry_config(work_dir: Path) -> bool:
    config_path = Path(work_dir) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if str(config.get("g2tfm_sdpa_backend", G2TFM_SDPA_OFFICIAL)) == G2TFM_SDPA_MATH:
        return False
    config["g2tfm_sdpa_backend"] = G2TFM_SDPA_MATH
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    for artifact_name in ("metadata.json", "output.npz"):
        artifact_path = Path(work_dir) / artifact_name
        if artifact_path.exists():
            artifact_path.unlink()
    return True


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
        padding_value=G2TFM_LOGIT_FLOOR,
    )


class G2TFMExternalICLRunner:
    def __init__(
        self,
        *,
        source_root: Path,
        checkpoint_path: Path,
        args: Any,
        device: Any,
        effective_config: Callable[[Any], dict[str, Any]],
    ) -> None:
        self.args = args
        self.effective_config = effective_config
        self.external_config = resolve_g2tfm_external_config(
            args,
            run_device=device,
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
        )
        self.subprocess_device, self.subprocess_env_updates = _g2tfm_subprocess_device_and_env(
            self.external_config.device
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
            "num_classes": int(num_classes),
            "device": str(self.subprocess_device),
            "source_dir": str(self.external_config.source_dir),
            "checkpoint_path": str(self.external_config.checkpoint_path),
            "seed": int(getattr(self.args, "seed", 0)),
            "g2tfm": self.effective_config(self.args),
            "g2tfm_batch_size": int(getattr(self.args, "g2tfm_batch_size", 1)),
            "g2tfm_epoch_size": int(getattr(self.args, "g2tfm_epoch_size", 10)),
            "g2tfm_min_train_ratio": float(getattr(self.args, "g2tfm_min_train_ratio", 0.75)),
            "g2tfm_seq_len_pred": int(getattr(self.args, "g2tfm_seq_len_pred", 1024)),
            "g2tfm_amp": _as_bool(getattr(self.args, "g2tfm_amp", True)),
            "g2tfm_num_policy": str(getattr(self.args, "g2tfm_num_policy", "standard")),
            "g2tfm_patience": int(getattr(self.args, "g2tfm_patience", 16)),
            "ecoc_alphabet_size": int(G2TFM_ECOC_ALPHABET_SIZE),
            "ecoc_redundancy": int(G2TFM_ECOC_REDUNDANCY),
            "g2tfm_sdpa_backend": G2TFM_SDPA_OFFICIAL,
        }
        (work_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _run_subprocess(self, work_dir: Path) -> None:
        script_path = PACKAGE_ROOT / "integrations" / "g2tfm_external_icl.py"
        timeout_sec = int(self.external_config.timeout_sec)
        command = [
            str(self.external_config.python_path),
            str(script_path),
            "--work-dir",
            str(work_dir),
        ]
        child_env = _g2tfm_subprocess_env(
            self.external_config.source_dir, device=self.external_config.device
        )

        def _launch() -> subprocess.CompletedProcess:
            return subprocess.run(
                command,
                cwd=str(self.external_config.source_dir),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=(timeout_sec if timeout_sec > 0 else None),
                check=False,
            )

        completed = _launch()
        attempts = [(G2TFM_SDPA_OFFICIAL, completed)]
        if completed.returncode != 0 and _g2tfm_subprocess_has_invalid_sdpa_failure(
            completed, work_dir
        ):
            if _set_g2tfm_math_sdpa_retry_config(work_dir):
                print(
                    "[G2T-FM ICL] Retrying external run with math SDPA after CUDA invalid configuration."
                )
                completed = _launch()
                attempts.append((G2TFM_SDPA_MATH, completed))

        if completed.returncode != 0:
            stdout_tail = "\n\n".join(
                f"[{backend}] STDOUT tail:\n{_tail_text(attempt.stdout)}"
                for backend, attempt in attempts
            )
            stderr_tail = "\n\n".join(
                f"[{backend}] STDERR tail:\n{_tail_text(attempt.stderr)}"
                for backend, attempt in attempts
            )
            raise RuntimeError(
                "G2T-FM external ICL subprocess failed. "
                f"Exit code: {completed.returncode}. "
                f"STDOUT tail:\n{stdout_tail}\n"
                f"STDERR tail:\n{stderr_tail}\n" + _g2tfm_setup_help()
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
    ) -> G2TFMICLOutput:
        with tempfile.TemporaryDirectory(prefix="node_ground_g2tfm_") as tmp_dir:
            work_dir = Path(tmp_dir)
            self._write_input_bundle(
                work_dir,
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                dataset_name=str(dataset_name),
                task_type=str(task_type),
                num_classes=int(num_classes),
            )
            self._run_subprocess(work_dir)
            output_path = work_dir / "output.npz"
            metadata_path = work_dir / "metadata.json"
            if not output_path.exists():
                raise RuntimeError("G2T-FM external ICL subprocess did not write output.npz.")
            with np.load(output_path) as payload:
                logits = torch.from_numpy(np.asarray(payload["logits"])).to(torch.float32)
                predictions = torch.from_numpy(np.asarray(payload["predictions"])).long()
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {}
            )

        if logits.dim() == 1:
            logits = torch.stack((-logits, logits), dim=1)
        if logits.size(0) != int(labels.numel()):
            raise RuntimeError(
                f"G2T-FM external ICL returned logits for {logits.size(0)} nodes, expected {int(labels.numel())}."
            )
        logits = _fill_train_context_logits(
            logits, labels, train_mask, num_classes=int(num_classes)
        )
        if predictions.numel() != int(labels.numel()):
            raise RuntimeError(
                "G2T-FM external ICL returned predictions with "
                f"{int(predictions.numel())} nodes, expected {int(labels.numel())}."
            )
        predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
        self.num_parameters = int(metadata.get("num_parameters", 0))
        return G2TFMICLOutput(
            predictions=predictions,
            logits=logits,
            num_parameters=self.num_parameters,
            metadata=dict(metadata),
        )
