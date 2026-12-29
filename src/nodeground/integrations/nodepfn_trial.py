"""Isolated one-trial NodePFN runner.

This script is launched by ``nodeground.models.foundation.nodepfn`` so native crashes in
the official NodePFN/CUDA path do not kill the main benchmark worker.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from nodeground.integrations.nodepfn_client import load_nodepfn_classifier_class
from nodeground.models.foundation.nodepfn import (
    _fit_nodepfn_state,
    _predict_nodepfn_state,
)
from nodeground.runtime.resources import measure_execution
from nodeground.runtime.seeding import set_seed


def _seed_trial_process(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    set_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_bundle(work_dir: Path) -> tuple[Data, torch.Tensor, torch.Tensor, dict[str, Any]]:
    config = json.loads((work_dir / "config.json").read_text(encoding="utf-8"))
    with np.load(work_dir / "input.npz") as payload:
        x = torch.from_numpy(np.asarray(payload["x"])).to(torch.float32)
        edge_index = torch.from_numpy(np.asarray(payload["edge_index"])).long()
        labels = torch.from_numpy(np.asarray(payload["y"])).long()
        train_mask = torch.from_numpy(np.asarray(payload["train_mask"])).bool()
    graph = Data(
        x=x,
        edge_index=edge_index,
        y=labels,
        train_mask=train_mask,
        num_nodes=int(config.get("num_nodes", int(x.size(0)))),
    )
    return graph, labels, train_mask, config


def _run(work_dir: Path) -> None:
    graph, labels, train_mask, config = _load_bundle(work_dir)
    args = SimpleNamespace(**dict(config.get("args", {}) or {}))
    _seed_trial_process(int(getattr(args, "seed", 0)))
    device = torch.device(str(config.get("device", "cpu")))
    source_root = Path(str(config["source_root"]))
    checkpoint_path = Path(str(config["checkpoint_path"]))
    classifier_cls = load_nodepfn_classifier_class(source_root)

    fitted, train_resource = measure_execution(
        lambda: _fit_nodepfn_state(
            classifier_cls=classifier_cls,
            args=args,
            graph=graph,
            labels=labels,
            train_mask=train_mask,
            checkpoint_path=checkpoint_path,
            device=device,
            class_count=int(config["class_count"]),
        ),
        device=device,
    )
    prediction_pack, inference_resource = measure_execution(
        lambda: _predict_nodepfn_state(
            fitted=fitted,
            args=args,
            labels=labels,
            num_classes=int(config["num_classes"]),
        ),
        device=device,
    )
    predictions, logits = prediction_pack
    np.savez_compressed(
        work_dir / "output.npz",
        predictions=predictions.detach().cpu().long().numpy().astype(np.int64, copy=False),
        logits=logits.detach().cpu().to(torch.float32).numpy().astype(np.float32, copy=False),
        num_parameters=np.asarray([int(fitted.num_parameters)], dtype=np.int64),
    )
    metadata = {
        "train_resource": train_resource.to_dict(),
        "inference_resource": inference_resource.to_dict(),
    }
    (work_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(prog="python -m nodeground.integrations.nodepfn_trial")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    _run(Path(args.work_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
