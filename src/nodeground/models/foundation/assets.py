"""Prepare Foundation source files and checkpoints before measured execution."""

from __future__ import annotations

from typing import Any

from nodeground.models.registry import get_method_spec


def prepare_foundation_assets(method: str, args: Any) -> None:
    """Resolve assets without constructing models or running inference."""
    if get_method_spec(method).family != "foundation":
        return
    if method == "graphany_arxiv":
        from .graphany import resolve_graphany_checkpoint

        resolve_graphany_checkpoint(args)
    elif method == "gvt":
        from .gvt import resolve_rgvt_checkpoint

        resolve_rgvt_checkpoint(args)
    elif method == "node4all":
        from .node4all import resolve_node4all_checkpoint

        resolve_node4all_checkpoint(args)
    elif method == "nodepfn":
        from nodeground.integrations.nodepfn_client import (
            resolve_nodepfn_checkpoint,
            resolve_nodepfn_source,
        )

        resolve_nodepfn_source(args)
        checkpoint = resolve_nodepfn_checkpoint(args)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"NodePFN checkpoint does not exist: {checkpoint}")
    elif method == "graphpfn":
        from nodeground.integrations.graphpfn_checkpoints import resolve_limix_checkpoint
        from nodeground.integrations.graphpfn_client import resolve_graphpfn_external_config

        config = resolve_graphpfn_external_config(args, run_device=getattr(args, "device", "cpu"))
        resolve_limix_checkpoint(config.source_dir)
    elif method == "g2tfm":
        from nodeground.integrations.g2tfm_client import resolve_g2tfm_external_config

        resolve_g2tfm_external_config(args, run_device=getattr(args, "device", "cpu"))
