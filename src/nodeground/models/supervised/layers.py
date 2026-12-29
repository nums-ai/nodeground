"""Shared helper utilities for graph architectures."""

from __future__ import annotations

from torch import nn


def canonicalize_norm_type(norm_type: str) -> str:
    value = str(norm_type).strip().lower()
    if value not in {"none", "layernorm"}:
        raise ValueError(f"Unsupported norm_type={norm_type!r}. Use 'none' or 'layernorm'.")
    return value


def build_norm(norm_type: str, dim: int) -> nn.Module | None:
    if canonicalize_norm_type(norm_type) == "none":
        return None
    return nn.LayerNorm(int(dim))


def build_optional_transform(enabled: bool, dim: int) -> nn.Module | None:
    if not bool(enabled):
        return None
    return nn.Linear(int(dim), int(dim))


def build_residual_projection(in_dim: int, out_dim: int) -> nn.Module:
    if int(in_dim) == int(out_dim):
        return nn.Identity()
    return nn.Linear(int(in_dim), int(out_dim), bias=False)


__all__ = [
    "build_norm",
    "build_optional_transform",
    "build_residual_projection",
    "canonicalize_norm_type",
]
