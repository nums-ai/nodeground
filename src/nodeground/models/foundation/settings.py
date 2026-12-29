"""Authoritative Foundation defaults, normalization, and ordered search spaces."""

from collections.abc import Sequence
from typing import Any

from nodeground.models.settings import MethodSettings
from nodeground.runtime.hparam_search import SearchDimension


RGVT_CHECKPOINT_FILE = "seed_42.pth"

RGVT_UPSTREAM_COMMIT = "e297de99d9a12d0f0119222fec862edd5dd037ff"

RGVT_CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/dooho00/graph-view-space/{RGVT_UPSTREAM_COMMIT}/"
    "checkpoints/mlp/seed_42.pth"
)

RGVT_CHECKPOINT_SHA256 = "89e58379c9be02ada5e92a31a06b43e06e9b37431c0036480ba66ffee69782b8"

NODE4ALL_CHECKPOINT_FILE = "cgt_enc.pth"

NODE4ALL_UPSTREAM_COMMIT = "ba82e9d2c8f968e2227987001ac27268b2d759c9"

NODE4ALL_CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/dooho00/node4all/{NODE4ALL_UPSTREAM_COMMIT}/"
    "checkpoints/cgt_enc.pth"
)

NODE4ALL_CHECKPOINT_SHA256 = "ac197cc98dc769bead5a5b84ddb9e4fd068f3907592943a43fb4c50800510a26"

GRAPHPFN_PACKAGE_VERSION = "0.1.1"

GRAPHPFN_CHECKPOINT_FILE = "graphpfn-adapters-1_3.pt"

GRAPHPFN_CHECKPOINT_REVISION = "e11da6e2692cc97764a2e97e5a2cb2ef70e37c3b"

GRAPHPFN_CHECKPOINT_URL = (
    f"https://huggingface.co/eremeev-d/graphpfn-1.3/resolve/{GRAPHPFN_CHECKPOINT_REVISION}/"
    f"{GRAPHPFN_CHECKPOINT_FILE}"
)

GRAPHPFN_CHECKPOINT_SHA256 = "a4744c66bdf480062e1a34554b2389f6b57f70fa474805f3a1bbae6f4dcc3ae4"

GRAPHPFN_REQUIRED_IMPORTS = {
    "dgl": "dgl",
    "einops": "einops",
    "graphpfn": "graphpfn",
    "huggingface_hub": "huggingface-hub",
}

G2TFM_CHECKPOINT_FILE = "tabpfn-v2-classifier.ckpt"

G2TFM_CHECKPOINT_REVISION = "f851f2a3c941544733b712d8c0f96dfae9b28862"

G2TFM_CHECKPOINT_URL = (
    f"https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/{G2TFM_CHECKPOINT_REVISION}/"
    "tabpfn-v2-classifier.ckpt?download=true"
)

G2TFM_CHECKPOINT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"

G2TFM_REQUIRED_IMPORTS = {
    "bin.g2t_tabpfnv2": "official G2T-FM bin.g2t_tabpfnv2",
    "lib.graph.data": "official G2T-FM lib.graph.data",
    "dgl": "dgl",
    "delu": "delu",
    "loguru": "loguru",
    "loralib": "loralib",
    "rtdl_num_embeddings": "rtdl-num-embeddings",
}

NODEPFN_TAG = "v1.0.0"

NODEPFN_SOURCE_ZIP_URL = (
    f"https://github.com/jeongwhanchoi/NodePFN/archive/refs/tags/{NODEPFN_TAG}.zip"
)

NODEPFN_CHECKPOINT_FILE = "checkpoint_epoch_30.ckpt"

NODEPFN_CHECKPOINT_URL = f"https://github.com/jeongwhanchoi/NodePFN/releases/download/{NODEPFN_TAG}/{NODEPFN_CHECKPOINT_FILE}"

NODEPFN_CHECKPOINT_SHA256 = "6c2da16cedd2646e81b3e6e36ff71f269fcb5d63d04537a25c603bf407d7a961"

GRAPHANY_UPSTREAM_COMMIT = "02c810e9977e89bda66f43ad4e206937af37cf26"

GRAPHANY_BASE_URL = f"https://raw.githubusercontent.com/DeepGraphLearning/GraphAny/{GRAPHANY_UPSTREAM_COMMIT}/checkpoints"

GRAPHANY_VARIANTS: dict[str, dict[str, str]] = {
    "arxiv": {
        "canonical": "graphany_arxiv",
        "file_name": "graph_any_arxiv.pt",
        "url": f"{GRAPHANY_BASE_URL}/graph_any_arxiv.pt",
        "sha256": "cb77eb3e3a9490150b2794c58a1de43e564dbbec0dcb54551d14d2f772ae012f",
    },
}

GRAPHANY_DEFAULTS = {
    "graphany_feat_channels": ("X", "L1", "L2", "H1", "H2"),
    "graphany_pred_channels": ("X", "L1", "L2"),
    "graphany_entropy": 1.0,
    "graphany_attn_temp": 5.0,
    "graphany_n_hops": 2,
    "graphany_add_self_loop": False,
    "graphany_to_bidirected": True,
    "graphany_batch_size": 100000,
}


def _as_channel_tuple(value: Any, *, name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        channels = tuple(part.strip() for part in value.split("+") if part.strip())
    elif isinstance(value, Sequence):
        channels = tuple(str(part).strip() for part in value if str(part).strip())
    else:
        raise TypeError(f"{name} must be a '+' separated string or sequence of channel names.")
    if not channels:
        raise ValueError(f"{name} must contain at least one channel.")
    return channels


def graphany_variant_from_method_name(method_name: Any) -> str:
    for variant, spec in GRAPHANY_VARIANTS.items():
        if method_name == spec["canonical"]:
            return variant
    raise ValueError(f"Unsupported GraphAny variant for method={method_name!r}.")


GRAPHANY_SETTINGS = MethodSettings(
    defaults=GRAPHANY_DEFAULTS,
    search_space=(),
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "graphany_checkpoint_path",
            "graphany_checkpoint_sha256",
            "graphany_checkpoint_cache_dir",
        }
    ),
)


def apply_graphany_defaults(args: Any) -> Any:
    variant = graphany_variant_from_method_name(getattr(args, "method", "graphany_arxiv"))
    args.graphany_variant = variant
    GRAPHANY_SETTINGS.apply_defaults(args)
    args.graphany_feat_channels = _as_channel_tuple(
        args.graphany_feat_channels, name="graphany_feat_channels"
    )
    args.graphany_pred_channels = _as_channel_tuple(
        args.graphany_pred_channels, name="graphany_pred_channels"
    )
    args.hp_search_space = GRAPHANY_SETTINGS.resolve_search_space(args)
    return args


RGVT_DEFAULTS = {
    "rgvt_adj_max_hop": 2,
    "rgvt_vt_depth": 2,
    "rgvt_max_depth": 8,
    "rgvt_depth": None,
    "rgvt_predictor_type": "mlp",
    "predictor_lr": 0.005,
    "predictor_weight_decay": 0.0,
    "predictor_max_epochs": 2500,
    "predictor_patience": 200,
}


def _rgvt_search_space(args: Any) -> tuple[SearchDimension, ...]:
    return (
        SearchDimension("rgvt_depth", "choice", values=tuple(range(1, args.rgvt_max_depth + 1))),
    )


RGVT_SETTINGS = MethodSettings(
    defaults=RGVT_DEFAULTS,
    search_space=_rgvt_search_space,
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "rgvt_checkpoint_path",
            "rgvt_checkpoint_sha256",
            "rgvt_checkpoint_cache_dir",
        }
    ),
)


def apply_gvt_defaults(args: Any) -> Any:
    depth_missing = not hasattr(args, "rgvt_depth") or args.rgvt_depth is None
    RGVT_SETTINGS.apply_defaults(args)
    max_depth = max(1, int(getattr(args, "rgvt_max_depth", 8)))
    args.rgvt_max_depth = max_depth
    if depth_missing:
        args.rgvt_depth = max_depth
    else:
        depth = int(args.rgvt_depth)
        if depth < 1 or depth > max_depth:
            raise ValueError(
                f"rgvt_depth must be in [1, rgvt_max_depth], got {depth} with max_depth={max_depth}."
            )
        args.rgvt_depth = depth
    args.rgvt_adj_max_hop = int(getattr(args, "rgvt_adj_max_hop", 2))
    args.rgvt_vt_depth = int(getattr(args, "rgvt_vt_depth", 2))
    args.rgvt_predictor_type = str(getattr(args, "rgvt_predictor_type", "mlp")).strip().lower()
    args.predictor_lr = float(getattr(args, "predictor_lr", 0.005))
    args.predictor_weight_decay = float(getattr(args, "predictor_weight_decay", 0.0))
    args.predictor_max_epochs = int(getattr(args, "predictor_max_epochs", 2500))
    args.predictor_patience = int(getattr(args, "predictor_patience", 200))
    args.hp_search_space = RGVT_SETTINGS.resolve_search_space(args)
    return args


NODE4ALL_DEFAULTS = {
    "node4all_enc_num_layers": 10,
    "node4all_embed_dim": 8,
    "node4all_cgt_hops": 8,
    "node4all_cgt_filters": 1,
    "node4all_cgt_norms": ("sym",),
    "node4all_cgt_use_self_loops": True,
    "node4all_feat_drop": 0.5,
    "node4all_attn_drop": 0.2,
    "node4all_feature_budget": 1_000_000,
    "node4all_predictor_type": "mlp",
    "hidden_dim": 512,
    "predictor_lr": 1e-3,
    "predictor_weight_decay": 0.0,
    "predictor_max_epochs": 2500,
    "predictor_patience": 200,
}


def _node4all_as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    return bool(value)


def _as_norm_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ("sym",)
    if isinstance(value, str):
        items = [item.strip().lower() for item in value.replace(",", " ").split() if item.strip()]
    else:
        items = [str(item).strip().lower() for item in value if str(item).strip()]
    return tuple(items or ("sym",))


NODE4ALL_SETTINGS = MethodSettings(
    defaults=NODE4ALL_DEFAULTS,
    search_space=(),
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "node4all_checkpoint_path",
            "node4all_checkpoint_sha256",
            "node4all_checkpoint_cache_dir",
        }
    ),
)


def apply_node4all_defaults(args: Any) -> Any:
    NODE4ALL_SETTINGS.apply_defaults(args)
    args.node4all_enc_num_layers = int(args.node4all_enc_num_layers)
    args.node4all_embed_dim = int(args.node4all_embed_dim)
    args.node4all_cgt_hops = int(args.node4all_cgt_hops)
    args.node4all_cgt_filters = int(args.node4all_cgt_filters)
    args.node4all_cgt_norms = _as_norm_tuple(args.node4all_cgt_norms)
    args.node4all_cgt_use_self_loops = _node4all_as_bool(args.node4all_cgt_use_self_loops)
    args.node4all_feat_drop = float(args.node4all_feat_drop)
    args.node4all_attn_drop = float(args.node4all_attn_drop)
    args.node4all_feature_budget = int(args.node4all_feature_budget)
    args.node4all_predictor_type = str(args.node4all_predictor_type).strip().lower()
    if args.node4all_predictor_type != "mlp":
        raise ValueError("Node4All v1 supports node4all_predictor_type='mlp' only.")
    args.hidden_dim = int(args.hidden_dim)
    args.predictor_lr = float(args.predictor_lr)
    args.predictor_weight_decay = float(args.predictor_weight_decay)
    args.predictor_max_epochs = int(args.predictor_max_epochs)
    args.predictor_patience = int(args.predictor_patience)
    args.hp_search_space = NODE4ALL_SETTINGS.resolve_search_space(args)
    return args


GRAPHPFN_ICL_DEFAULTS = {
    "graphpfn_amp": True,
    "graphpfn_n_steps": 0,
    "graphpfn_pca_dim": 64,
    "graphpfn_ensemble_n_members": 10,
    "graphpfn_shuffle_features": True,
    "graphpfn_shuffle_targets": True,
    "graphpfn_n_random_features": 8,
    "graphpfn_max_nodes": None,
}

GRAPHPFN_ICL_PCA_SEARCH_VALUES = (64, 0)

GRAPHPFN_ICL_HP_SEARCH_SPACE = (
    SearchDimension("graphpfn_pca_dim", "choice", values=GRAPHPFN_ICL_PCA_SEARCH_VALUES),
)

GRAPHPFN_SETTINGS = MethodSettings(
    defaults=GRAPHPFN_ICL_DEFAULTS,
    search_space=GRAPHPFN_ICL_HP_SEARCH_SPACE,
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "graphpfn_source_path",
            "graphpfn_python_path",
            "graphpfn_checkpoint_path",
            "graphpfn_checkpoint_sha256",
            "graphpfn_checkpoint_cache_dir",
        }
    ),
)


def apply_graphpfn_icl_defaults(args: Any) -> Any:
    GRAPHPFN_SETTINGS.apply_defaults(args)
    args.graphpfn_n_steps = int(getattr(args, "graphpfn_n_steps", 0))
    if int(args.graphpfn_n_steps) != 0:
        raise ValueError("GraphPFN is ICL-only and requires graphpfn_n_steps=0.")
    args.hp_search_space = GRAPHPFN_SETTINGS.resolve_search_space(args)
    return args


G2TFM_ICL_DEFAULTS = {
    "g2tfm_backend": "tabpfnv2",
    "g2tfm_n_epochs": 0,
    "g2tfm_batch_size": 1,
    "g2tfm_epoch_size": 10,
    "g2tfm_min_train_ratio": 0.75,
    "g2tfm_seq_len_pred": 1024,
    "g2tfm_amp": True,
    "g2tfm_num_policy": "standard",
    "g2tfm_graph_encoding_preprocess": "noisy-quantile-normal",
    "g2tfm_lap_pe_k": 14,
    "g2tfm_degree_log": True,
    "g2tfm_pagerank_log": True,
    "g2tfm_nfa_num_modes": ("mean",),
    "g2tfm_pearl_enabled": True,
    "g2tfm_pearl_batch_size": 8,
    "g2tfm_pearl_output_dim": 16,
    "g2tfm_pearl_backbone_type": "BaseGraphBackbone",
    "g2tfm_pearl_conv_name": "gcn",
    "g2tfm_pearl_norm_name": "none",
    "g2tfm_pearl_residual": False,
    "g2tfm_pearl_n_layers": 3,
    "g2tfm_pearl_d_hidden": 512,
    "g2tfm_pearl_dropout": 0.1,
    "g2tfm_pearl_activation": "gelu",
    "g2tfm_patience": 16,
}

G2TFM_SETTINGS = MethodSettings(
    defaults=G2TFM_ICL_DEFAULTS,
    search_space=(),
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "g2tfm_source_path",
            "g2tfm_python_path",
            "g2tfm_classifier_checkpoint_path",
            "g2tfm_classifier_checkpoint_sha256",
            "g2tfm_checkpoint_cache_dir",
        }
    ),
)


def apply_g2tfm_icl_defaults(args: Any) -> Any:
    G2TFM_SETTINGS.apply_defaults(args)
    if str(getattr(args, "g2tfm_backend", "tabpfnv2")).strip().lower() != "tabpfnv2":
        raise ValueError("G2T-FM v1 supports only g2tfm_backend='tabpfnv2'.")
    args.g2tfm_n_epochs = int(getattr(args, "g2tfm_n_epochs", 0))
    if int(args.g2tfm_n_epochs) != 0:
        raise ValueError("G2T-FM is ICL-only and requires g2tfm_n_epochs=0.")
    args.hp_search_space = G2TFM_SETTINGS.resolve_search_space(args)
    return args


NODEPFN_DEFAULTS = {
    "nodepfn_dim_reduction": "tsvd",
    "nodepfn_n_components": 10,
    "nodepfn_svd_algorithm": "randomized",
    "nodepfn_smoothing_steps": 2,
    "nodepfn_n_ensemble": 1,
    "nodepfn_batch_size_inference": 32,
    "nodepfn_epoch": 30,
    "nodepfn_normalize_with_test": True,
    "nodepfn_subsample_features": True,
    "nodepfn_max_nodes": None,
    "nodepfn_use_subprocess": True,
    "nodepfn_subprocess_python": None,
    "nodepfn_subprocess_timeout_sec": 0,
}

NODEPFN_HP_SEARCH_SPACE = (
    SearchDimension("nodepfn_dim_reduction", kind="choice", values=("none", "tsvd")),
    SearchDimension("nodepfn_n_components", kind="choice", values=(10, 15, 20, 25, 50)),
    SearchDimension("nodepfn_svd_algorithm", kind="choice", values=("arpack", "randomized")),
    SearchDimension("nodepfn_smoothing_steps", kind="choice", values=(0, 1, 2, 3, 4)),
    SearchDimension("nodepfn_n_ensemble", kind="choice", values=(1, 4, 8, 16, 32)),
)

NODEPFN_SETTINGS = MethodSettings(
    defaults=NODEPFN_DEFAULTS,
    search_space=NODEPFN_HP_SEARCH_SPACE,
    option_keys=frozenset(
        {
            "foundation_checkpoint_dir",
            "nodepfn_source_path",
            "nodepfn_source_cache_dir",
            "nodepfn_checkpoint_path",
            "nodepfn_checkpoint_sha256",
            "nodepfn_checkpoint_cache_dir",
        }
    ),
)


def apply_nodepfn_defaults(args: Any) -> Any:
    NODEPFN_SETTINGS.apply_defaults(args)
    args.hp_search_space = NODEPFN_SETTINGS.resolve_search_space(args)
    return args


METHOD_SETTINGS = {
    "graphany_arxiv": GRAPHANY_SETTINGS,
    "gvt": RGVT_SETTINGS,
    "node4all": NODE4ALL_SETTINGS,
    "graphpfn": GRAPHPFN_SETTINGS,
    "g2tfm": G2TFM_SETTINGS,
    "nodepfn": NODEPFN_SETTINGS,
}

DEFAULT_APPLIERS = {
    "graphany_arxiv": apply_graphany_defaults,
    "gvt": apply_gvt_defaults,
    "node4all": apply_node4all_defaults,
    "graphpfn": apply_graphpfn_icl_defaults,
    "g2tfm": apply_g2tfm_icl_defaults,
    "nodepfn": apply_nodepfn_defaults,
}
