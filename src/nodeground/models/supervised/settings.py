"""Authoritative Supervised defaults and ordered search spaces (no model imports)."""

from nodeground.models.settings import MethodSettings
from nodeground.runtime.hparam_search import SearchDimension
from nodeground.training.node_classification.constants import (
    SHARED_TRAINING_HP_DEFAULTS,
    SHARED_TRAINING_HP_SEARCH_SPACE,
)
from nodeground.training.node_classification.settings import node_classification_settings

APPNP_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.5,
    "appnp_k": 10,
    "appnp_alpha": 0.1,
    "appnp_drop": 0.0,
}

APPNP_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("appnp_k", kind="choice", values=(5, 10, 20)),
    SearchDimension("appnp_alpha", kind="choice", values=(0.1, 0.2, 0.5)),
    SearchDimension("appnp_drop", kind="choice", values=(0.0, 0.3, 0.5)),
)

APPNP_SETTINGS = node_classification_settings(APPNP_DEFAULTS, APPNP_HP_SEARCH_SPACE)

FAGCN_DEFAULTS = {
    "hidden_dim": 32,
    "feat_drop": 0.5,
    "num_layers": 2,
    "fagcn_eps": 0.3,
    "fagcn_edge_drop": 0.5,
}

FAGCN_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(32, 64, 128)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 3, 4)),
    SearchDimension("fagcn_eps", kind="choice", values=(0.1, 0.2, 0.3, 0.5)),
    SearchDimension("fagcn_edge_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
)

FAGCN_SETTINGS = node_classification_settings(FAGCN_DEFAULTS, FAGCN_HP_SEARCH_SPACE)

GAT_DEFAULTS = {
    "hidden_dim": 64,
    "num_heads": 1,
    "feat_drop": 0.5,
    "attn_drop": 0.2,
    "num_layers": 2,
    "norm_type": "none",
    "use_residual": False,
    "use_pre_transform": False,
}

GAT_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("num_heads", kind="choice", values=(1, 4)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("attn_drop", kind="choice", values=(0.0, 0.2)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_residual", kind="choice", values=(False, True)),
    SearchDimension("use_pre_transform", kind="choice", values=(False, True)),
)

GAT_SETTINGS = node_classification_settings(GAT_DEFAULTS, GAT_HP_SEARCH_SPACE)

GATV2_DEFAULTS = {
    "hidden_dim": 64,
    "num_heads": 1,
    "feat_drop": 0.5,
    "attn_drop": 0.2,
    "num_layers": 2,
    "norm_type": "none",
    "use_residual": False,
    "use_pre_transform": False,
}

GATV2_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("num_heads", kind="choice", values=(1, 4)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("attn_drop", kind="choice", values=(0.0, 0.2)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_residual", kind="choice", values=(False, True)),
    SearchDimension("use_pre_transform", kind="choice", values=(False, True)),
)

GATV2_SETTINGS = node_classification_settings(GATV2_DEFAULTS, GATV2_HP_SEARCH_SPACE)

GCN_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.5,
    "num_layers": 2,
    "norm_type": "none",
    "use_residual": False,
    "use_pre_transform": False,
}

GCN_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_residual", kind="choice", values=(False, True)),
    SearchDimension("use_pre_transform", kind="choice", values=(False, True)),
)

GCN_SETTINGS = node_classification_settings(GCN_DEFAULTS, GCN_HP_SEARCH_SPACE)

GCN2_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.6,
    "num_layers": 16,
    "gcn2_alpha": 0.1,
    "gcn2_theta": 0.5,
    "gcn2_shared_weights": True,
    "norm_type": "none",
    "use_residual": False,
    "use_pre_transform": False,
}

GCN2_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(4, 8, 16, 32)),
    SearchDimension("gcn2_alpha", kind="choice", values=(0.1, 0.2, 0.5)),
    SearchDimension("gcn2_theta", kind="choice", values=(0.5, 1.0, 1.5)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_residual", kind="choice", values=(False, True)),
    SearchDimension("use_pre_transform", kind="choice", values=(False, True)),
)

GCN2_SETTINGS = node_classification_settings(GCN2_DEFAULTS, GCN2_HP_SEARCH_SPACE)

GPRGNN_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.5,
    "prop_drop": 0.0,
    "gpr_k": 10,
    "gpr_alpha": 0.1,
    "gpr_init": "ppr",
}

GPRGNN_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("prop_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("gpr_k", kind="choice", values=(5, 10, 15, 20)),
    SearchDimension("gpr_alpha", kind="choice", values=(0.1, 0.2, 0.5, 0.9)),
    SearchDimension("gpr_init", kind="choice", values=("ppr", "sgc", "random")),
)

GPRGNN_SETTINGS = node_classification_settings(GPRGNN_DEFAULTS, GPRGNN_HP_SEARCH_SPACE)

GRAPHSAGE_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.5,
    "num_layers": 2,
    "norm_type": "none",
    "use_residual": False,
    "use_pre_transform": False,
}

GRAPHSAGE_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_residual", kind="choice", values=(False, True)),
    SearchDimension("use_pre_transform", kind="choice", values=(False, True)),
)

GRAPHSAGE_SETTINGS = node_classification_settings(GRAPHSAGE_DEFAULTS, GRAPHSAGE_HP_SEARCH_SPACE)

LINKX_DEFAULTS = {
    "hidden_dim": 32,
    "feat_drop": 0.5,
    "num_layers": 2,
    "linkx_num_adj_layers": 1,
    "linkx_num_feat_layers": 1,
}

LINKX_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(32, 64, 128)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 3)),
    SearchDimension("linkx_num_adj_layers", kind="choice", values=(1, 2)),
    SearchDimension("linkx_num_feat_layers", kind="choice", values=(1, 2)),
)

LINKX_SETTINGS = node_classification_settings(LINKX_DEFAULTS, LINKX_HP_SEARCH_SPACE)

MLP_DEFAULTS = {
    "hidden_dim": 64,
    "feat_drop": 0.5,
    "num_layers": 2,
    "norm_type": "none",
    "use_identity_skip": False,
}

MLP_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.3, 0.5, 0.7)),
    SearchDimension("num_layers", kind="choice", values=(1, 2, 3, 4)),
    SearchDimension("norm_type", kind="choice", values=("none", "layernorm")),
    SearchDimension("use_identity_skip", kind="choice", values=(False, True)),
)

MLP_SETTINGS = node_classification_settings(MLP_DEFAULTS, MLP_HP_SEARCH_SPACE)

NAGPHORMER_DEFAULTS = {
    "hidden_dim": 512,
    "nagphormer_hops": 7,
    "nagphormer_num_layers": 1,
    "nagphormer_num_heads": 8,
    "nagphormer_dropout": 0.1,
    "nagphormer_attention_dropout": 0.1,
    "nagphormer_pe_dim": 15,
    "nagphormer_batch_size": 2000,
    "predictor_lr": 0.001,
    "nagphormer_end_lr": 0.0001,
    "nagphormer_warmup_updates": 400,
    "nagphormer_tot_updates": 1000,
    "predictor_weight_decay": 1e-5,
    "predictor_max_epochs": 2000,
    "predictor_patience": 50,
}

NAGPHORMER_HP_SEARCH_SPACE = (
    SearchDimension("nagphormer_num_layers", kind="choice", values=tuple(range(1, 6))),
    SearchDimension("hidden_dim", kind="choice", values=(128, 256, 512)),
    SearchDimension("nagphormer_hops", kind="choice", values=tuple(range(2, 21))),
    SearchDimension("predictor_lr", kind="choice", values=(1e-3, 5e-3, 1e-4)),
    SearchDimension("predictor_weight_decay", kind="choice", values=(1e-4, 5e-4, 1e-5)),
    SearchDimension("nagphormer_dropout", kind="choice", values=(0.1, 0.3, 0.5)),
)

NAGPHORMER_SETTINGS = MethodSettings(
    defaults=NAGPHORMER_DEFAULTS,
    search_space=NAGPHORMER_HP_SEARCH_SPACE,
)

NODEFORMER_DEFAULTS = {
    "hidden_dim": 32,
    "nodeformer_num_layers": 2,
    "nodeformer_num_heads": 4,
    "nodeformer_dropout": 0.0,
    "nodeformer_m": 30,
    "nodeformer_k": 10,
    "nodeformer_tau": 0.25,
    "nodeformer_lamda": 1.0,
    "nodeformer_rb_order": 2,
    "nodeformer_rb_trans": "sigmoid",
    "nodeformer_use_gumbel": True,
    "nodeformer_use_residual": True,
    "nodeformer_use_layernorm": True,
    "nodeformer_use_act": False,
    "nodeformer_use_jk": False,
    "predictor_lr": 1e-3,
    "predictor_weight_decay": 5e-3,
}

NODEFORMER_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(32, 64, 128)),
    SearchDimension("nodeformer_num_layers", kind="choice", values=(2, 3)),
    SearchDimension("nodeformer_num_heads", kind="choice", values=(1, 2, 4)),
    SearchDimension("nodeformer_dropout", kind="choice", values=(0.0, 0.3, 0.5)),
    SearchDimension("nodeformer_m", kind="choice", values=(30, 50)),
    SearchDimension("nodeformer_k", kind="choice", values=(5, 10)),
    SearchDimension("nodeformer_lamda", kind="choice", values=(0.01, 0.1, 1.0)),
    SearchDimension("nodeformer_rb_order", kind="choice", values=(1, 2, 3)),
    SearchDimension("nodeformer_rb_trans", kind="choice", values=("sigmoid", "identity")),
    SearchDimension("nodeformer_use_act", kind="choice", values=(False, True)),
    SearchDimension("nodeformer_use_jk", kind="choice", values=(False, True)),
    SearchDimension("predictor_lr", kind="choice", values=(1e-5, 1e-4, 1e-3, 1e-2)),
    SearchDimension("predictor_weight_decay", kind="choice", values=(0.0, 5e-4, 5e-3, 5e-2)),
)

NODEFORMER_TRAINING_HP_SEARCH_SPACE = NODEFORMER_HP_SEARCH_SPACE + tuple(
    dim
    for dim in SHARED_TRAINING_HP_SEARCH_SPACE
    if str(dim.name) in {"predictor_max_epochs", "predictor_patience"}
)

NODEFORMER_SETTINGS = MethodSettings(
    defaults={
        **NODEFORMER_DEFAULTS,
        **{
            key: SHARED_TRAINING_HP_DEFAULTS[key]
            for key in ("predictor_max_epochs", "predictor_patience")
        },
    },
    search_space=NODEFORMER_TRAINING_HP_SEARCH_SPACE,
)

POLYNORMER_DEFAULTS = {
    "hidden_dim": 64,
    "polynormer_local_layers": 7,
    "polynormer_global_layers": 2,
    "polynormer_num_heads": 1,
    "polynormer_beta": -1.0,
    "polynormer_in_dropout": 0.15,
    "polynormer_dropout": 0.5,
    "polynormer_global_dropout": 0.5,
    "polynormer_pre_ln": False,
    "polynormer_local_epochs": 100,
    "predictor_lr": 1e-3,
    "predictor_weight_decay": 5e-4,
}

POLYNORMER_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("polynormer_local_layers", kind="choice", values=(5, 7, 10)),
    SearchDimension("polynormer_global_layers", kind="choice", values=(1, 2, 3, 4)),
    SearchDimension("polynormer_num_heads", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("polynormer_beta", kind="choice", values=(-1.0, 0.1, 0.5, 0.9)),
    SearchDimension("polynormer_in_dropout", kind="choice", values=(0.0, 0.15, 0.2, 0.5)),
    SearchDimension("polynormer_dropout", kind="choice", values=(0.2, 0.3, 0.5, 0.7)),
    SearchDimension("polynormer_global_dropout", kind="choice", values=(0.3, 0.5)),
    SearchDimension("polynormer_pre_ln", kind="choice", values=(False, True)),
    SearchDimension("polynormer_local_epochs", kind="choice", values=(100, 200)),
    SearchDimension("predictor_lr", kind="choice", values=(3e-5, 5e-4, 1e-3)),
    SearchDimension("predictor_weight_decay", kind="choice", values=(0.0, 5e-5, 5e-4)),
)

POLYNORMER_TRAINING_HP_SEARCH_SPACE = POLYNORMER_HP_SEARCH_SPACE + tuple(
    dim
    for dim in SHARED_TRAINING_HP_SEARCH_SPACE
    if str(dim.name) in {"predictor_max_epochs", "predictor_patience"}
)

POLYNORMER_SETTINGS = MethodSettings(
    defaults={
        **POLYNORMER_DEFAULTS,
        **{
            key: SHARED_TRAINING_HP_DEFAULTS[key]
            for key in ("predictor_max_epochs", "predictor_patience")
        },
    },
    search_space=POLYNORMER_TRAINING_HP_SEARCH_SPACE,
)

SGC_DEFAULTS = {
    "feat_drop": 0.0,
    "sgc_k": 2,
}

SGC_HP_SEARCH_SPACE = (
    SearchDimension("feat_drop", kind="choice", values=(0.0, 0.2, 0.5)),
    SearchDimension("sgc_k", kind="choice", values=(1, 2, 3, 4, 5, 6, 7, 8)),
)

SGC_SETTINGS = node_classification_settings(SGC_DEFAULTS, SGC_HP_SEARCH_SPACE)

SGFORMER_DEFAULTS = {
    "hidden_dim": 64,
    "graph_weight": 0.5,
    "sgformer_trans_num_layers": 1,
    "sgformer_trans_num_heads": 1,
    "sgformer_trans_dropout": 0.0,
    "sgformer_gnn_num_layers": 2,
    "sgformer_gnn_dropout": 0.0,
    "sgformer_gnn_use_init": False,
    "sgformer_aggregate": "add",
    "sgformer_use_graph": True,
}

SGFORMER_HP_SEARCH_SPACE = (
    SearchDimension("hidden_dim", kind="choice", values=(64, 128, 256, 512)),
    SearchDimension("graph_weight", kind="choice", values=(0.5, 0.8)),
    SearchDimension("sgformer_trans_dropout", kind="choice", values=(0.0, 0.3, 0.5)),
    SearchDimension("sgformer_gnn_dropout", kind="choice", values=(0.0, 0.3, 0.5)),
    SearchDimension("sgformer_gnn_num_layers", kind="choice", values=(1, 2, 4, 8)),
    SearchDimension("sgformer_gnn_use_init", kind="choice", values=(False, True)),
)

SGFORMER_SETTINGS = node_classification_settings(SGFORMER_DEFAULTS, SGFORMER_HP_SEARCH_SPACE)

METHOD_SETTINGS = {
    "appnp": APPNP_SETTINGS,
    "fagcn": FAGCN_SETTINGS,
    "gat": GAT_SETTINGS,
    "gatv2": GATV2_SETTINGS,
    "gcn": GCN_SETTINGS,
    "gcn2": GCN2_SETTINGS,
    "gprgnn": GPRGNN_SETTINGS,
    "graphsage": GRAPHSAGE_SETTINGS,
    "linkx": LINKX_SETTINGS,
    "mlp": MLP_SETTINGS,
    "nagphormer": NAGPHORMER_SETTINGS,
    "nodeformer": NODEFORMER_SETTINGS,
    "polynormer": POLYNORMER_SETTINGS,
    "sgc": SGC_SETTINGS,
    "sgformer": SGFORMER_SETTINGS,
}
