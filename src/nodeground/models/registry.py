"""Registry for benchmark methods."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class MethodSpec:
    """Compact registry entry for one method."""

    canonical_name: str
    display_name: str
    family: str
    description: str
    import_path: str
    class_name: str
    supported_families: Sequence[str] | None = None
    supported_dataset_groups: Sequence[str] | None = None
    supported_datasets: Sequence[str] | None = None
    input_structure: str | None = "graph"

    def load_method_cls(self):
        module = import_module(self.import_path)
        return getattr(module, self.class_name)

    def supports_dataset_name(self, dataset_name: str) -> bool:
        if self.supported_datasets is None:
            return True
        return str(dataset_name) in {str(name) for name in self.supported_datasets}

    def resolved_supported_families(self) -> Sequence[str]:
        return tuple(self.supported_families or ("graph",))

    def resolved_input_structure(self) -> str:
        return str(self.input_structure or "graph")


GRAPH_FAMILIES: tuple[str, ...] = ("graph",)

FAMILY_LABELS = {"supervised": "Supervised", "foundation": "Foundation"}


def family_label(family: str) -> str:
    """Return the reader-facing label without changing the stored family ID."""
    try:
        return FAMILY_LABELS[family]
    except KeyError as exc:
        raise ValueError(f"Unknown method family: {family!r}") from exc


METHOD_SPECS: Sequence[MethodSpec] = (
    MethodSpec(
        canonical_name="gcn",
        display_name="GCN",
        family="supervised",
        description="Supervised GCN on raw node features.",
        import_path="nodeground.models.supervised.gcn",
        class_name="GCNMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="gat",
        display_name="GAT",
        family="supervised",
        description="Supervised GAT on raw node features.",
        import_path="nodeground.models.supervised.gat",
        class_name="GATMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="graphsage",
        display_name="GraphSAGE",
        family="supervised",
        description="Supervised GraphSAGE on raw node features.",
        import_path="nodeground.models.supervised.graphsage",
        class_name="GraphSAGEMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="gatv2",
        display_name="GATv2",
        family="supervised",
        description="Supervised GATv2 on raw node features.",
        import_path="nodeground.models.supervised.gatv2",
        class_name="GATv2Method",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="gcn2",
        display_name="GCNII",
        family="supervised",
        description="GCNII / GCN2 baseline on raw node features.",
        import_path="nodeground.models.supervised.gcn2",
        class_name="GCN2Method",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="gprgnn",
        display_name="GPRGNN",
        family="supervised",
        description="GPRGNN baseline on raw node features.",
        import_path="nodeground.models.supervised.gprgnn",
        class_name="GPRGNNMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="fagcn",
        display_name="FAGCN",
        family="supervised",
        description="Frequency-adaptive graph convolution for heterophilous graphs.",
        import_path="nodeground.models.supervised.fagcn",
        class_name="FAGCNMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="linkx",
        display_name="LINKX",
        family="supervised",
        description="LINKX with separate sparse adjacency and node-feature encoders.",
        import_path="nodeground.models.supervised.linkx",
        class_name="LINKXMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="appnp",
        display_name="APPNP",
        family="supervised",
        description="APPNP baseline on raw node features.",
        import_path="nodeground.models.supervised.appnp",
        class_name="APPNPMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="sgc",
        display_name="SGC",
        family="supervised",
        description="SGC baseline on raw node features.",
        import_path="nodeground.models.supervised.sgc",
        class_name="SGCMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="mlp",
        display_name="MLP",
        family="supervised",
        description="Feature-only MLP baseline on raw node features.",
        import_path="nodeground.models.supervised.mlp",
        class_name="MLPMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="sgformer",
        display_name="SGFormer",
        family="supervised",
        description="SGFormer baseline with linear all-pair attention and graph fusion.",
        import_path="nodeground.models.supervised.sgformer",
        class_name="SGFormerMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="nodeformer",
        display_name="NodeFormer",
        family="supervised",
        description="NodeFormer baseline with kernelized all-pair message passing.",
        import_path="nodeground.models.supervised.nodeformer",
        class_name="NodeFormerMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="polynormer",
        display_name="Polynormer",
        family="supervised",
        description="Polynormer baseline with staged local-to-global attention.",
        import_path="nodeground.models.supervised.polynormer",
        class_name="PolynormerMethod",
        supported_families=GRAPH_FAMILIES,
    ),
    MethodSpec(
        canonical_name="nagphormer",
        display_name="NAGphormer",
        family="supervised",
        description="NAGphormer tokenized graph Transformer with Hop2Token neighborhoods.",
        import_path="nodeground.models.supervised.nagphormer",
        class_name="NAGphormerMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="graphany_arxiv",
        display_name="GraphAny",
        family="foundation",
        description="GraphAny frozen foundation baseline with the official Arxiv checkpoint.",
        import_path="nodeground.models.foundation.graphany",
        class_name="GraphAnyMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="nodepfn",
        display_name="NodePFN",
        family="foundation",
        description="NodePFN frozen foundation baseline with preprocessing hyperparameter search.",
        import_path="nodeground.models.foundation.nodepfn",
        class_name="NodePFNMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="graphpfn",
        display_name="GraphPFN",
        family="foundation",
        description="GraphPFN 1.3 frozen in-context foundation baseline with the official checkpoint.",
        import_path="nodeground.models.foundation.graphpfn",
        class_name="GraphPFNMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="gvt",
        display_name="GVT",
        family="foundation",
        description="Graph View Space / RGVT frozen encoder baseline with predictor adaptation.",
        import_path="nodeground.models.foundation.gvt",
        class_name="GVTMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="node4all",
        display_name="Node4All",
        family="foundation",
        description="Node4All frozen CGT encoder baseline with predictor adaptation.",
        import_path="nodeground.models.foundation.node4all",
        class_name="Node4AllMethod",
        supported_families=("graph",),
    ),
    MethodSpec(
        canonical_name="g2tfm",
        display_name="G2T-FM",
        family="foundation",
        description="G2T-FM TabPFNv2 frozen in-context foundation baseline.",
        import_path="nodeground.models.foundation.g2tfm",
        class_name="G2TFMMethod",
        supported_families=("graph",),
    ),
)


METHOD_NAME_TO_SPEC: dict[str, MethodSpec] = {
    spec.canonical_name: spec
    for spec in METHOD_SPECS
}

METHODS_BY_FAMILY: dict[str, tuple[str, ...]] = {}
for _spec in METHOD_SPECS:
    key = str(_spec.family).strip().lower()
    METHODS_BY_FAMILY.setdefault(key, tuple())
for _family in tuple(METHODS_BY_FAMILY.keys()):
    METHODS_BY_FAMILY[_family] = tuple(
        sorted(
            spec.canonical_name
            for spec in METHOD_SPECS
            if str(spec.family).strip().lower() == _family
        )
    )


def _resolve_method_spec(method_name: str) -> MethodSpec:
    spec = METHOD_NAME_TO_SPEC.get(method_name)
    if spec is not None:
        return spec
    raise ValueError(f"Unsupported method {method_name!r}.")


def get_method_spec(method_name: str) -> MethodSpec:
    return _resolve_method_spec(method_name)


def get_method_specs() -> Sequence[MethodSpec]:
    return METHOD_SPECS


def get_methods_by_family(family: str) -> list[str]:
    return list(METHODS_BY_FAMILY.get(str(family).strip().lower(), ()))


def get_method_family(method_name: str) -> str:
    return _resolve_method_spec(method_name).family


def build_method_from_args(args):
    requested = getattr(args, "method", "gcn")
    spec = _resolve_method_spec(requested)
    method = spec.load_method_cls()(args)
    if not getattr(method, "method_name", None):
        method.method_name = str(spec.canonical_name)
    method.display_name = spec.display_name
    method.method_family = spec.family
    method.supported_families = tuple(spec.resolved_supported_families())
    method.input_structure = str(spec.resolved_input_structure())
    return method


__all__ = [
    "MethodSpec",
    "FAMILY_LABELS",
    "build_method_from_args",
    "get_method_family",
    "get_method_spec",
    "get_method_specs",
    "get_methods_by_family",
    "family_label",
]
