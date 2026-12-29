"""Dataset registry utilities for node classification tasks."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import ClassVar

from nodeground.paths import PACKAGE_ROOT


@lru_cache(maxsize=1)
def tag_file_lock() -> dict:
    """Pinned upstream bytes, separate from the released graph fingerprints."""
    return json.loads((PACKAGE_ROOT / "benchmarks" / "locks" / "tag-files.json").read_text())


def _tag_source(subdir: str, csv_file: str | None = None) -> dict:
    lock = tag_file_lock()
    config = {
        "hf_repo": lock["repo_id"],
        "hf_revision": lock["revision"],
        "hf_subdir": subdir,
        "feature_file": "llmgpt_text-embedding-3-large_x.pt",
    }
    if csv_file:
        return {**config, "format": "csv_neighbors", "csv_file": csv_file}
    return {**config, "format": "processed_data", "processed_file": "processed_data.pt"}


class NodeClsDatasetRegistry:
    """Registry of datasets used by node classification benchmarks."""

    # Families follow loader/TAG corpus provenance, not identical graphs or splits:
    # https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/blob/main/README.md
    # https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.CitationFull.html
    # The v1 lock matches wiki_cs/tag_wikics edges and labels; other members can differ.
    # cornell5 is Facebook100, separate from WebKB Cornell.
    graph_family_members: ClassVar[dict[str, tuple[str, ...]]] = {
        "cora": ("cora", "cora_ml", "full_cora", "tag_cora"),
        "citeseer": ("citeseer", "citation_citeseer", "tag_citeseer"),
        "pubmed": ("pubmed", "tag_pubmed"),
        "webkb_cornell": ("cornell", "tag_cornell"),
        "webkb_texas": ("texas", "tag_texas"),
        "webkb_wisconsin": ("wisconsin", "tag_wisconsin"),
        "wikics": ("wiki_cs", "tag_wikics"),
    }

    source_layouts: ClassVar[dict[str, dict[str, str]]] = {
        "local_raw": {
            "graph_type": "graph",
            "source": "curated",
            "loader": "local_raw",
            "storage": "curated_cache",
        },
        "heterophilous": {
            "graph_type": "graph",
            "source": "heterophilous",
            "loader": "heterophilous",
            "storage": "data_root",
        },
        "pyg": {
            "graph_type": "graph",
            "source": "pyg",
            "loader": "pyg",
            "storage": "data_root",
        },
        "ogb": {
            "graph_type": "graph",
            "source": "ogb",
            "loader": "ogb",
            "storage": "data_root",
        },
        "hf_tag": {
            "graph_type": "graph",
            "source": "hf_tag",
            "loader": "hf_tag",
            "storage": "data_root",
        },
    }

    def __init__(self) -> None:
        self.data_sources: dict[str, dict[str, object]] = {
            "ogb": {
                "ogbn_arxiv": "ogbn-arxiv",
            },
            "local_raw": {
                # The benchmark uses the released 128-dimensional Deezer features.
                "deezer": {
                    "distribution": "local_deezer_npz",
                    "edges_key": "edges",
                    "features_key": "features",
                    "targets_key": "target",
                },
                "facebook_large": {
                    "distribution": "upstream_files",
                    "folder": "facebook_large",
                    "edges": "musae_facebook_edges.csv",
                    "features": "musae_facebook_features.json",
                    "targets": "musae_facebook_target.csv",
                    "target_column": "page_type",
                    "source_revision": "5f901232957b6c9985d750aac48cda39a4b24285",
                    "license": "GPL-3.0",
                    "source_files": [
                        {
                            "path": "musae_facebook_edges.csv",
                            "url": "https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/5f901232957b6c9985d750aac48cda39a4b24285/input/edges/facebook_edges.csv",
                            "size_bytes": 1882610,
                            "sha256": "7c50d8f02a75cc0829577814a1fc14535164daa38d79c3612340c9e9cdbd4022",
                        },
                        {
                            "path": "musae_facebook_features.json",
                            "url": "https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/5f901232957b6c9985d750aac48cda39a4b24285/input/features/facebook.json",
                            "size_bytes": 2088766,
                            "sha256": "ea870537646a93642a0008d38aa9bfeff02018070ba97b1f3f469d9622626436",
                        },
                        {
                            "path": "musae_facebook_target.csv",
                            "url": "https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/5f901232957b6c9985d750aac48cda39a4b24285/input/target/facebook_target.csv",
                            "size_bytes": 1177912,
                            "sha256": "7bd96eafea3c2ca40f44bfa9e73642194696c21e38c7b29ed409c32ad14075cd",
                        },
                        {
                            "path": "LICENSE-MUSAE-GPL-3.0.txt",
                            "url": "https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/5f901232957b6c9985d750aac48cda39a4b24285/LICENSE",
                            "size_bytes": 35149,
                            "sha256": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
                        },
                    ],
                },
                "lastfm_asia": {
                    "distribution": "upstream_files",
                    "folder": "lastfm_asia",
                    "edges": "lastfm_asia_edges.csv",
                    "features": "lastfm_asia_features.json",
                    "targets": "lastfm_asia_target.csv",
                    "target_column": "target",
                    "source_archive": {
                        "url": "https://snap.stanford.edu/data/lastfm_asia.zip",
                        "directory": "lasftm_asia",  # Spelling in the SNAP ZIP.
                        "size_bytes": 6527202,
                        "sha256": "51acb78a923bb223ed6e61be88f91122fb29adca3f07beff7289cafd98601d47",
                    },
                    "source_files": [
                        {
                            "path": "lastfm_asia_edges.csv",
                            "size_bytes": 270447,
                            "sha256": "548eacff61bff564ab5007831fa4a7a30e1a3956075ffd24e43310ed33555842",
                        },
                        {
                            "path": "lastfm_asia_features.json",
                            "size_bytes": 17766120,
                            "sha256": "93fe84c96ffa9f0081ab37085979641062393895925de6c344df0f829c8ed2e7",
                        },
                        {
                            "path": "lastfm_asia_target.csv",
                            "size_bytes": 56482,
                            "sha256": "91f19215f6eca8321feec038bd32900cf13fd4f7e041a9976cf202807c72ac16",
                        },
                    ],
                },
            },
            "hf_tag": {
                "tag_bookchild": _tag_source("bookchild"),
                "tag_bookhis": _tag_source("bookhis"),
                "tag_citeseer": _tag_source("citeseer"),
                "tag_cora": _tag_source("cora"),
                "tag_cornell": _tag_source("cornell", "Cornell.csv"),
                "tag_pubmed": _tag_source("pubmed"),
                "tag_sportsfit": _tag_source("sportsfit"),
                "tag_texas": _tag_source("texas", "Texas.csv"),
                "tag_washington": _tag_source("washington", "Washington.csv"),
                "tag_wikics": _tag_source("wikics"),
                "tag_wisconsin": _tag_source("wisconsin", "Wisconsin.csv"),
            },
            "heterophilous": {
                "actor": "actor",
                "amazon_ratings": "amazon_ratings",
                "chameleon": "chameleon_filtered",
                "cornell": "cornell",
                "squirrel": "squirrel_filtered",
                "texas": "texas_4_classes",
                "wisconsin": "wisconsin",
            },
            "pyg": {
                "amazon_computer": {"class": "Amazon", "name": "Computers"},
                "amazon_photo": {"class": "Amazon", "name": "Photo"},
                "amherst41": {"class": "LINKXDataset", "name": "amherst41"},
                "artnet-exp": {
                    "class": "GraphLandDataset",
                    "name": "artnet-exp",
                    "split": "RL",
                    "to_undirected": False,
                    "root_scope": "source",
                },
                "blogcatalog": {"class": "AttributedGraphDataset", "name": "BlogCatalog"},
                "citation_citeseer": {"class": "CitationFull", "name": "CiteSeer"},
                "cora_ml": {"class": "CitationFull", "name": "Cora_ML"},
                "citeseer": {"class": "Planetoid", "name": "CiteSeer"},
                "city-reviews": {
                    "class": "GraphLandDataset",
                    "name": "city-reviews",
                    "split": "RL",
                    "to_undirected": False,
                    "root_scope": "source",
                },
                "coauthor_cs": {"class": "Coauthor", "name": "CS"},
                "coauthor_physics": {"class": "Coauthor", "name": "Physics"},
                "cornell5": {"class": "LINKXDataset", "name": "cornell5"},
                "cora": {"class": "Planetoid", "name": "Cora"},
                "full_cora": {"class": "CoraFull"},
                "dblp": {"class": "CitationFull", "name": "DBLP"},
                "elliptic_bitcoin": {
                    "class": "EllipticBitcoinDataset",
                    "unlabeled_values": [2],
                },
                "flickr": {"class": "Flickr"},
                "genius": {"class": "LINKXDataset", "name": "genius"},
                "johnshopkins55": {"class": "LINKXDataset", "name": "johnshopkins55"},
                "la": {"class": "CityNetwork", "name": "la"},
                "london": {"class": "CityNetwork", "name": "london"},
                "penn94": {"class": "LINKXDataset", "name": "penn94"},
                "pubmed": {"class": "Planetoid", "name": "PubMed"},
                "reed98": {"class": "LINKXDataset", "name": "reed98"},
                "tolokers-2": {
                    "class": "GraphLandDataset",
                    "name": "tolokers-2",
                    "split": "RL",
                    "to_undirected": False,
                    "root_scope": "source",
                },
                "wiki": {"class": "AttributedGraphDataset", "name": "Wiki"},
                "wiki_cs": {"class": "WikiCS"},
                "paris": {"class": "CityNetwork", "name": "paris"},
                "shanghai": {"class": "CityNetwork", "name": "shanghai"},
            },
        }

        self._dataset_to_loader = {
            str(dataset_name): str(group_name)
            for group_name, group in self.data_sources.items()
            for dataset_name in group
        }
        self._dataset_list = tuple(sorted(self._dataset_to_loader.keys(), key=lambda name: str(name).lower()))
        self._layout_by_group = {str(group_name): dict(layout) for group_name, layout in self.source_layouts.items()}

    def get_dataset_list(self) -> list[str]:
        return list(self._dataset_list)

    def get_dataset_loader(self, dataset_name: str) -> str | None:
        return self._dataset_to_loader.get(str(dataset_name))

    def get_graph_family(self, dataset_name: str) -> str:
        """Return source-corpus membership without changing benchmark weights.

        Unmatched entries remain separate. A family does not assert identical
        graphs or statistical independence.
        """
        if dataset_name not in self._dataset_to_loader:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        for family, members in self.graph_family_members.items():
            if dataset_name in members:
                return family
        return dataset_name

    def get_dataset_entry(self, dataset_name: str) -> dict | None:
        dataset_name = str(dataset_name)
        group_name = self.get_dataset_loader(dataset_name)
        if group_name is None:
            return None
        layout = dict(self._layout_by_group[group_name])
        return {
            **layout,
            "group": group_name,
            "name": dataset_name,
            "graph_family": self.get_graph_family(dataset_name),
            "config": self.data_sources[group_name][dataset_name],
        }


@lru_cache(maxsize=1)
def get_node_cls_dataset_registry() -> NodeClsDatasetRegistry:
    return NodeClsDatasetRegistry()


def get_node_cls_dataset_list() -> list[str]:
    return get_node_cls_dataset_registry().get_dataset_list()


def get_dataset_loader(dataset_name: str) -> str | None:
    return get_node_cls_dataset_registry().get_dataset_loader(dataset_name)


__all__ = [
    "NodeClsDatasetRegistry",
    "get_dataset_loader",
    "get_node_cls_dataset_list",
    "get_node_cls_dataset_registry",
]
