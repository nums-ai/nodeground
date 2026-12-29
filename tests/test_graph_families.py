"""Source-corpus metadata and its opt-in weighting diagnostic."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from nodeground.data.catalog import get_node_cls_dataset_registry
from nodeground.dataset_metadata import dataset_metadata


def diagnostic():
    path = Path(__file__).parents[1] / "scripts" / "graph_family_sensitivity.py"
    spec = importlib.util.spec_from_file_location("graph_family_sensitivity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_families_do_not_conflate_unrelated_named_datasets():
    registry = get_node_cls_dataset_registry()
    assert registry.get_graph_family("tag_cora") == registry.get_graph_family("full_cora")
    assert registry.get_graph_family("tag_wikics") == registry.get_graph_family("wiki_cs")
    assert registry.get_graph_family("cornell5") != registry.get_graph_family("cornell")
    assert registry.get_graph_family("wiki") != registry.get_graph_family("wiki_cs")
    assert registry.get_graph_family("amazon_photo") != registry.get_graph_family("amazon_computer")
    with pytest.raises(KeyError):
        registry.get_graph_family("unknown_cora")


def test_released_metadata_has_complete_source_corpus_assignments():
    frame = dataset_metadata()
    assert len(frame) == 51 and frame.graph_family.nunique() == 41
    assert frame.graph_family.notna().all()
    registry = get_node_cls_dataset_registry()
    assert all(registry.get_dataset_entry(r.dataset)["graph_family"] == r.graph_family
               for r in frame.itertuples())


def test_family_weighting_preserves_run_comparisons_but_reduces_repeated_corpora():
    # A wins both feature views of one corpus; B wins a second corpus.
    # Equal entries favors A (mean rank 4/3); equal corpora ties (mean rank 3/2).
    rows = []
    for method in ["a", "b"]:
        for dataset, graph_family, a_wins in [("view1", "shared", True),
                                             ("view2", "shared", True),
                                             ("other", "other", False)]:
            for index in [0, 1]:
                rows.append({"family": "supervised", "method": method, "variant": "default",
                             "dataset": dataset, "graph_family": graph_family, "index": index,
                             "effective_primary_score": .9 if (method == "a") == a_wins else .6})
    frame = pd.DataFrame(rows)
    script = diagnostic()
    entries = script.performance_statistics(frame).set_index("method")
    families = script.performance_statistics(frame, by_family=True).set_index("method")
    assert entries.loc["a", "mean_rank"] == pytest.approx(4 / 3)
    assert families.loc["a", "mean_rank"] == pytest.approx(1.5)
    assert families.loc["b", "mean_rank"] == pytest.approx(1.5)
    assert families.loc["a", "mean_winrate"] == pytest.approx(.5)
    # Scores within entries were not averaged before ranking.
    assert families.loc["a", "improvability_pct"] == pytest.approx(37.5)
