"""Released dataset statistics and shared subgroup assignments."""

import pandas as pd

from .data.catalog import get_node_cls_dataset_registry
from .data.groups import assign_dataset_groups
from .paths import REFERENCE_ROOT
from .integrity import verify_reference


def dataset_metadata():
    """Load and classify the released dataset statistics."""
    verify_reference(("dataset_statistics.csv", "graph_structure_statistics.csv",
                      "alignment_statistics.csv"))
    frame = pd.read_csv(REFERENCE_ROOT / "dataset_statistics.csv")
    frame["graph_family"] = frame.dataset.map(get_node_cls_dataset_registry().get_graph_family)
    for name in ("graph_structure_statistics", "alignment_statistics"):
        other = pd.read_csv(REFERENCE_ROOT / f"{name}.csv")
        frame = frame.merge(
            other[[column for column in other if column == "dataset" or column not in frame]],
            on="dataset", validate="one_to_one",
        )
    groups = pd.DataFrame.from_dict(
        assign_dataset_groups(frame.to_dict("records")), orient="index",
    ).add_prefix("subgroup_")
    return frame.merge(groups, left_on="dataset", right_index=True, validate="one_to_one")


def load_dataset_assignments(datasets: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Return subgroup assignments for the requested datasets in their input order."""
    frame = dataset_metadata().set_index("dataset")
    missing = sorted(set(datasets) - set(frame.index))
    if missing:
        raise RuntimeError(f"Missing dataset statistics for: {missing}")
    columns = [column for column in frame if column.startswith("subgroup_")]
    return {
        dataset: {
            column.removeprefix("subgroup_"): frame.at[dataset, column]
            for column in columns
        }
        for dataset in datasets
    }
