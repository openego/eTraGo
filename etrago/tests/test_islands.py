"""Tasks 4 to 6: island threshold, partition clustering with islands,
attaching islands to the cluster they are wired to."""

import pandas as pd

from .synthetic_grid import ZONE_OF


def zone_buses(buses, zone):
    return buses[[ZONE_OF[b] == zone for b in buses.index]]


MAIN_1 = pd.Index(["a0", "a1", "a2", "a3", "a4", "a5"])
ISLAND = pd.Index(["i0", "i1"])


def test_small_component_becomes_island(weight):
    from etrago.cluster.spatial import _split_islands

    # Zone 1 weighs 62, two clusters: mean 31, threshold 0.5 * 31 = 15.5.
    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 0.5)
    assert [list(c) for c in kept] == [list(MAIN_1)]
    assert [list(c) for c in islands] == [list(ISLAND)]


def test_zero_share_keeps_every_component(weight):
    from etrago.cluster.spatial import _split_islands

    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 0.0)
    assert len(kept) == 2
    assert islands == []


def test_heaviest_component_is_always_kept(weight):
    from etrago.cluster.spatial import _split_islands

    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 100.0)
    assert [list(c) for c in kept] == [list(MAIN_1)]
    assert [list(c) for c in islands] == [list(ISLAND)]


def test_partition_with_island_rule_frees_the_cluster(
    fake_etrago, buses, lines, weight
):
    from etrago.cluster.spatial import _cluster_partition_kmedoids

    busmap, medoids, islands = _cluster_partition_kmedoids(
        fake_etrago,
        zone_buses(buses, 1),
        lines,
        weight,
        n_clusters=2,
        label_offset=0,
        partition_name="zone 1",
        island_min_share=0.5,
    )
    assert set(busmap.index) == set(MAIN_1)
    assert busmap.nunique() == 2
    assert [list(c) for c in islands] == [list(ISLAND)]
