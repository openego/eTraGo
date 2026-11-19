"""Tasks 4 to 6: island threshold, partition clustering with islands,
attaching islands to the cluster they are wired to."""

import pandas as pd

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
