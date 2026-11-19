"""Synthetic two-zone grid shared by the zone-aware clustering tests.

The synthetic grid has two bidding zones split at x = 9.95:

    zone 1 (west)                      zone 2 (east)
    a3 - a4 - a5      i0 - i1          b3 - b4 - b5      iso
    |    |    |              \\         |    |    |
    a0 - a1 - a2 ------------ \\------- b0 - b1 - b2
                               `-------^ b3

- a2-b0 is the only line across the zone border inside the main grid.
- i0 and i1 lie in zone 1 but connect only to zone 2 (i1-b3, i0-b4),
  so they form an island of the zone-1 partition.
- iso lies in zone 2 and has no line at all.
"""

BUSES = {
    # bus: (x, y, weight)
    "a0": (9.0, 54.0, 10),
    "a1": (9.2, 54.0, 10),
    "a2": (9.4, 54.0, 10),
    "a3": (9.0, 54.3, 10),
    "a4": (9.2, 54.3, 10),
    "a5": (9.4, 54.3, 10),
    "i0": (9.80, 54.40, 1),
    "i1": (9.85, 54.45, 1),
    "b0": (10.2, 54.0, 10),
    "b1": (10.4, 54.0, 10),
    "b2": (10.6, 54.0, 10),
    "b3": (10.2, 54.3, 10),
    "b4": (10.4, 54.3, 10),
    "b5": (10.6, 54.3, 10),
    "iso": (10.5, 54.45, 1),
}

LINES = [
    # (bus0, bus1, s_nom)
    ("a0", "a1", 1000),
    ("a1", "a2", 1000),
    ("a3", "a4", 1000),
    ("a4", "a5", 1000),
    ("a0", "a3", 1000),
    ("a1", "a4", 1000),
    ("a2", "a5", 1000),
    ("b0", "b1", 1000),
    ("b1", "b2", 1000),
    ("b3", "b4", 1000),
    ("b4", "b5", 1000),
    ("b0", "b3", 1000),
    ("b1", "b4", 1000),
    ("b2", "b5", 1000),
    ("a2", "b0", 1000),
    ("i0", "i1", 500),
    ("i1", "b3", 500),
    ("i0", "b4", 200),
]

ZONE_OF = {bus: (1 if x < 9.95 else 2) for bus, (x, _, _) in BUSES.items()}
