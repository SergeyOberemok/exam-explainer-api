"""The game's crate colour of every problem slot, as lower-case hex (`rrggbb`, no `#`).

A copy of the game's palette (`ProblemPaletteColours.cs`, written into
`Assets/UI/PickOne/ProblemPalette.uss`), so what the API and the vault draw for a problem
(the capability map's diagrams) has the colour of its crate. A problem's colour is its slot in
`problem_colours`; this only turns a slot into the hex the game paints it with. A slot's colour
never changes in the game, so this table never changes either; `tests/test_problem_palette.py`
compares it with the game's file when that repository is next to this one.
"""

PALETTE: tuple[str, ...] = (
    "cfe3ff", "ffe7a8", "c9f0dc", "ffd6cc", "e6d6ff", "ffd2e8", "ddf2b0", "ffdcb8",
    "c8ecf0", "eadfcf", "9cc3f5", "f2c85a", "8fdcb5", "f4a896", "c3a6f2", "f2a3c9",
    "b5dc6b", "f5b884", "8fd3db", "cdb999", "6fa6ea", "e0ad2e", "5fc896", "ea8670",
    "a67fe6", "e87db0", "94c63f", "ee9a56", "5dbcc8", "b49c74", "63f7ff", "bda5ba",
    "f0b4fe", "8ef8c1", "a6b86e", "99b6a5", "d0d29d", "3dd7cf", "49d0f5", "f8bbc3",
    "9cacdb", "c3cde9", "da90d4", "e5939f", "c3c55f", "92d284", "d3a286", "d5b4bc",
    "f1e07a", "b8d6c5", "47bcee", "9fa4fc", "afc798", "53e4fb", "f5e9fe", "e2c8b4",
    "cfa761", "b8bbd8", "9dd6fe", "e3c0eb", "5ee8d1", "c3ef95", "f3f690", "d7bb70",
    "f0f1d3", "1fc7bf", "8ff4e0", "95b3c3", "a5c7ba", "c8ffd2", "b7fff9", "b8ad92",
    "e1a3f0", "d2b0da", "82c174", "c0af48", "b0b7ff", "5ad8b1", "d3d570", "98eefd",
    "fea572", "fbb4e2", "a1e293", "f1af5d", "febca5", "fd9fad", "7cb3eb", "f0c781",
    "ccc6fe", "ffe9e2", "c6eabe", "e8e0aa", "b6daae", "e3c4d1", "dcf3ff", "8fc7e2",
    "b4a4d4", "c697e9", "c6a59f", "7bbdaf", "7ac7fc", "d19cb4", "fed898", "20c3d9",
    "e69688", "97b98f", "9bddcf", "b0b27f", "7ee7b2", "fecbf9", "d6fead", "b1d5dc",
    "e98cb9", "7faefd", "ada3e9", "8ed09c", "76e2e7", "aef1bb", "d5e89d", "7dddfb",
    "e4b196", "b5c87d", "64d1d7", "e5abbc", "c5d88d", "dd9f6b", "f38c8d", "d995c2",
)


def hex_of(slot: int) -> str:
    """The slot's colour (`rrggbb`); "" for a problem without a slot (-1). Slots past the
    palette wrap around, as in the game (`ProblemPaletteColours.Hex`)."""
    if slot < 0:
        return ""
    return PALETTE[slot % len(PALETTE)]
