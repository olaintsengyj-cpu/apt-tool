"""Range files: IVAS ``.rrng`` and ORNL ``.rng``.

Both are parsed into one tidy table (``pandas.DataFrame``), one row per range:

    lower, upper   m/n window (Da)
    volume         atomic volume per ion (nm^3), 0 if the file has none
    ion            composition label such as "MoS2" or "Al2O"
    composition    dict element -> count, e.g. {"Mo": 1, "S": 2}
    n_atoms        total atoms in the ion (used for density / "occupied")
    color          hex colour "RRGGBB"
"""

from __future__ import annotations

import os
import re

import pandas as pd

COLUMNS = ["lower", "upper", "volume", "ion", "composition", "n_atoms", "color"]


def _label(comp: dict[str, int]) -> str:
    return "".join(f"{el}{n if n != 1 else ''}" for el, n in comp.items())


def _row(lower: float, upper: float, volume: float, comp: dict[str, int], color: str) -> dict:
    return {
        "lower": lower,
        "upper": upper,
        "volume": volume,
        "ion": _label(comp) if comp else "unknown",
        "composition": comp,
        "n_atoms": sum(comp.values()),
        "color": color.upper(),
    }


def read_rrng(path: str | os.PathLike) -> pd.DataFrame:
    """Read an IVAS / AP Suite ``.rrng`` file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read().replace(",", ".")
    rows = []
    in_ranges = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("["):
            in_ranges = line.lower() == "[ranges]"
            continue
        if not in_ranges or not re.match(r"Range\d+\s*=", line, re.I):
            continue
        body = line.split("=", 1)[1].split()
        lower, upper = float(body[0]), float(body[1])
        volume, color, comp = 0.0, "808080", {}
        for tok in body[2:]:
            key, _, val = tok.partition(":")
            if key.lower() == "vol":
                volume = float(val)
            elif key.lower() == "color":
                color = val
            elif key.lower() == "name":
                continue
            elif val:
                comp[key] = comp.get(key, 0) + int(float(val))
        rows.append(_row(lower, upper, volume, comp, color))
    return _finish(rows)


def read_rng(path: str | os.PathLike) -> pd.DataFrame:
    """Read an ORNL ``.rng`` file.

    The format has no atomic volumes; ``volume`` is 0 and can be filled with
    :func:`apttool.ranging.fill_volumes` or by hand.
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [l.strip() for l in fh.read().replace(",", ".").splitlines() if l.strip() and not l.startswith("#")]
    n_el = int(lines[0].split()[0])
    colors: dict[str, str] = {}
    # element blocks: name line, then "symbol r g b"
    for i in range(n_el):
        parts = lines[2 + 2 * i].split()
        if len(parts) >= 4:
            r, g, b = (int(round(float(v) * 255)) for v in parts[1:4])
            colors[parts[0]] = f"{r:02X}{g:02X}{b:02X}"
    header = next(l for l in lines if l.startswith("-"))
    elements = header.split()[1:]
    rows = []
    for line in lines:
        if not line.startswith("."):
            continue
        parts = line.split()
        lower, upper = float(parts[1]), float(parts[2])
        counts = [int(float(v)) for v in parts[3 : 3 + len(elements)]]
        comp = {el: n for el, n in zip(elements, counts) if n > 0}
        first = next(iter(comp), "")
        rows.append(_row(lower, upper, 0.0, comp, colors.get(first, "808080")))
    return _finish(rows)


def read_ranges(path: str | os.PathLike) -> pd.DataFrame:
    """Dispatch on extension (.rrng or .rng)."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext == ".rrng":
        return read_rrng(path)
    if ext == ".rng":
        return read_rng(path)
    raise ValueError(f"Unknown range file extension {ext!r}")


def _finish(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values("lower", ignore_index=True)
