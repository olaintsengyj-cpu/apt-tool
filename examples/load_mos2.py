"""Load the R5100_00391 MoS2 run the same way the original notebooks did.

Run on the laptop through mem-gate (about 1.5 GB peak for 5 M ions):

    python "%USERPROFILE%\\tools\\memgate\\mem_gate.py" run --est 2GB --tag load-mos2 -- ^
        python -I examples\\load_mos2.py "D:\\path\\to\\data"
"""
import sys
from pathlib import Path

import apttool as at

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
df = at.load_apsuite_pair(
    data / "R5100_00391-icf130-250126.CSV",
    data / "R5100_00391-icf100-250126.CSV",
    data / "MoS2-391-250126.RRNG",
    nrows=5_000_000,
)
roi = at.circular_roi(df, tan_max=0.35)
df = df[roi].reset_index(drop=True)
print(df.head())
print(f"{len(df):,} ranged ions inside tan(theta) <= 0.35")
print(at.composition(df, at.read_rrng(data / "MoS2-391-250126.RRNG")).round(2))
