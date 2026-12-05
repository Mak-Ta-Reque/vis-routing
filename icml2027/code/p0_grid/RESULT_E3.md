# E3 result (2026-12-03; P0 jobs 3889600 bf16, 3899411 fp32; out/E3_summary.csv): float32 vs bfloat16, 20 items x 4 settings, group S
| group | RKC bf16/fp32 | RSC b=3 bf16/fp32 | RSC b=1e4 bf16/fp32 | broken b=1e4 bf16/fp32 |
| cm-ref-qsp | 0.41 / 0.41 | 0.88 / 0.89 | 0.18 / 0.23 | 10% / 59% |
| co-ord-out | 0.34 / 0.33 | 0.77 / 0.76 | 0.07 / 0.17 | 8% / 46% |
| cm-ord-last | 0.00 / 0.00 | 0.31 / 0.31 | 0.01 / 0.02 | 1% / 13% |
| co-ref-last | 0.01 / 0.01 | 0.06 / 0.06 | -0.17 / -0.14 | 0% / 6% |
Attention of the steered heads at the last row: beta=3 ~0.21-0.31 on the cell, ~0.69-0.79 on text (both dtypes); beta=1e4 1.00 on
the cell and 0.00 on text in BOTH dtypes. -> The beta=1e4 failure is not a bf16 rounding effect: in float32 the heads are cut off
from the prompt in the same way and steering stays near zero (more broken readouts, not fewer). beta=3 and knockout agree within 0.012.
Note: a bf16 rerun on another GPU differs from the stored bf16 readouts by up to 0.06 at beta=1e4 (unstable regime).
