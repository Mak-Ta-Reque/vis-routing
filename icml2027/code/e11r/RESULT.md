# E11-R result (2026-12-03; Pegasus 3883276 + 3902920; collect_e11r.py -> out/E11R_summary.csv, E11R_per_set.csv)
10 layer-matched random groups (k=100, both tests) for 4 settings on the 7 E11 benchmarks (50 test items; MathVista 19).
- cm-ref-qsp and co-ord-out beat all 10 random groups on all 7 benchmarks for both RSC and RKC (p = 0.09 everywhere).
  Random groups steer below zero (-0.25 to -0.04) and block 0.00-0.17.
- Last-token groups never steer above random (p 0.27-0.91). Their knockout beats all random groups on 3/7 (cm-ref-last) and 5/7
  (co-ref-last) benchmarks (CountBenchQA 0.27-0.31, Spatial457 0.14-0.19, MMStar 0.19, VAW/CV-Bench small), never on ImageNet.
- Random groups block more on CountBenchQA (mean 0.08-0.17) than elsewhere: counting answers are fragile to any head removal.
