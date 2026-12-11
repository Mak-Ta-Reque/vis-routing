# HANDOFF: vis-head ICML 2027 runs (updated 2026-12-11 08:55) -- STATUS: ALL DONE (G5, G2, G1, G9; no jobs running)

**2026-12-06 — follow-up experiments G5, G2, G1 (user OK "yes"). Work happens in worktree
/mnt/abka03/Projects/vis-head/.claude/worktrees/review-response (branch review-response, from icml2027-do-all); THIS file is the
current handoff. Plan + costs: icml2027/NEXT_EXPERIMENTS.md. No Claude in git (memory rule).**
  - G5 DeltaNet positive control: code icml2027/code/e6b/g5.py (modes g5test / g5 in e6b.sbatch, $W/e6b/code). Test 3962963 (resubmitted short: 2 h, 64G) ->
    check $W/e6b/g5_test/check.json (no-op diff ~0, spans > 0) and text/ grid/ outputs -> sbatch e6b.sbatch g5.
  - G2 redundancy: code icml2027/code/g2 ($W/g2/code; sbatch g2.sbatch qwen|gemma|llava|llavak [n_items settings]).
    Tests 3962964-67 (resubmitted short; 2 items, comics_referring_qspan) -> full: sbatch g2.sbatch qwen ; gemma ; llava ; llavak.
  - G1 greedy selection: code icml2027/code/g1 ($W/g1/code). Test 3962968 (resubmitted short; 10 candidates, 2 steps) -> sbatch g1.sbatch search (x2 jobs,
    workers share steps) -> sbatch g1.sbatch eval.

  12-07 01:00 ALL TESTS PASSED (G5 no-op 0.0, spans 9-10 tokens, hooks on 8+24 layers; first items: hiding the asked fact from all
        DeltaNet heads drops recall to 0.002-0.32 vs ~0.99 for another fact -> the write-gate edit is effective. G2 groups and finite
        readouts for qwen/gemma/llava/llavak. G1 step sharing works; full pool = 305 candidates). FULL RUNS submitted: G5 3977793,
        G2 qwen 3977794, gemma 3977795, llava 3977796, llavak 3977797, G1 search 3977798 + 3977799 (then: sbatch g1.sbatch eval).
  12-07 05:05 G5 DONE + collected (logs/g5; collect_g5.py -> icml2027/out/G5_summary.csv; RESULT_G5.md): write-gate edit on all
        DeltaNet heads removes 0.98 (near) / 1.16 (far) of the text-fact deletion effect (softmax 0.93/0.91), but only 0.01 of the
        image-cell effect on grids (softmax 0.45, all 0.62). In paper (App. G hybrid paragraph, App. H, Limitations) + page; commit 68c9c1b.
        G2 running (units done / 156: qwen 49 -> ~11:00, gemma 24 -> ~20:00, llava+llavak 94 of ~444 -> ~14:00).
        G1 search: rkc step 4/24 (~29 min/step, rsc after rkc; ~23 h total, tight vs 24 h limit). QUEUED: follow-on search
        3980726 (afterany 3977798), 3980727 (afterany 3977799); eval 3980728 + 3980729 (afterany both follow-ons). If eval fails
        because step_23 of rsc is missing, resubmit search, then eval. GPUs: all 6 jobs at 84-100% util (A40/A6000 35/46 GB, L40S 16-28 GB).
        NEXT: collect G2 (RI = RKC(S) - RKC(A) - RKC(B) vs random splits P/Q; LLaVA k-sweep) and G1 (greedy vs attention top-k vs random,
        175 test items); RESULT.md each; paper/page as plain statements; Limitations ("redundancy", "published scores, not causal effect").
  12-07 09:00 G2 LLaVA halves (3977796) DONE; synced to logs/g2/llava_1_5_7b; collect: icml2027/code/g2/collect_g2_gridkit.py (env in
        docstring; GRIDKIT_RESULTS=logs/e24/results for LLaVA, logs/e17/results for Gemma) -> out/G2_halves_<model>.csv, G2_ksweep_<model>.csv.
        Scores in raw p units: G2 used the first test items BY ID (split sorts by id), only 30 have stored ceilings -> headline = unit-free
        share (A+B)/S vs random splits. LLaVA preliminary: effects tiny (RKC_S raw 0.00-0.16), shares noisy; strongest groups:
        cm-ref-qsp 0.49 (random splits 0.47-1.07), co-ref-qsp 1.04 (A alone = S). Not in paper yet; wait for Qwen (large effects).
        G2 progress: qwen 118/156 (~11:00), gemma 60/156 (~20:00), llavak 78/288 (~01:45 Dec 8, close to limit) -> follow-on 3983483
        (afterany 3977797). G1 rkc step 12/24 (~29 min/step; rsc next; follow-ons 3980726-27, eval 3980728-29 queued).
  12-07 13:10 G2 QWEN DONE (3977794) + collected (logs/g2/qwen; collect_g2_qwen.py -> out/G2_halves_qwen.csv; RESULT_G2.md):
        q-word/answer groups: halves together give a median 23% of the full knockout (random splits 25%; a random half blocks 8-27% of
        S); steering adds up (median 104%). IN PAPER (Sec 5 howmany, App G "Halves of a group", Limitations redundancy removed; build
        25 pp, 0 overfull/undefined, Conclusion p7) + page (aa3ffc3). Remaining G2: gemma 96/156 (~20:00), llavak ksweep 126/288
        (~02:20 Dec 8; follow-on 3983483). G1 rkc step 20/24 (~30 min/step) -> search end ~03:00 Dec 8 (follow-ons take over).
        GPUs: G1 100% (35/46 GB), gemma 84%, llavak 56% (snapshot).
  12-07 17:00 G1 rkc search DONE (step_23; dev proxy 0.000 at 1 head, 0.16 at 8, 0.25 at 12, 0.37 at 24; heads mostly layers 13-19);
        rsc at step 5/24 (~30 min/step -> ~02:30 Dec 8; follow-ons 3980726-27 take over, then eval 3980728-29). G2 gemma 132/156 (~19:45),
        llavak ksweep 175/288 (~02:15; follow-on 3983483). Nothing new in paper.
  12-07 21:15 G2 GEMMA DONE (3977795) except 1 unit (worker crash at start, triton) -> rerun 3994275 (WORKERS=1, 2 h,
        comics_ordinal_last). Collected 11 settings (logs/g2/gemma4_e4b_it; out/G2_halves_gemma4_e4b_it.csv): random splits give a
        median 63% of full knockout (Qwen 25%); one half often blocks as much as the group. IN PAPER (App G, Sec 5 clause; 26 pp,
        0 overfull/undefined, Conclusion p7) + page. After 3994275: re-run collect for gemma (only last-token setting changes).
        G1 rsc step 13/24 (-> ~02:30, follow-ons take over, then eval). llavak 224/288 (~02:15).
  12-08 01:00 Gemma rerun 3994275 DONE -> G2 Gemma complete (12/12 settings, re-collected; summary unchanged). llavak 274/288
        (~02:00; follow-on 3983483 if needed) -> then collect LLaVA ksweep (collect_g2_gridkit.py llava_1_5_7b). G1 rsc step 21/24
        (search jobs end 02:28/02:41; follow-ons 3980726-27 finish, then eval 3980728-29 on 175 test items) -> collect G1.
  12-08 05:10 G2 COMPLETE (all models; LLaVA ksweep collected, in App G + page: knockout 0 up to 16 heads, 0.10 at 89). G1 search
        DONE (rkc + rsc step_23); eval 3980728 + 3980729 running (28/68 units at 04:53, ~09:00 done) -> NEXT: sync $W/g1/out/eval to
        logs/g1/eval, write collect_g1.py (greedy k8/k24 vs 10 layer-matched random each vs attention top-k of 12 settings; RKC/RSC on
        175 test items; overlap greedy-rkc vs greedy-rsc vs attention groups), RESULT_G1.md, paper (Limitations: "published scores")/page.
  12-08 09:00 Pegasus login1-3 refuse SSH (port 22, 08:53-08:57; outage/maintenance) -> could not check G1 eval (expected done ~09:00).
        Retry at next check; jobs on compute nodes are not affected by a login-node outage.
  12-08 13:00 still refused (login1 192.168.33.114 resolves, port 22 actively refused; own network fine; no notice on pegasus.dfki.de).
        G1 eval status unknown. When back: squeue/sacct 3980728-29 + eval_done/68; resubmit `sbatch g1.sbatch eval` if killed (claims resume).
  12-09 17:20 Pegasus back. G1 eval had COMPLETED 12-08 08:25 (68/68). Synced to logs/g1; collect_g1.py -> out/G1_*.csv; RESULT_G1.md.
        24 heads chosen by knockout effect block 0.41 on 175 held-out grids (best attention top-24 0.23; ~ the 100-head groups); steering
        set 0.87 RSC, blocks nothing; different heads (layers 15-18 vs 19-23). IN PAPER (Sec 5, App G, App H table, Limitations) + page.
        ALL G EXPERIMENTS DONE; nothing running. Cron 67437d75 can be deleted. Branch review-response not pushed (user pushes).

**2026-12-09 23:40 — NEW: G9 object-name heads vs question heads (user: "run an experiment ... just write the object/situation name
as input text and find the head in the input text span, obj-span ... separate question translation heads from direct object heads").**
  Code icml2027/code/g9_objspan (objspan.py, g9.sbatch, SPEC.md; Pegasus $W/g9/code, out $W/g9/out). Strips $W/e24/disc4b/strips.
  Pipeline: test 4028801 (2 h; check $W/g9/out/test/check.json: finite, spans decode to name / "Find the ." / last token) ->
  sbatch g9.sbatch disc (x2) -> sbatch g9.sbatch mean (short) -> sbatch g9.sbatch eval (x2) -> collect (overlaps + RKC/RSC vs random)
  -> RESULT, paper/page as plain statements.
  12-10 00:50 TEST PASSED (6 strips finite; spans: name / " name" / "Find the." / last token "\n"; name tokens read the target more
        than the frame: COCO top-5 sum 4.6-4.8 vs 1.4-2.4). DISC submitted 4030152 + 4030153 (2 x 600 strips, chunks of 25).
  12-10 04:55 DISC DONE (1200 npz; synced to logs/g9/disc). mean 4032871 -> eval 4032872 + 4032873 (afterok). Overlaps
        (collect_g9.py part 1 -> out/G9_overlap.csv): refq_full re-finds published referring-qspan (98/99 of 100, rho 0.999/1.000);
        name-only obj-span shares 84/84 heads with referring-qspan, 91/88 with refq_name, only 65/65 with ordinal-qspan; frame
        "Find the." shares 79/76 with ordinal-qspan; name_last ~ referring_last (87/84). Causal tests pending (eval).
  12-10 05:10 Branch review-response PUSHED to origin (user OK). Mean job was stuck in the queue -> means computed locally from the same
        npz (logs/g9/mean, identical to objspan.py mean) and uploaded to $W/g9/out/mean; cancelled our 4032871-73; EVAL resubmitted
        4032963 + 4032964 (no dependency, time limit lowered to 12 h; ~6-7 h of work). Next: collect_g9.py (part 2 = RKC/RSC), RESULT_G9.md.
  12-10 08:55 eval 4032963 RUNNING (A100 80GB, 4 workers, 70/80 GB, 100%), 20/108 units (found groups first); 4032964 still pending;
        follow-on 4035348 (afterany 4032963, 12 h) since ~12 h of work remain on one job. PRELIM (all S groups done, 199 grids):
        name_span RKC 0.52/0.43 RSC 0.90/0.87 (comics/coco); refq_name 0.49/0.40, 0.87/0.86; refq_frame 0.11/0.08, 0.37/0.28;
        name_last 0.05/0.02, 0.36/0.14; coco name_span random (12/20) max RKC 0.005, RSC 0.075. Paper after randoms complete.
  12-10 12:50 eval 48/108 (4032963 A100 100%, 70/80 GB; ends 17:45 at ~83 units; follow-on 4035348 finishes; 4032964 pending).
        name_span COMPLETE (20 random each): beats all 20 for RKC and RSC in both corpora (p=1/21; random max RKC 0.005, RSC 0.33/0.14).
        Remaining: random groups of name_last, refq_name, refq_frame (10 each per corpus).
  12-10 16:50 eval 76/108; 4032963 ends 17:45 (in-flight units become stale after 1 h, follow-on 4035348 takes them; ~4-5 h).
        COCO randoms nearly done: refq_frame blocks above random (0.08 vs max 0.008) but does NOT steer above random (0.28 vs max 0.39,
        p=0.18); name_last 0.023 vs 0.004, steering p=0.27; refq_name beats 8/8. Comics randoms for these 3 settings pending.
  12-10 20:55 eval 104/108 (4032964 done 20:13; 4032963 TIMEOUT at 12 h cut 4 comics random units, partial items kept). Cancelled
        follow-on 4035348; finishing job 4043166 (WORKERS=2, 1.5 h) PENDING. Collected 104/108 -> RESULT_G9.md, out/G9_*.csv; IN PAPER
        (Sec 5 + App G) and PAGE (b8131d5). NEXT: when 4043166 done, rerun collect_g9.py, confirm numbers (only R of comics name_last /
        refq_frame changes), commit; then G9 DONE -> status done, delete cron 42665052.
  12-11 00:50 4043166 still PENDING (Priority); 104/108. No change.
  12-11 04:50 still PENDING (low fairshare, no start estimate); 104/108. No change.
  12-11 08:55 G9 DONE: 4043166 completed 05:16, 108/108. Final collect -> out/G9_scores.csv, RESULT_G9.md; paper/page statements
        unchanged (comics frame random max 0.47 / 0.007; name_last also does not steer above random, not claimed). Cron 42665052 deleted.

**Owner session (2026-12-01 09:30): ONE session only** = background job b36bd0c3 ("cers-ncs-definitions-lookup"). The old
session 942c2ffc (screen `cers-ncs`) was stopped on the user's request (merge into one session); its transcript is kept and can be
read, but do not resume it in parallel. 4-hourly report cron 1f0329bd at :17 (first run 12:32).
Open user request carried over from 942c2ffc (08:08, unanswered when its limit hit): after "update the server address and folder
for the project in research flow" (done) the user wrote "add to the workspace" -- meaning not yet clarified.
Status 2026-12-02 00:35: E12 FINISHED (1040/1040), synced to logs/e12_coco_caption/full/; collected once with
  icml2027/code/e12_coco_caption/collect.py -> icml2027/out/E12_summary.csv/json (python: /mnt/abka03/.conda/envs/causal-explainer;
  hallucination share fixed 2026-12-02: vs all COCO categories of the photo (categories_present), "orange" excluded as a colour word).
  E26 FINISHED 00:45 (e26-fin2 3882595: base 15, A 12, B 780, C 1380), synced to logs/e26_language/full/; collected once with
  icml2027/code/e26_language/collect.py -> icml2027/out/E26_summary.csv/json. Not in the paper yet (ask user).
  E12/E26 collected.
**2026-12-02 — user: "do all of them" (every item of LIMITATIONS_PLAN.md, optional ones too, paper + git commit).**
Rules kept: spec + test run per experiment; full runs follow when the test checks pass (user OK = "do all"). Code written in this
session's tmp dir, copied to icml2027/code/<exp>/ (SPEC.md, RESULT.md there) and rsynced to Pegasus $W/<exp>/code ($W=/netscratch/kadir/work/vis-head-icml).
Status script for these jobs: icml2027/code/status2.sh (read-only). 4-hourly report cron e6c51732 (session-only).
.34 GPUs 0/2/4/5 are used by the user's sycophancy run (s4_rollback) -> E24 runs on Pegasus.
  DONE: L8 (code/l8/RESULT.md); E12 hallucination fix (out/E12_summary.*, baseline 4.0%); E14 Gemma-4 (code/e14/RESULT.md,
        out/E14_*.csv: hook acts in all 42 layers incl. KV-shared; at 1e4 steered heads 100% on cell, 0% text, format breaks for
        question-word/answer groups).
  P0 grid (code/p0_grid): needs $W/data (COCO val2014 + comics, tar copy running 01:15). Pipeline: cd $W/p0/code;
        sbatch p0.sbatch test  -> check $W/p0/test (T1-T3 in SPEC) -> sbatch p0.sbatch disc ; sbatch p0.sbatch e3
        -> when $W/p0/persample has n400_*_referring_qspan_imgmass + *_ordinal_out files: sbatch p0.sbatch e20.
        E15 collect = session_handoff_2026-09-25/scripts/noise_ceiling.py on logs/persample/qwen3_vl_instruct + new ordinal_out, K=100 and 20.
  P1 grid (code/p1_grid; p1_grid.py e18dip/e18col/e22/e25/e16, p1b_grid.py e19/e23): test 3883184 (all, 2 items) running;
        full: cd $W/p1/code && sbatch p1.sbatch all . E19 full 3883272, E23 full 3883273 (SCRIPT=p1b_grid.py) running.
        E23 mean-ablation reference fixed to all 4 rotations (test showed letter bias) - check first E23 outputs.
  E12 Gemma-4 (code/e12_gemma4): test 3883187 (10 photos, T1-T7) -> cd $W/e12g/code && sbatch e12g.sbatch full -> $W/e12g/full.
  E16 (code/e16): needs strips $W/e24/disc4b (copy from .34 running). cd $W/e16/code && sbatch e16.sbatch 3 (test) -> sbatch
        e16.sbatch 200 -> then cd $W/p1/code && sbatch p1.sbatch e16.
  E17 (code/e17): needs $W/e24/grid_data (copy running). cd $W/e17/code && sbatch e17.sbatch gate 6 -> swap, ksweep.
  E24 (code/e24): needs $W/e24/{disc4b,grid_data,hf} (copy running). cd $W/e24/code && sbatch e24.sbatch test -> disc + screen -> post.
  E11-R (code/e11r): full 3883276 (unchanged E11 runner, --R 10, 4 settings, 7 benchmarks) -> check first rand000.json.
  E21 (code/e21): test 3883277 (2 items, 1 block; checks the 500-draw reproduces heads_r250) -> 4 x sbatch e21.sbatch (nice 100).
  07:45 all tests passed (P1, E12g T1-T7, E21 heads_r500 == heads_r250); data copies done. Submitted: P1 full all 3886262,
        E12g full 3886263, E21 full x4 3886264-67 (nice 100), P0 test 3886268, E16 test 3886269, E17 gate 3886270, E24 test 3886271.
        Running since 02:00: E19 3883272, E23 3883273 (mean-ablation fix verified: balanced over rotations), E11-R 3883276.
        Paper: appendix/F_beyond_grid.tex (E11, L8, E12, E26, E14; tables tab_e11/e12/e26 from icml2027/code/paper/make_tables_doall.py),
        backup draft/legacy/before_do_all_2026-12-02; build 22 pages, 0 undefined, 0 overfull.
  12:30 tests: P0 test OK (T1 imgmass >= box for all heads; E3 fp32 finite, shares sum 1; bf16 rerun vs stored differs <= 0.06 at
        beta 1e4 = other GPU). E17 gate OK (no-op exact; all-heads output swap = gray input). E16 test failed (mm_token_type_ids length;
        fixed, retest 3889592). E24 test failed (gates before screen; order fixed, retest 3889593). Submitted: E17 swap 3889594,
        E17 ksweep 3889595, P0 disc + e3 (see squeue). NEXT: after P0 disc -> sbatch p0.sbatch e20; after E16 test -> sbatch e16.sbatch 200
        -> p1 e16; after E24 test -> disc + screen -> post.
  12:40 E18 DONE + collected (code/p1_grid/RESULT_E18.md): k=50 dip = one compensating head (18.14, rank 41-45 in all 4 qspan
        rankings; removing it restores RKC 0.15->0.30); cm-ord-last steering carried by its top 5 heads (0.25, p=0.09).
  18:15 E19 + E23 DONE + collected (code/p1_grid/RESULT_E19_E23.md). E24 retest failed: strips.json had .34 paths -> rewritten on
        Pegasus (orig kept as strips.json.orig), test resubmitted 3893845. E17 swap 3889594 + ksweep 3889595 running. P0 disc/e3 and E16
        test still queued.
  21:00 E22 DONE + collected (code/p1_grid/RESULT_E22.md). P0 disc/e3, E16 test, E24 test still queued (busy queue).
  12-03 01:00 P0 discovery DONE (3889599). E15 DONE + collected (code/p0_grid/RESULT_E15.md; out/E15_noise_ceiling_k100/k20.csv;
        paper appendix B table + text updated to 12 settings: query-type median 54.6 -> 70.4). E20 eval submitted 3899410.
        E3: bf16 half done; fp32 worker OOMed sharing a 46 GB GPU -> new mode e3fp, resubmitted alone 3899411.
  12-03 05:10 E25 + E3 DONE + collected (code/p1_grid/RESULT_E25.md, code/p0_grid/RESULT_E3.md; paper A_grid: bf16-rounding
        sentence replaced by the E3 result). E17 swap DONE (collect after ksweep). E11-R hit the 24 h limit at 254/280 -> resubmitted
        3902920. E16 test OK -> full discovery 3902923 (then p1 e16). E24 test failed again (LLaVA query-token match) -> launcher
        e24_cli.py with a first-token fallback; retest 3902922. E20 eval running 3899410.
  12-03 06:25 24 h Slurm limit: follow-on jobs queued with --dependency=afterany (resume from claims): E12g 3904126,
        E21 3904127-30, E17 ksweep 3904131. Resubmit again the same way if a job times out with work left.
  12-03 09:15 E20 + E11-R DONE + collected (code/p0_grid/RESULT_E20.md, code/e11r/RESULT.md). E16 discovery done -> E16 eval
        3905979 (p1 e16). E24 test: runs end to end; gates on 4 items fail only random NCS 0.052 > 0.05 -> disc 3905977 + screen 3905978
        submitted; the 12-item gate in "post" decides (SPEC). Follow-ons running: E12g 3904126, E21 3904127-30, E17 ksweep 3889595 (+3904131).
  12-03 12:30 NEW E6b (user: implement the DeltaNet head finding with fixes, do NOT change the headfinder library, and run):
        code/e6b (e6b.py, SPEC.md). Qwen3.5-9B, all 896 heads (8 full x 16 + 24 DeltaNet x 32). Fixes vs headfinder: instance hooks
        (headfinder's module patch is never called: 0 calls, CPU test), exact value-form decomposition (err 2e-7), write-gate edits.
        Weights copying to $W/hf (tar, started 12:15). Pipeline: cd $W/e6b/code; sbatch e6b.sbatch test -> check $W/e6b/test/test/test.json
        (T1 recon err <= 1e-3; T2 no-op exact, knockout target < other) -> sbatch e6b.sbatch disc ; sbatch e6b.sbatch screen -> eval.
  12-03 14:00 E6b test 3908683 OK: decomposition err 0.0035 on real bf16 activations (bf16 limit; 2e-7 in fp32), no-op exact,
        hooks fire (8 full + 24 DeltaNet). Knockout of target with ALL DeltaNet heads: no effect (0.999), all full 0.95, all 0.76 ->
        sanity job 3909342 (DeltaNet hide all image / steer) to see if DeltaNet edits can move answers. Disc 3909343 + screen 3909344
        submitted. Next: when both done -> sbatch e6b.sbatch eval (workers from GPU memory), then collect.
  12-03 16:00 E6b sanity + discovery + screen DONE (code/e6b/RESULT_interim.md: image reaches the answer via the 8 full-attention
        layers; DeltaNet heads read the panel but blocking them does ~nothing). E6b eval 3912591 submitted (212 units). E24 discovery
        + screen DONE -> post 3912592 (headsets k=89, 12-item gate, eval 50 items R=20). E16 eval 26/84.
  12-03 16:55 E24 12-item gate PASSED (validity: NCS+ 0.99, CERS+ 0.45, random NCS 0.028; behavioural cell map 12/12; embedding
        diagnostic 0.56 reported only). LLaVA screen: 106 clean ImageNet grids, eval on 50. E24 eval + E6b eval running.
  12-03 20:50 Follow-ons queued (afterany, resume from claims): E12g 3916900, E21 3916901-04, E6b eval 3916905, E24 evalonly 3916906
        (new mode: eval only, no re-gate), E17 ksweep 3916907. E6b eval: ~23 min per unit (100 items) per worker, 3 workers, 212 units
        -> ~27 h. status2.sh E6b counter fixed.
  12-05 15:30 (after a usage-limit gap) ALL runs finished except 2 E12g chunks (co-ord-qsp S) and 3 E6b units (claims of timed-out
        workers) -> resubmitted 3951799 (E12g, 1 worker) and 3951800 (E6b). Collected: E16 (code/e16/RESULT.md), E24 (code/e24/RESULT.md),
        E17 (code/e17/RESULT.md). E21 outputs syncing to logs/e21 (600k files); collect = code/e21/collect_e21.py (uses
        logs/clean_v3/scores_r250_all12.csv for groups 0-249). Remaining: E21 collect, E12g + E6b collect, paper text, git commit.
  12-05 16:40 E21 DONE + collected (code/e21/RESULT.md): R=500, all 12 knockout groups pass two-sided Holm (p=0.048). Paper:
        appendix/G_further_checks.tex (E3, E11-R, E16-E25) + Limitations rewritten (06_discussion.tex); build 24 pages, Conclusion p7.
        Waiting: E12g 3951799 + E6b 3951800 (queued) -> collect -> E6b appendix paragraph -> git commit (new branch, draft/ + icml2027/).
  12-05 17:30 E6b + E12g collected (near-final; code/e6b/RESULT.md, code/e12_gemma4/RESULT.md) and in the paper (appendix F, G).
        GIT: committed draft/ + icml2027/ on NEW branch icml2027-do-all (0ed7059; repo checkout now on that branch; other uncommitted
        changes untouched; not pushed; raw out/E0, out/E2, out/e8 excluded). Last: E12g 3951799 (co-ord-qsp 2 chunks) + E6b 3951800
        (co-ref-qsp DeltaNet-only, 3 units) queued -> rerun collect_eval.py / e12 collect, update the two numbers, commit.
  12-06 01:00 E12g COMPLETE (co-ord-qsp final: RKC 0.29, RSC 0.73; paper range 0.29-0.48; commit 87250c4). E6b rerun 3951800 OOMed
        (my WORKERS=3 on a 44 GB GPU) -> resubmitted with WORKERS=1 as 3958073 (3 units: coco_referring_qspan delta S + rand00, hybrid rand19).
        After it: rerun code/e6b/collect_eval.py (local copy logs/e6b needs re-sync of eval/), update co-ref-qsp DeltaNet-only number, commit.
  12-06 02:45 ALL DONE. E6b final (all 212 units; DeltaNet-only RKC 0.008, RSC 0.05-0.06; commit 87938b7). No vis-head jobs running.
        4-hourly report cron stopped. Every experiment has code/<exp>/RESULT*.md and out/ summary CSVs; paper appendices F + G and
        Limitations updated; everything committed on branch icml2027-do-all (not pushed; raw out/E0, out/E2, out/e8 not committed).
  Still to do: nothing from the "do all" plan. Open: push/merge branch icml2027-do-all (user decision).

Start Claude in `/mnt/abka03/Projects/vis-head`. Read this file first, then `icml2027/LIMITATIONS_PLAN.md`, `icml2027/CHANGELOG.md`
and the memory index (MEMORY.md). Paper draft: `draft/` (ICML template, main.tex); ResearchFlow paper id a2068d9d3e934de0a4744eb0b48d1c21.

## 1. Rules (from the user; do not break)
- Pegasus: Slurm jobs only, submit from login1, no compute or installs on the login node; files only under
  `/netscratch/kadir/work/vis-head-icml`; never touch the user's other jobs.
- 172.16.32.34: only GPUs 2 and 4, write only under `/mnt/hdd/abka03_data/vis-head/`; the user's own jobs often run there.
  Never use iml-05. The local GPU is often used by the user's other project (causal-explainer); do not disturb it.
- Fill GPUs: workers per GPU from GPU memory (see ~/.claude/CLAUDE.md). Never add container steps to a running job.
- Before any new experiment: write an exact spec, run a test run, fix anything ill-defined, and ask the user before the full run.
- Never overwrite existing code or results; new work goes in new folders. Paper text changes only after the user approves.
- Head counts and strength come from the ablations: k=100 (1-100 ablation), beta=3; knockout -1e4. Head-count claims stay within 1-100.
- Main text <= 8 pages, plain language, no self-criticism outside Limitations. Never ask for, store or search credentials.

## 2. Running jobs (Pegasus) and how to check
- **E12 COCO object captioning, Qwen3-VL-8B** (spec `icml2027/code/e12_coco_caption/SPEC.md` v4): jobs `e12-1..4`
  (3869828-3869831), results `/netscratch/kadir/work/vis-head-icml/e12/out/full/{screen,heads}`; 400 photos, 1,040 head units.
- **E26 language side effects, Qwen3-VL-8B** (spec `icml2027/code/e26_language/SPEC.md` sections 1-7): jobs `e26-1..4`
  (3870155-3870158), results `/netscratch/kadir/work/vis-head-icml/e26/out/full/{base,A,B,C}`; units base 15, A 12, B 780, C 1380.
  KNOWN ISSUE (08:50): worker e26-3870155-w1 died (CUDA OOM, long HotpotQA prompt + photo) holding base chunk 14. The running
  workers use the old code, in which A units wait forever for all base chunks. run.py is fixed (A takes over missing base
  units; sbatch sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments). When B reaches 780 units, the old jobs will sit idle in the
  A wait: then cancel only jobs e26-1..4 (our jobs) and submit ONE job with WORKERS=1:
  `ssh pegasus 'cd /netscratch/kadir/work/vis-head-icml/pegasus && ROOT_TAG=full WORKERS=1 sbatch --export=ALL -J e26-fin e26.sbatch'`
  DONE 2026-12-01 20:15: B stopped at 777/780 (3 B units held by workers that died of CUDA OOM at 09:19/11:59/18:51; old code
  never took them over) and the 4 live old workers sat idle in the A wait (GPU 0%). Cancelled e26-1..4 (3870155-58) and
  submitted e26-fin = job 3879696 (WORKERS=1, fixed run.py: takes over claims older than 1 h, then the missing base chunk and A).
  20:19: e26-fin RUNNING on serv-9223; the missing base chunk was 10 (not 14), now written -> base 15/15. Left: 3 B units, A 12.
- Check: `icml2027/code/status.sh` (read-only: jobs, GPU use, progress counters). Workers resume by themselves (claims; stale
  after 30-60 min). If a job dies, resubmit the same command (it skips finished units):
  `ssh pegasus 'cd /netscratch/kadir/work/vis-head-icml/pegasus && ROOT_TAG=full sbatch --export=ALL -J e12-N e12.sbatch'` (same for e26).

## 3. Next steps (exact)
1. When E12 ends: `rsync -a --exclude claims pegasus:/netscratch/kadir/work/vis-head-icml/e12/out/full/ logs/e12_coco_caption/full/`;
   write `icml2027/code/e12_coco_caption/collect.py` exactly as SPEC.md section 3 (RKC_cap, RSC_cap, knockout/steering rates,
   hallucination share; rank of S among its 10 random groups; bootstrap over targets). Report; ask before adding to the paper.
2. When E26 ends: rsync `e26/out/full` to `logs/e26_language/full/`; write `icml2027/code/e26_language/collect.py` as SPEC.md
   section 4/7 (paired bootstrap of score changes; S vs random groups; HotpotQA bridge/comparison; photo-attach effect).
3. Then: Gemma-4 for E12 only after it passes the same T1/T2 checks; remaining plan items in `icml2027/LIMITATIONS_PLAN.md`
   (E14, E15, E20, E3 small checks; E16-E19, E23-E25). Open user decisions: E11 random groups (user chose none), R=500.

## 4. Key results so far (details in icml2027/out and the ResearchFlow agent log)
- E11 benchmarks (7, leak-free): best setting cm-ref-qsp. Qwen: RSC 0.68, RKC 0.64, steering 72%, knockout 56%
  (out/E11_summary.csv, E11_ci.csv). Gemma-4 (k=29): RSC 0.74, RKC 0.87, steering 73%, knockout 70%; last-token groups 0-3%.
- E10: both scores best at k=100 within 1-100 heads. Draft limited to 1-100 heads (2026-11-30).

## 5. Recurring report (re-create in a new session with a cron every 4 h, e.g. "17 */4 * * *")
Prompt text:
"4-hourly vis-head status report (user request 2026-11-30: 'keep updating every 4h: what is the status, what ran, preliminary
results, how much GPU is utilized'). Read-only check, then a short report: 1. Run /mnt/abka03/Projects/vis-head/icml2027/code/status.sh
(never cancel or change jobs from this report). 2. If E12 or E26 finished, say so and do the collect step in HANDOFF.md section 3
only once. 3. Report in 4 parts: Status, What ran since the last report, Preliminary results (marked preliminary), GPU use
(memory used/total and utilization of each project GPU; 172.16.32.34 GPUs 2/4 may be the user's own jobs). Keep it short."
