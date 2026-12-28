# Commit numbers that changed on 2026-12-27

Before the push of 2026-12-27 the server path was removed from 40 result records (`results/residual_warmstart/sensor/eval/w1_DW_*.json`
and `w1_Bf_*.json`): absolute paths became paths relative to the repository. The records entered the history in `c14a749`, which had not
been pushed, so that commit and the 26 after it were written again and have new numbers.

- Nothing else changed: the same files, authors, dates and messages. Only the path strings of these 40 records differ; no number in them does.
- Text and records written earlier keep the **old** numbers: `git_head` in the records of Phases 5 and 6 and in the frozen networks, the
  specs, the RESULTS files, HANDOFF, and two commit messages. Look them up in the left column. The conclusion page has the new ones.
- Earlier commits (up to `f1e5119`) keep their numbers.

| Old | New | Commit |
|---|---|---|
| `c14a749` | `1371cc9` | docs(results): part B - a regressor that starts from W beats W on both datasets; B+f beats it on flowers |
| `1c6250c` | `116e9ae` | docs(spec): ruling 12 - the final design of B_W, before the pilot |
| `38caea2` | `3804524` | docs(results): the pilot of B_W - more accurate than W and W_mix on both datasets, the gate is open |
| `0fc18e9` | `a9a80fe` | feat(sensor): ruling 13 - five runs per method, and the queue of the 27 trainings |
| `5136d42` | `fd0065d` | feat(train): ruling 14 - --sequential_only, three probes whether snapshot training holds the regressors back |
| `f04dc29` | `b5221f9` | docs(spec): the right time and epochs in ruling 14 |
| `9784742` | `12d6778` | feat(sensor): ruling 15 - the probes hold: D_WA is trained on sequential readings only, D_WR keeps its recipe |
| `e81b33b` | `233f3ab` | docs(spec): ruling 15 with the 32 draws of the design - level with the new D_WA on HSI-Drive, ahead on flowers |
| `b9d344c` | `fe9b567` | fix(report): what the spec orders and the text left out - ruling 14's limit and probe numbers, undecided opponents, old cubes, costs |
| `1ae698d` | `a96f0a5` | docs(spec): ruling 16 - the audits before the freeze, and what they add to the report |
| `eba205c` | `6698a29` | results(sensor): the frozen networks of section 4, before the first test cube |
| `d5dfb10` | `21cccaa` | results(sensor): the 1078 records of section 4, scored once from e81b33b |
| `e2c6d0c` | `ea2f7c2` | results(sensor): the report of section 4, taken once |
| `bda9d20` | `c1ca4fa` | docs: results of section 4 of Phase 5, where the diffusion prior does not win, and what four checks correct |
| `3513bd2` | `a187f8e` | docs(page): the conclusion page after Phase 5 - the retrained diffusion model leads on flowers, level on HSI-Drive; earlier comparisons folded |
| `d77f928` | `4802c9c` | docs(spec): Phase 6, one model for three datasets - draft for the user's approval, revised after three reviews; correction to the Phase 4 spec (four trial test patches had been scored) |
| `9ddf1ff` | `f69e382` | feat(p6): the user's approval in the spec; names, paths and file sets of Phase 6 |
| `71b1316` | `af09430` | feat(p6): joint training on three datasets, oral build, fields, cube-mean parts, epoch choice, scoring, report and queue; rulings 1-3 |
| `e88ba02` | `a38480b` | data(p6): the new test cubes of flowers and HSI-Drive (152 + 100), drawn by name before any method runs |
| `61f9124` | `08484e4` | feat(p6): a place per GPU for checks, crashed checks repeated, the queue ends when nothing can run; mirror labels joint runs; rulings 4-7 after the code review |
| `d7b5d35` | `0cc2866` | feat(p6): oral cube-mean parts stopped by the mean over two persons, weighted oral factors, the freeze checks what the epoch was chosen on, report sentences of ruling 6; rulings 8-10 |
| `84e863c` | `792d2af` | docs(p6): ruling 11, the trainings were interrupted once for a server update |
| `854c6b3` | `ab99044` | fix(p6): the freeze recognises a checked run by the loss of its check, not by a file that the training rewrites; ruling 12 |
| `9ebacb3` | `8c25eac` | data(p6): the frozen networks of Phase 6 (54 networks, 8 worlds), before any test cube is scored |
| `bf3f1d8` | `b137c65` | data(p6): the report, taken once, and the 418 records of flowers and HSI-Drive |
| `6efdf1e` | `14676c4` | docs(p6): results: one model for three datasets, neither method established as better, joint training favours the regressor by 1.7 % |
| `7edef31` | `d377fdc` | docs(p6): conclusion page: one model for three kinds of images, two rounds of checks |
