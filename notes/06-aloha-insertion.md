# Step 10: does blurring help frozen SmolVLA on a second ALOHA task? (insertion)

Written 2026-12-30 12:45, before any SmolVLA insertion result exists (training runs at step 1-2k of 20k;
only LeRobot's ACT reference checkpoint has been evaluated).

## Question

On ALOHA transfer cube, blurring the input (sigma 2.5 px at 480x640, in training and evaluation) raised frozen
SmolVLA from 74% to 89%. Does this hold on a second task? PushT (96x96) was a predicted null result, not a
replication.

## Setup

- Task: `gym_aloha/AlohaInsertion-v0`, dataset `lerobot/aloha_sim_insertion_human` (50 human demonstrations,
  50 Hz, one 480x640 top camera, as transfer cube). Instruction: "Insert the peg into the socket."
- Policies: frozen SmolVLA (`aloha_ins_frozen_s<seed>`) and frozen SmolVLA with blur
  (`aloha_ins_frozenblur_s<seed>`), seeds 1000/2000/3000. Recipe as on transfer cube: batch 32, 20k steps,
  blur sigma 2.5 px (`scripts/blur_patch.py`), 40 executed actions per chunk.
- Evaluation: 100 episodes, env seeds 1000-1099, episode length 500 steps (the demonstrations' length; LeRobot's
  default is 400).
- Reference: LeRobot's ACT checkpoint `lerobot/act_aloha_sim_insertion_human`: **17%** success, mean highest
  stage 2.09.
- Script: `scripts/run_aloha_insertion.sh`.

## Decision rule (fixed before the results)

- **Primary measure: success rate** (stage 4, peg inserted). Test: blurred vs. frozen, paired hierarchical
  bootstrap over seeds and start positions, as on transfer cube. Prediction: blur helps.
- **Secondary measure: mean highest stage reached** per episode (0-4; the environment's reward:
  1 both grippers touch their object, 2 both objects lifted, 3 peg touches socket, 4 inserted). Always reported.
  Same paired bootstrap.
- The secondary measure decides only if success is below 10% in both conditions (too few successes to test).
- Both tests are added as one new family to `scripts/stats.py` (Holm correction within the family).
- Reported whatever the outcome: a null or negative result on insertion goes into the paper as such.

## Result (2027-01-01)

All six runs finished on 2026-12-30 without errors.

| Seed | Frozen | Frozen + blur |
|---|---|---|
| 1000 | 17 | 22 |
| 2000 | 19 | 22 |
| 3000 | 13 | 25 |
| Mean | 16.3 ± 3.1 | 23.0 ± 1.7 |

- Success >= 10% in both conditions, so the primary measure decides.
- I1 success: **+6.7 points [−1.3, +15.0], p = 0.12, Holm p = 0.24: not significant.**
- I2 mean highest stage: 2.12 vs 2.29, +0.17 [−0.16, +0.50], p = 0.31.
- Episodes per highest stage 0-4 (mean per seed): frozen 25.7 / 10.3 / 7.0 / 40.7 / 16.3, blur 25.0 / 8.0 / 3.3 /
  40.7 / 23.0: the extra successes come mostly from fewer episodes stalling after lifting.
- Reading: same direction as on transfer cube, about half the effect, not significant with three seeds. Reported as
  consistent with the mechanism, not as a replication. No further seeds added (that would be a second look at the
  data).
