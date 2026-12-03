# Step 4: low-data regime (10% and 50% of the demos)

Hypothesis (README question 2): VLA pretraining pays off most when demonstrations are scarce. On all 206
demos the specialist wins (Diffusion Policy 63% vs. SmolVLA 43%, see [03-smolvla.md](03-smolvla.md)).

## Design (fixed before training)

- **Data:** 21 of 206 episodes drawn at random (`scripts/make_subsets.py`, seed 0, saved in `configs/subsets.json`).
  Two disjoint subsets: **A** (main, 2,436 frames = 9.5%) and **B** (2,660 frames = 10.4%), to check that
  the result doesn't depend on which episodes were drawn. Both policies train on exactly the same subset.
- **Budget:** identical for both, batch 32, 20k steps, checkpoint every 1k, seed 1000 (`scripts/run_lowdata.sh`).
  On 21 episodes one epoch is ~80 steps, so:
  - 2k steps ≈ 25 epochs = the same number of passes as the 100% SmolVLA run;
  - 20k steps ≈ 250 epochs = the same number of samples (compute) as the 100% SmolVLA run.
  Report the whole curve (2k, 5k, 10k, 20k) for both policies; no best-checkpoint selection on the test seeds.
  Caveat: the cosine LR decays over 20k, so the 2k checkpoint is not the same as a run planned for 2k steps.
- **Diffusion Policy from scratch** (`scripts/train_diffusion.sh`), with the architecture of the pretrained
  reference (horizon 16, 8 executed actions, 84×84 crop, GroupNorm, no ImageNet weights). The 100%
  reference stays the pretrained `lerobot/diffusion_pusht` (trained by LeRobot on all demos, 200k steps ×
  batch 64); stated in the paper.
- **Normalisation statistics** come from the full dataset's metadata (LeRobot doesn't recompute them for a
  subset): the same for both policies and as in the 100% runs, but the 10% runs know the action range of
  all 206 demos. One sentence in the method section.
- **Evaluation:** as in step 3, 100 episodes, seeds 1000–1099, SmolVLA with the training instruction and 8
  executed actions.

## Runs

| Run | Status |
|---|---|
| Both policies, subset A (10%) | done 2026-11-26 (DP 68 min, SmolVLA 4.5 h) |
| Both policies, subset H (50%) | done 2026-11-27 (SmolVLA interrupted overnight by Windows sleep, resumed) |
| Diffusion Policy from scratch, all 206 demos, same budget | done 2026-11-27 (control, see below) |
| Diffusion Policy, all 206 demos, 80k steps (equal time) | running 2026-11-30 |
| Seeds 2000 and 3000 for the main runs | running 2026-11-30 |
| Both policies, subset B (10%) | dropped for now (see below) |

## Results: subset A (21 demos)

100 episodes, seeds 1000–1099, 95% Wilson interval, avg. max coverage in brackets.

| Checkpoint | Diffusion Policy | SmolVLA |
|---|---|---|
| 2k | 0% [0–4] (0.11) | 0% [0–4] (0.19) |
| 5k | 0% [0–4] (0.32) | 0% [0–4] (0.22) |
| 10k | 4% [2–10] (0.35) | 0% [0–4] (0.23) |
| 20k | 4% [2–10] (0.38) | 2% [1–7] (0.26) |
| 206 demos (reference) | 63% (0.93), pretrained | 43% (0.90), 20k |

- **Both fail with 21 demos.** Success stays at 0–4%. Coverage shows DP learns a bit more: it moves the T
  toward the target (0.38), SmolVLA barely moves it (0.26).
- **Pretraining does not rescue SmolVLA here.** The hypothesis "the VLA pays off when data is scarce" is
  not supported at 10% on PushT.
- **Overfitting, not too few updates.** The training loss on 21 demos falls to ~0.011 (DP) and ~0.012
  (SmolVLA) by 16k steps; SmolVLA on all 206 demos was still at 0.060. Both memorise the 21 trajectories
  and don't generalise to new start poses. At 2k steps the limit is updates; by 20k it is data.
- The evaluation used the training instruction (checked in `task_descriptions.json`), so this is not the
  instruction bug from step 3.

## Design change: 50% subset instead of subset B

Subset B was meant to show that the result doesn't depend on which episodes were drawn. With both
policies at ~0%, B could only confirm "both fail". A middle point is more informative: **subset H, 103
episodes (50%)**, the first 103 of the same seed-0 permutation, so it contains A and B (nested subsets, as
usual for data-scaling curves). Same budget and evaluation. That gives a curve 21 → 103 → 206 demos, the
place where a pretraining advantage would show if there is one. B stays available if a reviewer asks.

## Results: subset H (103 demos)

| Checkpoint | Diffusion Policy | SmolVLA | SmolVLA, all 206 demos (step 3) |
|---|---|---|---|
| 2k | 0% [0–4] (0.21) | 0% [0–4] (0.25) | – |
| 5k | 0% [0–4] (0.29) | **10%** [6–17] (0.54) | 5% (0.59) |
| 10k | 0% [0–4] (0.52) | **29%** [21–39] (0.67) | 29% (0.75) |
| 20k | 14% [9–22] (0.75) | 22% [15–31] (0.69) | 43% (0.90) |

Success at 20k steps vs. number of demos: 21 → DP 4%, SmolVLA 2%; 103 → DP 14%, SmolVLA 22%;
206 → SmolVLA 43% (DP pretrained 63%, but with 10× the budget, see the control below).

- **With 103 demos, pretraining pays off in speed.** At 5k and 10k steps SmolVLA is clearly ahead (29% vs.
  0% at 10k is far outside chance) and learns about as fast as with all 206 demos.
- **Why DP is slow at first:** its ResNet-18 starts from random weights, so it first has to learn to *see*
  the T and its pose, then how to push. SmolVLA's frozen, pretrained VLM gives useful image features from
  step 0; only the action expert learns. DP's coverage rises steadily (0.21 → 0.75) while success stays
  0% until 10k: success is all-or-nothing at 95% coverage and lags behind.
- **At 20k DP is catching up (seed 1000 only):** 22% vs. 14% is not significant, and DP's coverage is still
  climbing steeply. SmolVLA seemed to peak at 10k (29%) and drop (22%); seeds 2000 and 3000 show that this
  was seed noise, see below.

**Seeds 2000 and 3000 (added 2026-11-30), 20k steps:**

| Policy, 103 demos | Seed 1000 | Seed 2000 | Seed 3000 | Mean ± SD |
|---|---|---|---|---|
| SmolVLA | 22% (0.69) | 41% (0.79) | 37% (0.73) | **33% ± 10** |
| Diffusion Policy | 14% (0.75) | 14% (0.77) | 9% (0.71) | **12% ± 3** |

- SmolVLA's advantage at 103 demos is clear (33% vs. 12%); seed 1000 was the low one.
- No sign of overfitting: seeds 2000/3000 keep improving from 10k to 20k (20% → 41%, 29% → 37%). The
  "peak at 10k" was a single-seed artefact, a good example of why one seed isn't enough.
- SmolVLA's seeds vary more at 103 demos (± 10) than at 206 (± 3).
- **The advantage appears between 21 and 103 demos;** at 21 neither policy works.

**Missing control (queued):** the 206-demo DP number is the pretrained model (200k steps × batch 64, 10×
our budget). Diffusion Policy from scratch on all 206 demos with the same 20k steps fills the curve and
shows whether DP beats SmolVLA on all data at equal compute. Prediction from the "learn to see" argument:
near 0% at 5k as well, but a faster climb than on 103 demos.

## Control: Diffusion Policy from scratch on all 206 demos, same budget

| Checkpoint | DP, 206 demos | DP, 103 demos | SmolVLA, 206 demos |
|---|---|---|---|
| 2k | 0% (0.17) | 0% (0.21) | – |
| 5k | 0% (0.25) | 0% (0.29) | 5% (0.59) |
| 10k | 0% (0.52) | 0% (0.52) | 29% (0.75) |
| 20k | 14% [9–22] (0.74) | 14% [9–22] (0.75) | 43% [34–53] (0.90) |

- Checked that these are different models (different weights, 25,650 vs. 12,603 frames, only 4 of the 14
  successful episodes shared): the identical 14% is a coincidence of the totals.
- **At this budget DP is limited by training, not data:** doubling the demos changes nothing. The prediction
  from the "learn to see" argument held for the first half (0% at 5k), not for "faster climb with more data".
- **At equal steps SmolVLA wins clearly on all data** (43% vs. 14%, p < 0.001). The step 3 comparison (DP
  63% vs. SmolVLA 43%) only holds when DP gets 10× the training.
- Caveat: equal steps ≠ equal compute. A SmolVLA step takes ~4× longer than a DP step on the laptop GPU,
  so a DP run with 80k steps (≈ the same wall-clock time) is the equal-time control.
- The DP run was interrupted at step ~9,600 (it shared the GPU by mistake) and resumed from the step-9k
  checkpoint with optimizer state; the data order after the resume differs from an uninterrupted run.

## Lessons

- Fix the training budget in steps, not epochs: steps are updates; repeating a tiny dataset doesn't
  replace them, and denoising losses see a new noise level per sample anyway.
- Check the training loss against the full-data run: much lower loss on less data = memorisation.
- Never find a process to wait for by searching its name (the search matches itself); write the PID in.
- Before adding jobs to a shared GPU, add up the peak memory of everything that will run at the same time:
  three SmolVLA runs crashed at start (out of memory) next to two vision-encoder fine-tuning runs (~15.5 GB each).
- Keep a long-running Windows laptop on AC and disable sleep on battery too: the SmolVLA run stopped twice
  (78 min and ~9.5 h) because Windows slept; the log shows it as a gap in elapsed time, not an error.
