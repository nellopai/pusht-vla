# Detailed results

Everything behind the summary in the [README](README.md): the findings in full, the evaluation protocol, all
result tables, significance tests, latency and the ALOHA analyses. Details per step in [notes/](notes/); every
number traces back to [results/summary.csv](results/summary.csv), tests to [results/stats.csv](results/stats.csv).

## Questions

**When does a VLA pay off?** PushT is a narrow, single-task problem with one fixed instruction, the
setting where a small specialised policy should be strongest. So the questions were (the ALOHA task, step 7, was added later to test
whether the findings depend on the images):

1. How well does a specialised imitation-learning policy (Diffusion Policy) solve PushT?
2. Does VLA pretraining (SmolVLA, 450M) still pay off on such a task: in success rate, and especially
   when demonstrations are scarce?
3. How robust is each policy to visual perturbations it never saw in training?
4. What does each cost to run on edge-class hardware (laptop GPU vs. CPU)?

## Findings in detail

A small pretrained VLA (SmolVLA, 450M) against a classic imitation-learning policy (Diffusion Policy,
trained from scratch) on PushT, 100 evaluation episodes per checkpoint, the same start positions for every
policy, up to 4 training seeds.

1. **Who wins depends on what you hold equal, and on how SmolVLA is fine-tuned.** At equal training *steps*,
   SmolVLA wins clearly (all 206 demos, 20k steps: **42% ± 3** vs. **10% ± 4**, 3 seeds each). But a SmolVLA
   step costs 3.8× a Diffusion Policy step (6.7× with the vision encoder unfrozen). At equal training *cost*
   (~140k Diffusion-Policy-step equivalents), the ordering is: SmolVLA with the vision encoder unfrozen
   **68% ± 5**, Diffusion Policy **60% ± 7** (4 seeds each), SmolVLA with its default frozen recipe **45% ± 6**
   (3 seeds). Each is at least as good as the next; the gaps (+8, +15 points) are not significant. At ~70k
   equivalents the adapted SmolVLA is also ahead (55%), while Diffusion Policy and frozen SmolVLA are level
   (39% vs. 41%). The frozen recipe plateaus early; Diffusion Policy keeps improving.
2. **Pretraining needs a minimum of data.** At the same budget, SmolVLA pulls ahead from ~100 demos
   (103 demos: **33% ± 10** vs. **12% ± 3**, 3 seeds each; 49% with the vision encoder unfrozen, 1 seed) and
   learns much faster (all demos, 10k steps: 31% vs. 1%). With 21 demos every variant fails (2–4%).
3. **An uninformative instruction is load-bearing.** Every PushT demo has the same sentence, yet SmolVLA
   collapses without it (empty instruction: 0%, the env id "PushT-v0": 1%) and loses ~10 points on
   paraphrases (33% on 4 held-out sentences). Training with 10 paraphrases and 10% empty instructions fixes
   the collapse (empty 35%, "PushT-v0" 32%, original sentence 42%; 2 seeds); the gain on held-out paraphrases
   (40% vs. 33%) is not significant after correction.
4. **Inference settings matter as much as training.** Executing the whole 50-action chunk instead of 8
   drops SmolVLA from 43% to 10%; 5 flow-matching steps instead of 10 cost nothing (43%), 2 steps cost 15
   points.

5. **SmolVLA's frozen vision encoder is the bottleneck, for success and for robustness.** With the default
   recipe (only the action expert trained), SmolVLA collapses under pixel noise (0–2%, 3 seeds) while
   Diffusion Policy is barely affected (49% ± 6); 40% darker images hurt both (~10–13%). Unfreezing only the
   vision encoder (186M trainable parameters, 14.8 GiB GPU memory) gives the best results in the study:
   **68% ± 5** clean (4 seeds), **54% ± 4** dark, **61% ± 9** noisy (3 seeds); unfreezing everything gives about the
   same (65% ± 6, 54%, 57%), unfreezing only the language/fusion layers nothing (38%, 21%, 0%). The pretrained
   vision encoder doesn't transfer to PushT's 96×96 synthetic images until it is adapted.

6. **Inference speed depends on settings more than on architecture.** With its default sampler (100 DDPM
   steps), Diffusion Policy needs 2,017 ms per chunk on the laptop GPU vs. SmolVLA's 685 ms, and misses the
   10 Hz budget (800 ms per 8-action chunk). Tuned, both are fast on the GPU at unchanged success: Diffusion
   Policy with DDIM at 10 steps 212 ms, SmolVLA with 5 flow steps 263 ms. On a 4-thread CPU only Diffusion
   Policy with DDIM runs in real time (530 ms vs. 5.4 s). At batch size 1, FLOPs and parameter counts don't
   predict latency (SmolVLA is launch-bound; Diffusion Policy spends half its GPU time on memory-layout
   conversions).

7. **Second task (ALOHA transfer cube): whether to adapt the encoder depends on the images, not on the VLA.**
   On rendered 3D scenes, SmolVLA's frozen default recipe already matches ACT, the policy built for this task
   (**74% ± 1** vs. **75% ± 5**, 3 seeds each), and unfreezing the vision encoder brings nothing (76% ± 1).
   Diffusion Policy does not catch up at equal cost (67% ± 4). Reducing ALOHA's images to PushT's resolution
   (72×96) does not bring back the PushT problem: the frozen encoder still suffices, so it was the image
   content, not its size. Surprisingly, the frozen recipe is even *better* at low resolution (**89% ± 2**).
   The reason is fine detail, not image size: at full resolution the frozen features react more to faint pixel
   noise than to the robot's motion, while carrying the same task information (linear probe R² 0.88 vs. 0.89).
   **Blurring the 480×640 input (σ = 2.5 px, in training and evaluation) gives the same 89% ± 2** (+15 points,
   significant after correction, planned before the runs). Pixel-noise augmentation does not help (68% ± 3), and
   a mismatch between the dataset's video codec and the simulator's raw frames is ruled out (76% with matched
   compression). The same blur rule scaled to PushT's 96×96 images changes nothing there (44% ± 2 vs. 42% ± 3 at
   20k, 47% ± 6 vs. 45% ± 6 at 40k; predicted before the runs): blur helps only where there is fine detail to remove.
   The gain does not hinge on the chosen width (σ = 1.25 px: 86% ± 3, 5 px: 88% ± 2), and, as predicted, the blurred
   model is also more robust to pixel noise at test time (67% ± 7 vs. 45% ± 3 for the plain frozen recipe, +22 points).
   Under noise the unfrozen encoder is again the most robust (73% ± 2), as on PushT. On a second ALOHA task,
   insertion, the planned blur points the same way (16% ± 3 → 23% ± 2, +7 points) but is not significant with three
   seeds (Holm p = 0.24): consistent with the mechanism, not a replication.

8. **The ALOHA specialist is weak on PushT.** ACT, built for ALOHA and level with the best policies there
   without blur (75% ± 5), is the weakest policy on PushT: 4% ± 6 at equal steps and 33% ± 8 at equal cost (200k
   steps), against Diffusion Policy's 60% ± 7 (+27 points, significant). Like Diffusion Policy it is still improving
   (21% at 100k steps). Executing its default 100-action chunk open-loop fails on PushT (0-2%); it works only with
   re-planning after 8 actions. All runs use LeRobot's default ACT recipe, tuned for ALOHA, not for PushT; with a
   16-action chunk like Diffusion Policy's it does slightly better (38% ± 1 at equal cost) and is still far behind
   (Diffusion Policy +22 points, significant). On ALOHA, ACT collapses under pixel noise (75% → 13%) while
   Diffusion Policy, trained with random crops, is unaffected (67%).

![Frozen SmolVLA on ALOHA: training vs. test image resolution](results/figures/aloha_resolution.png)

![Success vs. training cost for the five policies](results/figures/equal_cost.png)


## Evaluation protocol

Fixed before training, so the comparison is fair:

- **Rollouts in the simulator**, not loss on held-out demonstrations (a low offline loss says little
  because of distribution shift).
- **Success rate:** fraction of episodes where the block covers > 95% of the target at any point.
- **Average maximum coverage:** how close the policy gets, also when it fails. The stored rewards in the
  dataset are not used: no demonstration there reaches the success threshold (see notes/01-data.md).
- **Episodes and seeds:** 100 evaluation episodes with fixed environment seeds (1000–1099), the same
  for every policy, with 95% Wilson confidence intervals. Main configurations trained with 3 seeds
  (1000, 2000, 3000); reported as mean ± standard deviation across seeds.
- **Budget:** batch 32 for all runs; compared at equal training steps (20k) and at equal training time
  on the laptop GPU (Diffusion Policy 80k steps ≈ SmolVLA 20k steps).
- **Data efficiency:** the same metrics after training both policies on the same random 10% (21 episodes)
  and 50% (103 episodes) of the demonstrations, with the same training budget (subsets in
  [configs/subsets.json](configs/subsets.json); the 50% subset contains the 10% one). Reported at fixed
  checkpoints (2k, 5k, 10k, 20k steps), without choosing the best one on the test seeds.
- **Instruction robustness:** SmolVLA tested with the training instruction, 4 held-out paraphrases
  ([configs/prompts.json](configs/prompts.json)), the env id and an empty instruction.
- **Latency:** time per action chunk and per executed action, batch size 1, on the laptop GPU (fp32, bf16)
  and on the CPU limited to 4 threads; FLOPs per chunk as a hardware-independent cost.

## Results

100 episodes per entry, same environment seeds for every policy. Mean ± standard deviation over training
seeds where there are several (number of seeds in brackets); a single run's 95% Wilson interval is about
±9 points.

**Main comparison, all 206 demos**

| Policy | Training | Success rate | Avg. max coverage |
|---|---|---|---|
| SmolVLA, fine-tuned | 20k steps (~4.5 h on the laptop GPU) | **42% ± 3** (3) | 0.87 |
| Diffusion Policy, from scratch | 20k steps (~1.2 h) | 10% ± 4 (3) | 0.74 |
| Diffusion Policy, from scratch | 80k steps (~4.4 h, equal time) | **57% ± 10** (3) | 0.93 |
| SmolVLA, vision encoder and VLM unfrozen | 20k steps | **65% ± 6** (3) | 0.92 |
| SmolVLA, vision encoder unfrozen only | 20k steps | **68% ± 5** (4) | 0.92 |
| Diffusion Policy, from scratch | 140k steps (equal cost to vision-only SmolVLA) | 60% ± 7 (4) | 0.94 |
| SmolVLA, frozen | 40k steps (equal cost) | 45% ± 6 (3) | 0.89 |
| ACT, from scratch (8 of 100 actions executed) | 20k steps | 4% ± 6 (3) | 0.44 |
| ACT, from scratch (8 of 100 actions executed) | 200k steps (equal cost, ≈150k DP-step equivalents) | 33% ± 8 (3) | 0.72 |
| SmolVLA, frozen, images blurred (σ = 0.375 px) | 20k steps | 44% ± 2 (3) | 0.88 |
| SmolVLA, frozen, images blurred (σ = 0.375 px) | 40k steps (equal cost) | 47% ± 6 (3) | 0.88 |
| Diffusion Policy, pretrained `lerobot/diffusion_pusht` | 200k steps × batch 64 | 63% (1) | 0.93 |

**Data scaling, same budget (20k steps, batch 32)**

| Demos | Diffusion Policy | SmolVLA |
|---|---|---|
| 21 (10%) | 4% (1) | 2% (1) |
| 103 (50%) | 12% ± 3 (3) | 33% ± 10 (3) |
| 206 (100%) | 10% ± 4 (3) | 42% ± 3 (3) |

![Success vs. number of demos](results/figures/data_scaling.png)

**SmolVLA: instructions at test time** (all demos, 20k steps)

| Test instruction | Trained on one sentence | Trained with varied instructions |
|---|---|---|
| training sentence | 42% ± 3 (3) | 42% ± 8 (2) |
| 4 held-out paraphrases (mean) | 33% (1) | 40% (2) |
| "PushT-v0" (env id) | 1% (1) | 32% ± 7 (2) |
| empty | 0% (1) | 35% ± 1 (2) |

Details: [notes/04-low-data.md](notes/04-low-data.md), [notes/04b-instructions.md](notes/04b-instructions.md),
[notes/03-smolvla.md](notes/03-smolvla.md), robustness, flow steps and latency: [notes/05-latency.md](notes/05-latency.md).

**Significance** of the planned comparisons ([scripts/stats.py](scripts/stats.py), [results/stats.csv](results/stats.csv)):
hierarchical paired bootstrap over training seeds and the shared start positions (McNemar for single
models), Holm-corrected for 9 comparisons. Significant: equal steps (+32 points), 103 demos (+21),
unfrozen vs. default SmolVLA (+22), robustness to noise (DP +48). Not significant after correction: equal
time on the laptop (DP +15), equal cost ~140k (vision-only SmolVLA vs. DP +8, 4 seeds each; DP vs. frozen SmolVLA +15) and
held-out instructions (+7). DDIM 10 vs. DDPM 100: no detectable difference (−2 points
[−14, +10]).

**ACT and blur on PushT** (added to fill the main table; ACT and blur were first run on ALOHA only). ACT: LeRobot's
default recipe (chunk 100, constant learning rate 1e-5), batch 32, 200k steps; one ACT step costs 0.76× a Diffusion
Policy step (0.055 vs. 0.072 s alone on the 48 GB GPU), so 200k steps ≈ 150k equivalents. Evaluated with 8 executed
actions per chunk like the other PushT policies: 4% ± 6 at 20k, 21% ± 6 at 100k, 33% ± 8 at 200k (3 seeds). With all
100 actions executed (ACT's default; 10 s open-loop at 10 Hz) it fails at every checkpoint (0-2%). Blur: frozen
SmolVLA with ALOHA's blur rule scaled to 96×96 (σ = 2.5 px × 96/640 = 0.375 px), in training and evaluation;
prediction fixed before the runs: no change, since PushT images are already at the resolution the ALOHA filter keeps.
Tests (own family, Holm-corrected for 4 comparisons; earlier results unchanged): DP 140k vs. ACT 200k **+27 points
[+14, +39], p < 0.001**; ACT vs. DP at 20k −6 [−14, +3], n.s.; blur vs. none +1 [−9, +12] at 20k and +2 [−10, +15] at
40k, both p > 0.7 (Holm p = 1). Exploratory: ACT 8 vs. 100 executed actions +31 [+22, +42].

**Latency per action chunk** (batch size 1; laptop RTX 4060 GPU, or CPU limited to 4 threads; one run, all settings)

| Policy | Setting | Success | GFLOPs/chunk | GPU fp32 | CPU 4 threads | Fits 800 ms (10 Hz, 8 actions) |
|---|---|---|---|---|---|---|
| Diffusion Policy | DDPM 100 steps (default) | 63% | 235 | 2,017 ms | 4,565 ms | no |
| Diffusion Policy | DDIM 10 steps | 61% | 25 | 212 ms | 530 ms | GPU and CPU |
| SmolVLA | 10 flow steps (default) | 43% | 358 | 685 ms | 6,236 ms | GPU only |
| SmolVLA | 5 flow steps | 43% | 305 | 263 ms | 5,416 ms | GPU only |

All settings (DDPM/DDIM 50 and 20, 2 flow steps): [notes/05-latency.md](notes/05-latency.md), [results/latency.json](results/latency.json).

**Second task: ALOHA transfer cube** (50 human demonstrations, 480×640 top camera, 14 joints, 50 Hz; 100 episodes
per entry; SmolVLA executes 40 actions per chunk; training cost per run measured alone on the 48 GB GPU)

| Policy | Training | Success rate | Cost per run |
|---|---|---|---|
| ACT, from scratch | 100k steps, batch 8 | 75% ± 5 (3) | 6,700 s |
| ACT, LeRobot reference `lerobot/act_aloha_sim_transfer_cube_human` | 100k steps | 77% (1) | – |
| Diffusion Policy, from scratch | 20k steps | 62% ± 3 (3) | 3,000 s |
| Diffusion Policy, from scratch | 40k / 60k steps (60k-step schedule) | 67% ± 4 / 65% ± 11 (3) | 6,100 / 9,100 s |
| SmolVLA, frozen (default) | 20k steps | **74% ± 1** (3) | 5,500 s |
| SmolVLA, vision encoder unfrozen | 20k steps | **76% ± 1** (3) | 9,600 s |
| SmolVLA, frozen, images at 72×96 | 20k steps | **89% ± 2** (3) | – |
| SmolVLA, vision encoder unfrozen, images at 72×96 | 20k steps | 82% ± 1 (3) | – |
| SmolVLA, frozen, 480×640 blurred (σ = 2.5 px, training and evaluation) | 20k steps | **89% ± 2** (3) | – |
| SmolVLA, frozen, 480×640 + pixel-noise augmentation (training only) | 20k steps | 68% ± 3 (3) | – |

Executing 8 actions per chunk instead of 40 costs SmolVLA 16 points (59% ± 9 frozen, 60% ± 2 unfrozen). The ALOHA
comparisons are a separate family in [scripts/stats.py](scripts/stats.py) (Holm-corrected); the blur and noise
tests were planned before their runs, the low- vs. full-resolution comparison and the codec test were added after
seeing results and are reported as exploratory.

**Follow-up controls** (3 seeds each; own test family, Holm-corrected for 5 comparisons; earlier results unchanged)

*ALOHA under test-time perturbations* (main-table models, 100 episodes each; same strengths as on PushT: brightness
× 0.6, Gaussian pixel noise σ = 25/255; never seen in training). Prediction fixed before the runs: the blur-trained
model is more robust to noise than the plain frozen one.

| Model | Clean | Dark | Pixel noise |
|---|---|---|---|
| ACT (100k) | 75% ± 5 | 74% ± 9 | 13% ± 1 |
| Diffusion Policy (40k, 60k schedule) | 67% ± 4 | 54% ± 6 | 67% ± 5 |
| SmolVLA, frozen | 74% ± 1 | 80% ± 2 | 45% ± 3 |
| SmolVLA, frozen + blur (σ = 2.5 px) | **89% ± 2** | 80% ± 2 | 67% ± 7 |
| SmolVLA, vision encoder unfrozen | 76% ± 1 | 74% ± 1 | **73% ± 2** |

Noise: blur vs. frozen **+22 points [+9, +34], Holm p = 0.003**; unfrozen vs. frozen **+28 [+17, +38], p < 0.001**.
Exploratory: ACT noise vs. clean −62 [−72, −52]; frozen SmolVLA dark vs. clean +6 [−2, +14], n.s.

*Blur width on ALOHA* (frozen SmolVLA, 480×640, blur in training and evaluation, 20k steps):

| σ | none | 1.25 px | 2.5 px (planned) | 5 px |
|---|---|---|---|---|
| Success | 74% ± 1 | 86% ± 3 | 89% ± 2 | 88% ± 2 |

1.25 px vs. none **+11 [+3, +20], p = 0.012**; 5 px vs. none **+14 [+5, +23], p = 0.004**. Most of the gain appears
with the weakest blur and levels off at 86-89%: the planned width sits on a broad plateau.

*ACT on PushT with a 16-action chunk* (predicts 16 actions like Diffusion Policy, executes 8; otherwise as above):

| Chunk | 20k steps | 100k | 200k (equal cost) |
|---|---|---|---|
| 100 (default) | 4% ± 6 | 21% ± 6 | 33% ± 8 |
| 16 | 13% ± 2 | 36% ± 1 | 38% ± 1 |

Diffusion Policy 140k vs. ACT chunk 16 200k **+22 [+11, +33], p = 0.002**; chunk 16 vs. 100 at 200k +5 [−7, +16],
exploratory, n.s.

*Blur on a second ALOHA task: insertion* (`lerobot/aloha_sim_insertion_human`, 50 human demonstrations, 500-step
episodes; frozen SmolVLA, same recipe and blur as on transfer cube; decision rule fixed and pushed before the results,
[notes/06-aloha-insertion.md](notes/06-aloha-insertion.md)):

| | Frozen | Frozen + blur (σ = 2.5 px) | LeRobot ACT checkpoint |
|---|---|---|---|
| Success | 16% ± 3 (17/19/13) | **23% ± 2** (22/22/25) | 17% |
| Mean highest stage (0-4) | 2.12 | 2.29 | 2.09 |

Blur vs. frozen: success +6.7 [−1.3, +15.0], Holm p = 0.24 (primary); highest stage +0.17 [−0.16, +0.50], p = 0.31
(secondary). Same direction as on transfer cube, smaller and not significant with three seeds.

## Steps

| Step | What | Status |
|---|---|---|
| 0 | Setup: WSL2, conda env, LeRobot, run the PushT simulation | done |
| 1 | Look at the data: what is an observation, what is an action | done |
| 2 | Evaluation pipeline, checked with the pretrained Diffusion Policy (`lerobot/diffusion_pusht`) | done |
| 3 | SmolVLA: test run (memory, speed), then fine-tune on all demonstrations | done ([notes](notes/03-smolvla.md)) |
| 4 | Low-data regime: Diffusion Policy and SmolVLA on 10% and 50% of the demonstrations; equal-steps and equal-time controls; 3 training seeds | done ([notes](notes/04-low-data.md)) |
| 4b | Instruction augmentation: fine-tune SmolVLA with varied instructions, test on held-out ones | done ([notes](notes/04b-instructions.md)) |
| 5 | Latency on GPU and CPU (incl. flow-matching steps), robustness to a visual perturbation | done ([notes](notes/05-latency.md)) |
| 6 | Write-up: technical report | done ([paper/](paper/), [arXiv](https://arxiv.org/abs/2612.05650)) |
| 7 | Second task: ALOHA transfer cube (ACT, Diffusion Policy, SmolVLA); image resolution, blur, codec and noise analysis | done |
| 8 | Complete the grid: ACT and blurred frozen SmolVLA on PushT (3 seeds each) | done |
| 9 | Reviewer controls: ALOHA under dark/noisy test images, blur-width sweep, ACT with a 16-action chunk | done |
| 10 | Blur on a second ALOHA task (insertion), decision rule fixed before the runs | done ([notes](notes/06-aloha-insertion.md)) |
