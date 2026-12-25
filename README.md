# pusht-vla

[![arXiv](https://img.shields.io/badge/arXiv-2612.05650-b31b1b.svg)](https://arxiv.org/abs/2612.05650)

From imitation learning to a vision-language-action (VLA) model, on simulated tasks, on a laptop GPU.

**Tasks:** PushT. An agent pushes a T-shaped block into a target pose (2D simulation, from the Diffusion Policy paper).
Second task: ALOHA transfer cube. Two robot arms hand a cube over (3D MuJoCo simulation, from the ACT paper).
**Hardware:** NVIDIA RTX 4060 Laptop GPU (8 GB), WSL2 / Ubuntu 24.04; extra seeds, unfrozen SmolVLA and ALOHA on an
NVIDIA GPU with 48 GB.
**Library:** [Hugging Face LeRobot](https://huggingface.co/docs/lerobot)
**Paper:** *When Does a Small VLA Pay Off? A Controlled Study of SmolVLA, Diffusion Policy and ACT on PushT and
ALOHA*, [arXiv:2612.05650](https://arxiv.org/abs/2612.05650) (v2; v1 covered PushT only). PDF in this repo:
[paper/main.pdf](paper/main.pdf).

![Same SmolVLA model, same PushT start: left, with the training instruction it pushes the T onto the target in 8.6 s; right, with the instruction "PushT-v0" it fails](media/instruction_side_by_side.gif)

## Key findings

A small pretrained VLA (SmolVLA, 450M) against a classic imitation-learning policy (Diffusion Policy,
trained from scratch) on PushT, 100 evaluation episodes per checkpoint, the same start positions for every
policy, up to 3 training seeds.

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
   the collapse (empty 34%, "PushT-v0" 32%, original sentence 42%; 2 seeds); the gain on held-out paraphrases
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
   compression).

![Frozen SmolVLA on ALOHA: training vs. test image resolution](results/figures/aloha_resolution.png)

![Success vs. training cost for the four policies](results/figures/equal_cost.png)

Details per step in [notes/](notes/); every number traces back to [results/summary.csv](results/summary.csv).

## Questions

**When does a VLA pay off?** PushT is a narrow, single-task problem with one fixed instruction, the
setting where a small specialised policy should be strongest. So the questions are:

1. How well does a specialised imitation-learning policy (Diffusion Policy) solve PushT?
2. Does VLA pretraining (SmolVLA, 450M) still pay off on such a task: in success rate, and especially
   when demonstrations are scarce?
3. How robust is each policy to visual perturbations it never saw in training?
4. What does each cost to run on edge-class hardware (laptop GPU vs. CPU)?

## Plan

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

## Setup

**Data.** [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht): 206 human demonstrations,
25,650 frames at 10 Hz. Observation: a 96×96 top-down image and the agent's x, y. Action: the agent's
target x, y, tracked by a PD controller. Details in [notes/01-data.md](notes/01-data.md).

**Policies.**

| Policy | Type | Parameters | Pretrained |
|---|---|---|---|
| Diffusion Policy (ResNet-18 + 1D temporal U-Net, 100 DDPM steps) | classic imitation learning | 263M | no (trained from scratch; the pretrained `lerobot/diffusion_pusht` as reference) |
| SmolVLA (`lerobot/smolvla_base`) | VLA: frozen vision-language backbone + action expert (flow matching, 10 steps) | 450M | yes, fine-tuned |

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

## Reproduce

```bash
# all commands from the repository root
bash setup.sh                         # conda env "lerobot"; run the commands one by one the first time
python scripts/check_env.py           # GPU, LeRobot, PushT simulation
python scripts/explore_data.py        # step 1: plots and images in outputs/

# step 2: pretrained Diffusion Policy, converted to LeRobot 0.7's format
python scripts/migrate_dp.py --pretrained-path lerobot/diffusion_pusht --output-dir outputs/models/diffusion_pusht_migrated

# step 3: fine-tune SmolVLA on all demos (~5 h on an RTX 4060 Laptop)
bash scripts/train_smolvla.sh smolvla_full_s1000 --seed=1000

# step 4: both policies on the same subset (configs/subsets.json, from scripts/make_subsets.py)
bash scripts/run_lowdata.sh A        # 10%; H = 50%

# step 4b: SmolVLA with varied instructions (configs/prompts.json)
bash scripts/run_prompts.sh

# extra training seeds (2000, 3000) for the main configurations, with their evaluations
bash scripts/run_seeds.sh 2000       # equal-time control: see the header of scripts/run_seeds.sh

# SmolVLA with unfrozen weights (needs > 8 GB GPU memory; evaluated like the other SmolVLA runs)
bash scripts/train_smolvla.sh smolvla_fullft_s1000 --seed=1000 --policy.freeze_vision_encoder=false --policy.train_expert_only=false
bash scripts/train_smolvla.sh smolvla_vlmft_s1000 --seed=1000 --policy.freeze_vision_encoder=true --policy.train_expert_only=false
LEROBOT_TRAIN="python scripts/train_smolvla_visionft.py" bash scripts/train_smolvla.sh smolvla_visionft_s1000 --seed=1000 \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=false   # vision encoder + action expert only

# all 100-episode evaluations (skips finished runs), the summary table and the figures
bash scripts/run_evals.sh
python scripts/collect_results.py    # results/summary.csv
python scripts/make_plots.py         # results/figures/
python scripts/stats.py              # significance tests: results/stats.csv
python scripts/latency.py            # step 5: results/latency.json (laptop on AC power)

# step 7: ALOHA transfer cube (48 GB GPU), 3 seeds each (--seed=1000/2000/3000)
bash scripts/train_act_aloha.sh aloha_act_s1000 --seed=1000
bash scripts/train_diffusion_aloha.sh aloha_dp_s1000 --seed=1000
bash scripts/train_diffusion_aloha.sh aloha_dp60k_s1000 --seed=1000 --steps=60000 --save_freq=10000
bash scripts/train_smolvla_aloha.sh aloha_frozen_s1000 --seed=1000
LEROBOT_TRAIN="python scripts/train_smolvla_visionft.py" bash scripts/train_smolvla_aloha.sh aloha_visionft_s1000 \
  --seed=1000 --policy.train_expert_only=true --policy.freeze_vision_encoder=false
LEROBOT_TRAIN="python scripts/train_smolvla_lowres.py" bash scripts/train_smolvla_aloha.sh aloha_frozenlr_s1000 --seed=1000
bash scripts/run_aloha_blur.sh 0 1000          # Gaussian blur at 480x640: training and evaluation
bash scripts/run_aloha_noise.sh 0 1000         # pixel-noise augmentation: training and evaluation
bash scripts/run_aloha_evals.sh                # all ALOHA evaluations (skips finished ones)
bash scripts/run_aloha_crossres.sh 0 1000      # swap training/test resolution
bash scripts/run_aloha_codec.sh 0 1000         # test images through the dataset's AV1 codec
python scripts/encoder_features_aloha.py       # frozen-encoder feature sensitivity and linear probes
python scripts/codec_features_aloha.py         # feature shift caused by the codec
```

Exact package versions are in [requirements-lock.txt](requirements-lock.txt)
(LeRobot 0.7.0, PyTorch 2.15.0 + CUDA 13.2, Python 3.12).

## Layout

```
README.md, READING.md     this page; papers and docs in reading order
setup.sh                  environment setup
requirements-lock.txt     exact package versions
configs/                  experiment definitions: data subsets, instruction variants
scripts/                  everything that runs, by step:
  check_env.py              sanity check: GPU, LeRobot, PushT simulation
  explore_data.py           1: look at one demonstration
  migrate_dp.py             2: convert the pretrained Diffusion Policy to LeRobot 0.7's format
  train_smolvla.sh          3: fine-tune SmolVLA on PushT
  eval_smolvla.py           3: evaluate SmolVLA with a given instruction
  make_subsets.py           4: draw the data subsets
  train_diffusion.sh        4: train Diffusion Policy from scratch
  run_lowdata.sh            4: train both policies on one subset
  train_smolvla_prompts.py  4b: SmolVLA training with varied instructions
  train_smolvla_visionft.py 5: SmolVLA training with only the vision encoder unfrozen
  run_prompts.sh            4b: run it
  run_seeds.sh              4: extra training seeds, with evaluations
  eval_perturbed.py         5: evaluation under visual perturbations (robustness)
  latency.py                5: inference latency and FLOPs per chunk
  run_evals.sh              all 100-episode evaluations
  collect_results.py        gather evaluations into results/summary.csv
  make_plots.py             figures in results/figures/ (incl. the equal-cost figure)
  stats.py                  significance tests for the planned comparisons
  train_*_aloha.sh          7: ACT, Diffusion Policy and SmolVLA on ALOHA transfer cube
  run_aloha_*.sh            7: ALOHA evaluations, resolution swap, codec test, noise augmentation
  lowres_patch.py, blur_patch.py, codec_patch.py, noise_patch.py   7: image changes for the resolution analysis
  encoder_features_aloha.py, codec_features_aloha.py 7: frozen-encoder feature analysis
results/                  summary.csv, per-run metrics and figures behind every number in this README
paper/                    the technical report: LaTeX source, figures, make_arxiv.sh (upload package)
notes/                    my own notes per step
outputs/                  plots, training runs, checkpoints and raw eval output (not committed)
```

## Citation

```bibtex
@misc{patrone2026smallvla,
  title         = {When Does a Small {VLA} Pay Off? A Controlled Study of {SmolVLA} and Diffusion Policy on {PushT}},
  author        = {Patrone, Aniello Raffaele},
  year          = {2026},
  eprint        = {2612.05650},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

Code and notes in this repository: [MIT](LICENSE). LeRobot, the `lerobot/pusht` dataset and the
pretrained models keep their own licenses.

## Limitations

- One simulated 2D task with one small dataset. PushT has a single fixed instruction and 96×96 synthetic
  images, so it does not test what VLAs are built for (language-conditioned, multi-task generalisation);
  the comparison is about pretraining on a narrow task.
- One VLA and one baseline, both with LeRobot's default hyperparameters (no tuning for either).
- "Equal time" refers to one laptop GPU (the ratio of step costs depends on the hardware). Unfrozen
  SmolVLA needs more memory than the 8 GB laptop GPU (vision encoder only: 14.8 GiB at batch 32; trained on
  a 48 GB GPU); the partial-unfreezing variants have one seed each.
- Low-data subsets: one random 10% subset and one 50% subset (nested), not several draws per size.
