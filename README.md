# pusht-vla

[![arXiv](https://img.shields.io/badge/arXiv-2612.05650-b31b1b.svg)](https://arxiv.org/abs/2612.05650)

**When does a small pretrained vision-language-action model (VLA) pay off against a classic imitation-learning policy
trained from scratch?** We compare SmolVLA (450M) with Diffusion Policy and ACT on two simulated tasks, with up to 4
training seeds, the same evaluation start positions for every policy and paired significance tests.

**Paper:** *When Does a Small VLA Pay Off? A Controlled Study of SmolVLA, Diffusion Policy and ACT on PushT and
ALOHA*, [arXiv:2612.05650](https://arxiv.org/abs/2612.05650) (v1 covered PushT only; this repo has the newer version, submitted as v3). PDF in this repo:
[paper/main.pdf](paper/main.pdf).

![Same SmolVLA model, same PushT start: left, with the training instruction it pushes the T onto the target in 8.6 s; right, with the instruction "PushT-v0" it fails](media/instruction_side_by_side.gif)

## Key findings

- **Who wins depends on what you hold equal, and on whether SmolVLA's vision encoder is adapted.** At equal
  training steps SmolVLA wins clearly on PushT (42% vs. 10%). At equal training cost it is SmolVLA with the vision
  encoder unfrozen 68%, Diffusion Policy 60%, SmolVLA with its default frozen recipe 45% (gaps not significant), and
  ACT 33%: the policy built for ALOHA, level with the best there, is the weakest on PushT (38% with a shorter
  chunk).
- **Pretraining needs a minimum of data.** From ~100 demos SmolVLA pulls ahead (33% vs. 12%); with 21 demos every
  variant fails (2-4%).
- **An uninformative instruction is load-bearing.** Every PushT demo has the same sentence, yet SmolVLA drops from
  42% to 0-1% without it (GIF above). Training with paraphrases and some empty instructions fixes the collapse.
- **Whether the frozen vision encoder suffices depends on the images, not on the VLA.** On PushT's 96×96 synthetic
  images it is the bottleneck (and collapses under pixel noise: 0-2%). On ALOHA's rendered 3D scenes the frozen
  recipe already matches ACT (74% vs. 75%), and **blurring the input gives +15 points (89%)**: at full resolution the
  frozen features react more to faint pixel noise than to the robot's motion. Any width from 1.25 to 5 px gives
  +11 to +15 points, and the blurred model is also more robust to pixel noise (67% vs. 45%). On a second ALOHA task
  (insertion) the same blur points the same way, 16% → 23%, but not significantly with 3 seeds. The same blur rule on
  PushT changes nothing (44% vs. 42%, as predicted): there is no fine detail to remove.

Also in [RESULTS.md](RESULTS.md): inference settings (chunk length, sampler steps), latency on laptop GPU and CPU
(only Diffusion Policy with DDIM runs in real time on 4 CPU threads), robustness to dark and noisy images on both
tasks (the unfrozen encoder is the most robust on both; ACT collapses under noise on ALOHA, 75% → 13%).

## Main results

Success (%), 100 evaluation episodes per run, the same start positions for every policy; mean ± standard deviation
over training seeds (number in brackets).

| Policy | PushT, equal steps (20k) | PushT, equal cost (~140k DP steps) | ALOHA transfer cube |
|---|---|---|---|
| Diffusion Policy, from scratch | 10 ± 4 (3) | 60 ± 7 (4) | 67 ± 4 (3) |
| ACT, from scratch | 4 ± 6 (3) | 33 ± 8 (3) | 75 ± 5 (3) |
| SmolVLA, frozen (default recipe) | 42 ± 3 (3) | 45 ± 6 (3) | 74 ± 1 (3) |
| SmolVLA, vision encoder unfrozen | **68 ± 5** (4) | **68 ± 5** (4) | 76 ± 1 (3) |
| SmolVLA, frozen, input blurred | 44 ± 2 (3) | 47 ± 6 (3) | **89 ± 2** (3) |

Equal cost: one SmolVLA step costs 3.8× a Diffusion Policy step (6.7× with the vision encoder unfrozen), so the
column compares Diffusion Policy at 140k steps, frozen SmolVLA at 40k, unfrozen SmolVLA at 20k and ACT at 200k (one
ACT step costs 0.76×; ACT executes 8 of its 100 predicted actions, like the other PushT policies). ALOHA: SmolVLA
20k steps, ACT 100k, Diffusion Policy 40k (about the same training time). Blur: Gaussian, in training and
evaluation, σ = 2.5 px at ALOHA's 480×640 and the same rule scaled to PushT's 96×96 (0.375 px). Significance tests, data scaling,
instruction tests, latency and all ablations: **[RESULTS.md](RESULTS.md)**.

![Success vs. training cost for the five policies](results/figures/equal_cost.png)

Follow-up: [vla-listen](https://github.com/nellopai/vla-listen) tests whether SmolVLA understands its instruction
when the instruction actually matters (LIBERO-Goal).

## Setup

**PushT** ([`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht)): an agent pushes a T-shaped block into
a target pose (2D simulation, from the Diffusion Policy paper). 206 human demonstrations, 25,650 frames at 10 Hz;
observation: a 96×96 top-down image and the agent's x, y; action: the agent's target x, y. One fixed instruction.
Details in [notes/01-data.md](notes/01-data.md).
**ALOHA transfer cube**: two robot arms hand a cube over (3D MuJoCo simulation, from the ACT paper). 50 human
demonstrations, 480×640 top camera, 14 joints, 50 Hz.

**Policies** (LeRobot's default hyperparameters for all):

| Policy | Type | Parameters | Pretrained |
|---|---|---|---|
| Diffusion Policy (ResNet-18 + 1D temporal U-Net, 100 DDPM steps) | classic imitation learning | 263M | no |
| ACT (ResNet-18 + transformer, chunks of 100 actions) | classic imitation learning | 52M | no |
| SmolVLA (`lerobot/smolvla_base`) | VLA: vision-language backbone + action expert (flow matching, 10 steps); default recipe trains only the action expert | 450M | yes, fine-tuned |

**Hardware:** NVIDIA RTX 4060 Laptop GPU (8 GB), WSL2 / Ubuntu 24.04; extra seeds, unfrozen SmolVLA and ALOHA on an
NVIDIA GPU with 48 GB. **Library:** [Hugging Face LeRobot](https://huggingface.co/docs/lerobot) 0.7.0.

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

# ACT and blurred frozen SmolVLA on PushT (48 GB GPU), training and evaluations, 3 seeds each
bash scripts/run_pusht_act.sh 0 1000           # ACT, 200k steps; evaluated at 20k/100k/200k
bash scripts/run_pusht_blur.sh 0 1000 20k      # blur sigma 0.375 px; also 40k (equal cost)
CHUNK=16 bash scripts/run_pusht_act.sh 0 1000  # ACT with a 16-action chunk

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
BLUR_SIGMA=5 bash scripts/run_aloha_blur.sh 0 1000   # blur-width sweep (1.25 and 5 px)
bash scripts/run_aloha_perturb.sh 0 1000       # main-table models under dark and noisy test images
bash scripts/run_aloha_insertion.sh 0 frozenblur 1000   # second ALOHA task (insertion): frozen / frozenblur / act_official
python scripts/encoder_features_aloha.py       # frozen-encoder feature sensitivity and linear probes
python scripts/codec_features_aloha.py         # feature shift caused by the codec
```

Exact package versions are in [requirements-lock.txt](requirements-lock.txt)
(LeRobot 0.7.0, PyTorch 2.15.0 + CUDA 13.2, Python 3.12).

## Layout

```
README.md, READING.md     this page; papers and docs in reading order
RESULTS.md                all findings in full, protocol, tables, significance, latency, ALOHA analyses
media/                    GIF at the top of this page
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
  train_act_pusht.sh, run_pusht_act.sh, run_pusht_blur.sh   ACT and blurred frozen SmolVLA on PushT
  train_*_aloha.sh          7: ACT, Diffusion Policy and SmolVLA on ALOHA transfer cube
  run_aloha_*.sh            7: ALOHA evaluations, resolution swap, codec test, noise augmentation, blur sweep,
                               test-time perturbations (with eval_perturbed_aloha.py), blur on ALOHA insertion
  lowres_patch.py, blur_patch.py, codec_patch.py, noise_patch.py   7: image changes for the resolution analysis
  encoder_features_aloha.py, codec_features_aloha.py 7: frozen-encoder feature analysis
results/                  summary.csv, per-run metrics and figures behind every number in this README
paper/                    the technical report: LaTeX source, figures, make_arxiv.sh (upload package)
notes/                    my own notes per step
outputs/                  plots, training runs, checkpoints and raw eval output (not committed)
```

## Limitations

- Two simulated tasks with small datasets (206 and 50 demonstrations). PushT has a single fixed instruction and
  ALOHA none that matters, so neither tests what VLAs are built for (language-conditioned, multi-task
  generalisation); the comparison is about pretraining on narrow tasks.
- One VLA and two baselines, all with LeRobot's default hyperparameters (no tuning for any of them). ACT's defaults
  were tuned for ALOHA; on PushT only the number of executed actions was changed (8, as for the other policies),
  plus one control with a 16-action chunk.
- "Equal time" and "equal cost" depend on the hardware (step-cost ratios measured on one GPU each). Unfrozen
  SmolVLA needs more memory than the 8 GB laptop GPU (vision encoder only: 14.8 GiB at batch 32). Unfreezing only
  the language/fusion layers has one seed.
- Low-data subsets: one random 10% subset and one 50% subset (nested), not several draws per size.

## Citation

```bibtex
@misc{patrone2026smallvla,
  title         = {When Does a Small {VLA} Pay Off? A Controlled Study of {SmolVLA}, Diffusion Policy and {ACT} on {PushT} and {ALOHA}},
  author        = {Patrone, Aniello Raffaele},
  year          = {2026},
  eprint        = {2612.05650},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

Code and notes in this repository: [MIT](LICENSE). LeRobot, the datasets and the
pretrained models keep their own licenses.
