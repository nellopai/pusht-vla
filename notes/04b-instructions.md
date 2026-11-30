# Step 4b: instruction augmentation

Question: SmolVLA fine-tuned on PushT collapses with an empty or unexpected instruction (step 3: training
sentence 43%, held-out paraphrases 33% on average, "PushT-v0" 1%, empty 0%). Every PushT demo has the same
sentence, so the model never sees the wording vary. Does training with varied instructions fix that?
(Prompted by a comment on the step 3 result: the same problem is known from training text models on a
single prompt template.)

## Design

- **Same run as step 3** (all 206 demos, 20k steps, batch 32, seed 1000); only the instruction per training
  sample changes. Images, states and actions are untouched; nothing on disk changes.
- **Instruction per sample** (`scripts/train_smolvla_prompts.py`): one of 10 training sentences
  (`configs/prompts.json["train"]`), or an empty string with probability 0.1 (like condition dropout in
  classifier-free guidance). Drawn anew each time a sample is used: data augmentation for the language input.
- **Held-out test set:** 4 sentences never used in training (`configs/prompts.json["test"]`), plus
  "PushT-v0" and the empty string. Both models are evaluated on all 7, same 100 seeds.
- How: LeRobot 0.7 passes every batch through `_preprocess_dataset_batch` before tokenising
  `batch["task"]`; the wrapper replaces that list there. Checked: the first batch in the log shows four
  different sentences, one empty.

## Results (seed 1000; seed 2000 running)

| Instruction at test time | Step 3 model (one sentence) | Varied instructions |
|---|---|---|
| Training sentence | 43% (0.90) | 36% (0.87) |
| Held-out 1 "Move the T block so that it covers the green T." | 36% (0.81) | 44% (0.86) |
| Held-out 2 "Position the T-shaped block over the goal." | 24% (0.74) | 39% (0.84) |
| Held-out 3 "Drive the T into the outlined target region." | 31% (0.67) | 37% (0.87) |
| Held-out 4 "Bring the block onto the T-shaped mark." | 40% (0.77) | 40% (0.86) |
| **Mean of the 4 held-out** | **33%** | **40%** |
| "PushT-v0" | 1% (0.40) | 27% (0.79) |
| "" (empty) | 0% (0.44) | 34% (0.83) |

Success rate, average maximum coverage in brackets; 100 episodes each.

- **The collapse is gone:** empty 0% → 34%, "PushT-v0" 1% → 27%.
- **Held-out wording works as well as the training wording** (40% vs. 36%, within noise); pooled over the
  4 held-out sentences 160/400 vs. 131/400 for the step 3 model (two-proportion test p ≈ 0.03).
- **Small, non-significant cost on the training sentence** (43% → 36%, p ≈ 0.3; coverage 0.90 vs. 0.87).
- **Caveat:** PushT has one task, so the text carries no information. The model most likely learned to rely
  *less* on the text, not to understand it better. Right for a single task; for multi-task, varied
  instructions have to coexist with actually using them.

Related: Bühler & Schutera, "!Imperio, smolVLA: The Implications of Data Poisoning on Open Source Robotics"
(arXiv 2607.04146) use the same channel deliberately: a trigger word in a few poisoned episodes takes
success to 0%. Open question: does instruction augmentation make such a trigger harder to plant?

## Lessons

- An input that carries no information can still be load-bearing: fine-tuning ties the action expert to
  the VLM features of that exact sentence.
- Augment every input the deployment may vary, language included, and test on held-out variants.
