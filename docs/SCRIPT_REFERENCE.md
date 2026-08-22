# Script Reference

Use all scripts from the repository root through:

```bash
bash scripts/run_python.sh <script-path>
```

## Helper Scripts

| Script | Purpose |
| --- | --- |
| `scripts/run_python.sh` | Runs a Python script with the project root and `utilities/` on `PYTHONPATH`; defaults `WANDB_MODE=disabled`. |
| `scripts/validate_project.py` | Validates project layout, active Industry data/artifact dimensions, LLM symlinks, Python syntax, and public English documentation. |

Run validation before experiments:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

## Pre-stage Scripts

| Script | Paper component | Purpose |
| --- | --- | --- |
| `code/pre_stage/item_tokenization/build_item_tokens.py` | Item tokenization | Optimizes item token embeddings from item metadata and the selected LLM embedding space. |
| `code/pre_stage/reward_model/sample_reward_training_pairs.py` | Reward Model | Builds reward-model training samples using item-token prompts. |
| `code/pre_stage/reward_model/sample_reward_training_pairs_cosine.py` | Reward Model | Alternative reward sample training path using cosine similarity against item tokens. |
| `code/pre_stage/reward_model/train_reward_state_model.py` | Reward Model | Trains the LLM-based reward score head/adapters. |
| `code/pre_stage/reward_model/generate_reward_values.py` | Reward Model | Generates reward arrays consumed by formal RL training. |
| `code/pre_stage/state_model/generate_llm_states.py` | State Model | Generates LLM state vectors for training samples. |
| `code/pre_stage/state_model/collect_llm_states.py` | State Model | Collects or regenerates state vectors from LLM outputs. |
| `code/pre_stage/state_model/tokenize_state_sequences.py` | State Model | Tokenizes state sequences for LLM-based state modeling. |
| `code/pre_stage/state_model/generate_sa2c_llm_states.py` | State Model | Generates state artifacts used by SA2C-style training. |
| `code/pre_stage/action_model/generate_augmented_actions.py` | Action Model | Generates likely positive action samples with the LLM environment. |
| `code/pre_stage/action_model/generate_item_token_augmented_actions.py` | Action Model | Item-token variant for positive action generation. |
| `code/pre_stage/action_model/process_augmented_actions.py` | Action Model | Merges generated action CSV shards through a small CLI. |

## Baseline Training Scripts

| Script | Purpose |
| --- | --- |
| `code/formal_training/baselines/gru_baseline.py` | GRU sequential recommendation baseline. |
| `code/formal_training/baselines/sasrec_baseline.py` | SASRec sequential recommendation baseline. |
| `code/formal_training/baselines/sqn_baseline.py` | SQN/SNQN-style baseline. |
| `code/formal_training/baselines/sa2c_baseline.py` | SA2C-style baseline. |

## SASRec Formal Training Scripts

| Script | Method | Purpose |
| --- | --- | --- |
| `code/formal_training/sasrec/snqn/snqn.py` | SNQN | SASRec backbone with original SNQN training. |
| `code/formal_training/sasrec/snqn/lear.py` | LEAR | SNQN with LE reward and action feedback. |
| `code/formal_training/sasrec/snqn/leas.py` | LEAS | SNQN with LE state and action feedback. |
| `code/formal_training/sasrec/snqn/leasr.py` | LEASR | SNQN with LE state, reward, and action feedback. |
| `code/formal_training/sasrec/snqn/leas_prime_r.py` | LEAS'R | SNQN state-only LE variant with reward and action feedback. |
| `code/formal_training/sasrec/sa2c/sa2c.py` | SA2C | Historical SASRec SA2C script retained for source mapping; the legacy test-state cache is optional in the cleaned code. Use `code/formal_training/baselines/sa2c_baseline.py` for a direct SA2C baseline run. |
| `code/formal_training/sasrec/sa2c/lear.py` | LEAR | SA2C with LE reward and action feedback. |
| `code/formal_training/sasrec/sa2c/leas.py` | LEAS | SA2C with LE state and action feedback. |
| `code/formal_training/sasrec/sa2c/leasr.py` | LEASR | SA2C with LE state, reward, and action feedback. |
| `code/formal_training/sasrec/sa2c/leas_prime_r.py` | LEAS'R | SA2C state-only LE variant with reward and action feedback. |

## GRU Formal Training Scripts

| Script | Method | Purpose |
| --- | --- | --- |
| `code/formal_training/gru/snqn/snqn.py` | SNQN | GRU backbone with original SNQN training. |
| `code/formal_training/gru/snqn/lear.py` | LEAR | SNQN with LE reward and action feedback. |
| `code/formal_training/gru/snqn/leas.py` | LEAS | SNQN with LE state and action feedback. |
| `code/formal_training/gru/snqn/leasr.py` | LEASR | SNQN with LE state, reward, and action feedback. |
| `code/formal_training/gru/snqn/leas_prime_r.py` | LEAS'R | SNQN state-only LE variant with reward and action feedback. |
| `code/formal_training/gru/sa2c/sa2c.py` | SA2C | GRU backbone with original SA2C training. |
| `code/formal_training/gru/sa2c/lear.py` | LEAR | SA2C with LE reward and action feedback. |
| `code/formal_training/gru/sa2c/leas.py` | LEAS | SA2C with LE state and action feedback. |
| `code/formal_training/gru/sa2c/leasr.py` | LEASR | SA2C with LE state, reward, and action feedback. |
| `code/formal_training/gru/sa2c/leas_prime_r.py` | LEAS'R | SA2C state-only LE variant with reward and action feedback. |

## Ablation Study Scripts

| Script | Ablation focus |
| --- | --- |
| `code/formal_training/sasrec/ablation_study/action/action_only_lea.py` | Action feedback only. |
| `code/formal_training/sasrec/ablation_study/action/reward_only_ler.py` | Reward feedback only. |
| `code/formal_training/sasrec/ablation_study/action/lea_q_only.py` | Action augmentation applied through Q-learning loss only. |
| `code/formal_training/sasrec/ablation_study/action/lea_supervised_only.py` | Action augmentation applied through supervised loss only. |
| `code/formal_training/sasrec/ablation_study/action/lea_sv_q.py` | Action augmentation through both supervised and Q-learning paths. |
| `code/formal_training/sasrec/ablation_study/state/state_plus_sequential_les.py` | LLM state concatenated with sequential hidden state. |
| `code/formal_training/sasrec/ablation_study/state/state_only_les_prime.py` | LLM state-only variant. |
| `code/formal_training/sasrec/ablation_study/environment/leasr_state_variant.py` | LEASR environment/state ablation. |
| `code/formal_training/sasrec/ablation_study/environment/leas_prime_r_state_variant.py` | LEAS'R environment/state ablation. |
| `code/formal_training/gru/ablation_study/state/state_plus_sequential_les.py` | GRU state concatenation ablation. |
| `code/formal_training/gru/ablation_study/state/state_only_les_prime.py` | GRU state-only ablation. |

## Runtime Status

The direct artifact-backed Industry LE training scripts are the main `lear.py`, `leas.py`, `leasr.py`, and `leas_prime_r.py` variants that use the checked `llm_states.npy`, `llm_next_states.npy`, reward arrays, action CSV, and negative-sample cache.

Several LFM-derived ablation scripts and some older state-cache variants historically read `artifacts/states/LLM_State_test_data.pkl`. No Industry file with that name was found on this server or in `rl-prompt`. The cleaned code now checks for this optional cache and falls back to `None`.

See `docs/RUNTIME_FILE_USAGE_AUDIT.md` for the code-grounded file usage audit.
