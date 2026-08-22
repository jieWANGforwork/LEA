# Source Mapping

This file records where each organized code file came from before restructuring. Paths are relative to the old workspace unless an absolute related-project path is shown.

| Organized file | Original source |
| --- | --- |
| `utilities/utils.py` | `Industry/utils.py` |
| `utilities/evaluate.py` | `Industry/evaluate.py` |
| `utilities/SASRecModules.py` | `Industry/SASRecModules.py` |
| `utilities/sasrec_modules.py` | `Industry/SASRecModules.py` |
| `utilities/utility.py` | `Industry/utility.py` |
| `utilities/dataset.py` | `Industry/dataset.py` |
| `utilities/model.py` | `Industry/model.py` |
| `utilities/reward.py` | `Industry/reward.py` |
| `code/pre_stage/item_tokenization/build_item_tokens.py` | `Industry/text_inversion.py` |
| `code/pre_stage/reward_model/train_reward_state_model.py` | `Industry/RM_Generation_distil_token_mistral.py` |
| `code/pre_stage/reward_model/sample_reward_training_pairs.py` | `Industry/RM_Sample_distill_token.py` |
| `code/pre_stage/reward_model/sample_reward_training_pairs_cosine.py` | `Industry/RM_Sample_distill_token_cosine.py` |
| `code/pre_stage/reward_model/generate_reward_values.py` | `Industry/item_token/Reward_generation_distill_token.py` |
| `code/pre_stage/state_model/generate_llm_states.py` | `Industry/State_mistral.py` |
| `code/pre_stage/state_model/collect_llm_states.py` | `Industry/State_mistral_collected.py` |
| `code/pre_stage/state_model/tokenize_state_sequences.py` | `Industry/State_mistral_tokenization.py` |
| `code/pre_stage/state_model/generate_sa2c_llm_states.py` | `Industry/State_SA2C_mistral.py` |
| `code/pre_stage/action_model/generate_augmented_actions.py` | `Industry/Pos_Sample_generation_distill_token.py` |
| `code/pre_stage/action_model/generate_item_token_augmented_actions.py` | `Industry/item_token/Pos_Sample_generation_distill_token.py` |
| `code/pre_stage/action_model/process_augmented_actions.py` | `Industry/item_token/pos_sample_process.py`, rewritten as a generic CLI |
| `code/formal_training/baselines/sasrec_baseline.py` | `Industry/baselines/SASRec.py` |
| `code/formal_training/baselines/gru_baseline.py` | `Industry/GRU.py` |
| `code/formal_training/baselines/sqn_baseline.py` | `Industry/baselines/SQN.py` |
| `code/formal_training/baselines/sa2c_baseline.py` | `Industry/baselines/SA2C.py` |
| `code/formal_training/sasrec/snqn/snqn.py` | `Industry/SAS/SNQN/SNQN.py` |
| `code/formal_training/sasrec/snqn/lear.py` | `Industry/SAS/SNQN/LEIR.py` |
| `code/formal_training/sasrec/snqn/leas.py` | `Industry/SAS/SNQN/LESI.py` |
| `code/formal_training/sasrec/snqn/leasr.py` | `Industry/SAS/SNQN/LESIR.py` |
| `code/formal_training/sasrec/snqn/leas_prime_r.py` | `Industry/SAS/SNQN/LES2IR.py` |
| `code/formal_training/sasrec/sa2c/sa2c.py` | `Industry/SAS/SA2C/SA2C.py` |
| `code/formal_training/sasrec/sa2c/lear.py` | `Industry/SAS/SA2C/LEIR.py` |
| `code/formal_training/sasrec/sa2c/leas.py` | `Industry/SAS/SA2C/LESI.py` |
| `code/formal_training/sasrec/sa2c/leasr.py` | `Industry/SAS/SA2C/LESIR.py` |
| `code/formal_training/sasrec/sa2c/leas_prime_r.py` | `Industry/SAS/SA2C/LES2IR.py` |
| `code/formal_training/gru/snqn/snqn.py` | `Industry/GRU/SNQN/SNQN.py` |
| `code/formal_training/gru/snqn/lear.py` | `Industry/GRU/SNQN/LEIR.py` |
| `code/formal_training/gru/snqn/leas.py` | `Industry/GRU/SNQN/LESI.py` |
| `code/formal_training/gru/snqn/leasr.py` | `Industry/GRU/SNQN/LESIR.py` |
| `code/formal_training/gru/snqn/leas_prime_r.py` | `Industry/GRU/SNQN/LES2IR.py` |
| `code/formal_training/gru/sa2c/sa2c.py` | `Industry/GRU/SA2C/SA2C.py` |
| `code/formal_training/gru/sa2c/lear.py` | `Industry/GRU/SA2C/LEIR.py` |
| `code/formal_training/gru/sa2c/leas.py` | `Industry/GRU/SA2C/LESI.py` |
| `code/formal_training/gru/sa2c/leasr.py` | `Industry/GRU/SA2C/LESIR.py` |
| `code/formal_training/gru/sa2c/leas_prime_r.py` | `Industry/GRU/SA2C/LES2IR.py` |
| `code/formal_training/sasrec/ablation_study/action/lea_sv_q.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/LEIR.py` |
| `code/formal_training/sasrec/ablation_study/action/lea_q_only.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/LEIR-q.py` |
| `code/formal_training/sasrec/ablation_study/action/lea_supervised_only.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/LEIR-sv.py` |
| `code/formal_training/sasrec/ablation_study/action/action_only_lea.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/LEI.py` |
| `code/formal_training/sasrec/ablation_study/action/reward_only_ler.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/LER.py` |
| `code/formal_training/sasrec/ablation_study/state/state_plus_sequential_les.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-S/LES.py` |
| `code/formal_training/sasrec/ablation_study/state/state_only_les_prime.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-S/LES2.py` |
| `code/formal_training/sasrec/ablation_study/environment/leasr_state_variant.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-LE/LESIR_s.py` |
| `code/formal_training/sasrec/ablation_study/environment/leas_prime_r_state_variant.py` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-LE/LES2IR_s.py` |
| `code/formal_training/gru/ablation_study/state/state_plus_sequential_les.py` | `<LLM_ROOT>/LFM/GRU/SA2C/AS-S/LES.py` |
| `code/formal_training/gru/ablation_study/state/state_only_les_prime.py` | `<LLM_ROOT>/LFM/GRU/SA2C/AS-S/LES2.py` |

Related but not copied as primary organized scripts:

- `<LLM_ROOT>/rl-prompt/examples/movie-rec/State_mistral.py`: earlier State Model prototype.
- `<LLM_ROOT>/rl-prompt/examples/movie-rec/RM_Generation_distil_token_mistral.py`: earlier Reward/State Model training prototype.
- `<LLM_ROOT>/rl-prompt/examples/movie-rec/RM_distill_item_token_reward_generate_mistral.py`: earlier reward generation prototype.
- `<LLM_ROOT>/rl-prompt/examples/movie-rec/RM_distill_item_token_sample_generate_mistral.py`: earlier action sample generation prototype.
- `<LLM_ROOT>/LFM/item_token/`: more complete item-token pre-stage reference scripts used to verify the Industry code organization.

## Data and Artifact Source Mapping

The full audit is in `docs/DATA_AND_ARTIFACT_MANIFEST.md`. The active server-side files are summarized here.

| Organized path | Source path |
| --- | --- |
| `data/external/Industry/` | `/home/jwang/LLM/rl-prompt/examples/movie-rec/Dataset/Industry/` |
| `data/external/Industry/item_metadata.pkl` | Derived from copied `data/external/Industry/item_metadata.csv` with `track_name = title`. |
| `artifacts/models/llm/mistral` | symlink to `/home/jwang/LLM/mistral` |
| `artifacts/models/llm/llama2` | symlink to `/home/jwang/LLM/llama2` |
| `artifacts/models/Industry/` | `/home/jwang/LLM/Industry/models/Industry/` |
| `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv` | `/home/jwang/LLM/Industry/item_token/pos_sample_distill_item_tokenIndustry_llama2_0.csv` |
| `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl` | `/home/jwang/LLM/Industry/Dataset/RM_dist_item_token_llama_neg_samples20.pkl` |
| `artifacts/prompts/prompt_item_token_state_tokens.pkl` | `/home/jwang/LLM/rl-prompt/examples/movie-rec/prompt_item_token_state_tokens.pkl` |
| `artifacts/states/llm_states.npy` | symlink to `/home/jwang/LLM/Industry/llm_states.npy` |
| `artifacts/states/llm_next_states.npy` | symlink to `/home/jwang/LLM/Industry/llm_next_states.npy` |
| `artifacts/states/LLM_State_train_data.pkl` | symlink to `/home/jwang/LLM/Industry/LLM_State_train_data.pkl` |
| `artifacts/rewards/Dataset_Reward_generation_distill_token.pkl` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill_token.pkl` |
| `artifacts/rewards/Dataset_Reward_generation_distill.pkl` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill.pkl` |
| `artifacts/rewards/Dataset_Reward_generation_distill_token.csv` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill_token.csv` |

No Industry `LLM_State_test_data.pkl` was found during restructuring or in the later focused `rl-prompt` search. Cleaned scripts treat this legacy test-state cache as optional.
