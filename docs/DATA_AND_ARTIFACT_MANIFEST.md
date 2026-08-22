# Data and Artifact Manifest

This document records the real Industry data and generated LE artifacts preserved during the project restructuring. It is intended for server-side reproduction and for auditing which similarly named files were actually used.

## Source Locations

| Role | Source path |
| --- | --- |
| Original Industry project | `/home/jwang/LLM/Industry` |
| Raw and processed Industry dataset | `/home/jwang/LLM/rl-prompt/examples/movie-rec/Dataset/Industry` |
| LFM ablation reference code | `/home/jwang/LLM/LFM` |
| RL Prompt prototype code | `/home/jwang/LLM/rl-prompt` |
| Pre-restructure backup | `/home/jwang/LLM/Industry/backups/original_code_pre_restructure_20260610.tar.gz` |

## Copied Dataset

The full Industry dataset directory was copied to:

```text
data/external/Industry/
```

The copy excludes only notebook checkpoints and Python cache directories. It includes the original Amazon Industry files, preprocessing scripts, processed sequence JSON files, metadata, and sampled metadata files.

### Active Data Files

These files are used by the organized training and pre-stage code paths:

| Organized path | Source path | Role |
| --- | --- | --- |
| `data/external/Industry/item_data.csv` | `rl-prompt/examples/movie-rec/Dataset/Industry/item_data.csv` | Item id to item index table. |
| `data/external/Industry/item_metadata.csv` | `rl-prompt/examples/movie-rec/Dataset/Industry/item_metadata.csv` | Product metadata with Industry `title`, category, brand, and description fields. |
| `data/external/Industry/item_metadata.pkl` | Derived from copied `item_metadata.csv` | Runtime-compatible metadata. The `track_name` alias is set to `title` for legacy LFM-derived code paths. |
| `data/external/Industry/Industry_train_data_sequence10_id_title.json` | same source filename | Main train sequence file for formal training. |
| `data/external/Industry/Industry_test_data_sequence10_id_title.json` | same source filename | Main test sequence file for evaluation. |
| `data/external/Industry/Industry_val_data_sequence10_id_title.json` | same source filename | Validation sequence file. |
| `data/external/Industry/Industry_train_data_state10_sequence10_id_title.json` | same source filename | State-aware sequence variant used by State Model utilities. |
| `data/external/Industry/Industry_test_data_state10_sequence10_id_title.json` | same source filename | State-aware test sequence variant. |
| `data/external/Industry/Industry_val_data_state10_sequence10_id_title.json` | same source filename | State-aware validation sequence variant. |

### Dataset Dimensions Checked

| File or artifact | Checked value |
| --- | --- |
| Train sequence length | `48555` |
| Test sequence length | `6052` |
| Validation sequence length | `6330` |
| `item_metadata.pkl` shape | `(5184, 22)` |

## Preserved LE Artifacts

### Base LLM Paths

The base LLM weights are not duplicated inside the organized project. The server copy exposes the paths expected by the research scripts through symlinks:

| Organized path | Target | Role |
| --- | --- | --- |
| `artifacts/models/llm/mistral` | `/home/jwang/LLM/mistral` | Local Mistral model cache used by `config.custom_cache_dir` when `task_lm=mistral`. |
| `artifacts/models/llm/llama2` | `/home/jwang/LLM/llama2` | Local LLaMA-2 model cache used by older scripts when `task_lm=llama2`. |

### Reward Model and Item-Token Artifacts

The complete source directory:

```text
/home/jwang/LLM/Industry/models/Industry/
```

was copied to:

```text
artifacts/models/Industry/
```

Active reward arrays:

| Organized path | Source path | Checked shape | Role |
| --- | --- | --- | --- |
| `artifacts/models/Industry/item_token/reward_pos_item_token_mistral.npy` | `/home/jwang/LLM/Industry/models/Industry/item_token/reward_pos_item_token_mistral.npy` | `(48555, 1)` | Reward for the true/positive action, also used for the generated positive action path in the current Industry code. |
| `artifacts/models/Industry/item_token/reward10_neg_item_token_mistral.npy` | `/home/jwang/LLM/Industry/models/Industry/item_token/reward10_neg_item_token_mistral.npy` | `(485550, 1)` | Ten negative-action rewards per training sequence. |

The copied model directory also contains PEFT adapter checkpoints and score heads under `generation/item_token/mistral/` and cosine reward variants under `item_token/*/cosine/`.

### State Artifacts

Large state files are preserved as symlinks instead of duplicate copies:

| Organized path | Target | Checked shape | Role |
| --- | --- | --- | --- |
| `artifacts/states/llm_states.npy` | `/home/jwang/LLM/Industry/llm_states.npy` | `(48555, 4096)` | LLM state representation for each train sequence. |
| `artifacts/states/llm_next_states.npy` | `/home/jwang/LLM/Industry/llm_next_states.npy` | `(48555, 4096)` | LLM next-state representation for each train sequence. |
| `artifacts/states/LLM_State_train_data.pkl` | `/home/jwang/LLM/Industry/LLM_State_train_data.pkl` | legacy cache, about `155GB` | Historical state cache referenced by older ablation/state scripts. |

Additional search results:

| Found path | Size | Interpretation |
| --- | --- | --- |
| `/home/jwang/LLM/rl-prompt/examples/movie-rec/LLM_state_generation.pkl` | `159053407504` bytes | Same size as `/home/jwang/LLM/Industry/LLM_State_train_data.pkl`; generated by the rl-prompt State script from train batches, so it is a train state-generation cache, not a test cache. |
| `/home/jwang/LLM/LFM/LLM_State_test_data.pkl` | `228697327` bytes | LFM test-state cache; not valid as an Industry artifact. |
| `/home/jwang/LLM/LFM/LLM_test_state_generation.pkl` | `110243443255` bytes | LFM test-state generation cache; not valid as an Industry artifact. |

No Industry `LLM_State_test_data.pkl` was found in `/home/jwang/LLM`, `/home/jwang/kronos/LLM`, or either checked `rl-prompt` tree. The cleaned scripts now treat this legacy test-state cache as optional and continue with `llm_states_test_tensor=None` when it is absent. The active Industry LE variants use `llm_states.npy` and `llm_next_states.npy`.

### Text-State Prompt Cache

The exact filename `industry_text_state.pkl` was not found. The code path that matches that description uses `prompt_item_token_state_tokens.pkl`:

| Organized path | Source path | Checked shape | Role |
| --- | --- | --- | --- |
| `artifacts/prompts/prompt_item_token_state_tokens.pkl` | `/home/jwang/LLM/rl-prompt/examples/movie-rec/prompt_item_token_state_tokens.pkl` | `(48555, 20)` | Text/token state prompt cache created by `utils_industry.py`; stores `his_prompt`, `state_tokens`, and `next_state_tokens` before LLM state-vector generation. |

This file is not the final LLM state tensor. It is an intermediate prompt/state-token dataset used by the State/Prompt pipeline.

The code-grounded audit for this decision is in `docs/RUNTIME_FILE_USAGE_AUDIT.md`.

### Action Artifacts

| Organized path | Source path | Checked shape | Role |
| --- | --- | --- | --- |
| `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv` | `/home/jwang/LLM/Industry/item_token/pos_sample_distill_item_tokenIndustry_llama2_0.csv` | `(48555, 3)` | Active generated positive action sample file used by `load_data_negative_sample_reward_State`. |

Similar files such as `pos_sample_LFM_llama2_5000.csv` were not treated as active Industry inputs because their names and source context indicate LFM carry-over files.

### Negative-Sample and Reward Caches

| Organized path | Source path | Checked shape or status | Role |
| --- | --- | --- | --- |
| `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl` | `/home/jwang/LLM/Industry/Dataset/RM_dist_item_token_llama_neg_samples20.pkl` | `(971100, 5)` | Twenty negative samples per train row; formal code uses the first ten when `item_token=True`. |
| `artifacts/rewards/Dataset_Reward_generation_distill_token.pkl` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill_token.pkl` | preserved | Legacy token reward generation cache. |
| `artifacts/rewards/Dataset_Reward_generation_distill.pkl` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill.pkl` | preserved | Legacy full reward generation cache. |
| `artifacts/rewards/Dataset_Reward_generation_distill_token.csv` | symlink to `/home/jwang/LLM/Industry/rewards/Dataset_Reward_generation_distill_token.csv` | preserved | CSV export of the token reward cache. |

## Inference Decisions for Similar File Names

Several historical names appear in LFM-derived scripts but do not exist in the Industry artifact directory. The cleaned code was aligned to the Industry files that exist and match the checked dimensions.

| Historical reference | Resolution |
| --- | --- |
| `reward_truth_item_token_mistral.npy` | Replaced with `reward_pos_item_token_mistral.npy`. |
| `reward_llama5000pos_item_token_mistral.npy` | Replaced with `reward_pos_item_token_mistral.npy`. |
| `item_token/pos_sample_Industry_llama2_5000.csv` | Replaced with `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv`. |
| `item_token/pos_sample_distill_item_tokenIndustry_llama2_0.csv` | Replaced with `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv`. |
| `Dataset/RM_dist_item_token_llama_neg_samples20.pkl` | Replaced with `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl`. |
| `rewards/Dataset_Reward_generation_distill_token.pkl` | Replaced with `artifacts/rewards/Dataset_Reward_generation_distill_token.pkl`. |
| `LLM_State_train_data.pkl` | Replaced with `artifacts/states/LLM_State_train_data.pkl`. |
| `LLM_State_test_data.pkl` | Mapped to `artifacts/states/LLM_State_test_data.pkl` if present, but no Industry server file was found; LFM files with this name are not dataset-compatible. Cleaned scripts skip this optional test cache when absent. |

## Version-Control Policy

The data and artifact files are present locally for server reproduction, but they remain ignored by `.gitignore`. The public repository should track code, configs, paper/report documentation, and manifests, not large data or generated model artifacts.

## Validation Command

Run the local validation script after moving or regenerating any data or artifact:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

The script checks the active Industry artifact dimensions and reports whether the optional Industry `LLM_State_test_data.pkl` cache is absent.
