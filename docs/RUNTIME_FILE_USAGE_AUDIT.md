# Runtime File Usage Audit

This audit records the file-usage decisions made during restructuring. It separates code-grounded active Industry inputs from legacy references that remain in older LFM-derived scripts.

## Active Formal Training Path

The current Industry LE training path is anchored by `load_data_negative_sample_reward_State` in `utilities/utils.py`.

| Code reference | Runtime file usage |
| --- | --- |
| `utilities/utils.py:1312` | Defines `load_data_negative_sample_reward_State(...)`, the formal-training data loader used by LE state/reward/action variants. |
| `utilities/utils.py:1320` | Reads `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv` as the generated positive action sample. |
| `utilities/utils.py:1327` | Reads `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl` as the item-token negative action sample cache. |
| `code/formal_training/sasrec/sa2c/leasr.py:771-774` | Reads `data/external/Industry/item_data.csv` and `item_metadata.csv`. |
| `code/formal_training/sasrec/sa2c/leasr.py:791-812` | Reads `reward_pos_item_token_mistral.npy` and `reward10_neg_item_token_mistral.npy`. |
| `code/formal_training/sasrec/sa2c/leasr.py:886-887` | Reads `artifacts/states/llm_states.npy` and `artifacts/states/llm_next_states.npy`. |
| `code/formal_training/sasrec/sa2c/leasr.py:891-895` | Calls the active loader with the train sequence JSON, rewards, item-token negative samples, and positive action samples. |

The same file pattern appears across the cleaned LEA/LEAR/LEAS/LEASR variants with SASRec or GRU backbones. The validation script checks these active artifacts and their dimensions.

## Text-State Prompt Cache

The user-mentioned text-state cache was not named `industry_text_state.pkl` in the codebase. The matching actual file is `prompt_item_token_state_tokens.pkl`.

| Code reference | Runtime file usage |
| --- | --- |
| `/home/jwang/LLM/rl-prompt/examples/movie-rec/utils_industry.py:937` | Defines `load_data_item_token_pairwise_with_postive_sample(...)`, the rl-prompt helper that builds item-token state/action prompts. |
| `/home/jwang/LLM/rl-prompt/examples/movie-rec/utils_industry.py:946-950` | Adds `his_prompt`, `state_tokens`, and `next_state_tokens` to the prompt dataframe. |
| `/home/jwang/LLM/rl-prompt/examples/movie-rec/utils_industry.py:952-953` | Writes and immediately reads `prompt_item_token_state_tokens.pkl`. |
| `/home/jwang/LLM/rl-prompt/examples/movie-rec/State_mistral.py:840` | Calls the same helper in the State Model prototype. |

The preserved organized copy is:

```text
artifacts/prompts/prompt_item_token_state_tokens.pkl
```

It has shape `(48555, 20)` and is an intermediate prompt/token-state cache, not the final LLM state-vector tensor.

## State Artifact Decision

The active Industry state tensors are:

```text
artifacts/states/llm_states.npy
artifacts/states/llm_next_states.npy
```

Both have shape `(48555, 4096)`, matching the train sequence count. They are the artifacts used by the main LE state variants that were aligned during restructuring.

The large legacy train cache is also preserved:

```text
artifacts/states/LLM_State_train_data.pkl
```

It is symlinked to the original server file because it is about `155GB`.

## Missing Legacy Test-State Cache

No Industry `LLM_State_test_data.pkl` was found on the server. The files with this name or equivalent purpose that were found are LFM files and should not be reused for Industry.

Examples of scripts that historically referenced this missing test cache:

| Code reference | Runtime implication |
| --- | --- |
| `code/formal_training/sasrec/sa2c/sa2c.py` | Checks for `artifacts/states/LLM_State_test_data.pkl`; if absent, it sets `llm_states_test_tensor=None`. It still uses the preserved train cache. |
| `code/formal_training/sasrec/ablation_study/state/state_only_les_prime.py` | Uses the same optional test-cache fallback and the preserved train cache. |
| `code/pre_stage/state_model/tokenize_state_sequences.py` | Uses the same optional test-cache fallback. |

These scripts were kept because they document historical ablation and state-cache workflows. The current evaluation helper does not consume `llm_states_test_tensor`, so the cleaned code no longer fails when the Industry test-state pkl is absent.

## Optional Legacy Utility Branches

`utilities/utils.py` still contains older branches for non-active sample modes and non-item-token experiments. Examples include:

| Code reference | Legacy path |
| --- | --- |
| `utilities/utils.py:1161-1171` | `sample/pos_sample_*` action CSV variants selected by old `task` names. |
| `utilities/utils.py:1257`, `utilities/utils.py:1331`, `utilities/utils.py:1407`, `utilities/utils.py:1463` | `data_samples_action.csv` for non-item-token action samples. |
| `utilities/utils.py:1644` | `train_data_sample100.pkl` for a small debug/sample loader. |

These files are not part of the active Industry LEASR path validated by `scripts/validate_project.py`. The active item-token branch uses `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv` and `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl`.

## Base LLM Paths

The pre-stage LLM scripts use local Hugging Face-style model directories through `config.custom_cache_dir`, commonly:

```text
artifacts/models/llm/mistral
artifacts/models/llm/llama2
```

In this server copy, those paths are symlinks to:

```text
/home/jwang/LLM/mistral
/home/jwang/LLM/llama2
```

The base LLM weights are not duplicated inside the organized project.
