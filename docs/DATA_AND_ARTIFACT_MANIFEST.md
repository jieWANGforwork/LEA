# Industry inputs

Use the [dataset layout](../data/README.md) for interaction sequences and
the [model directory layout](../artifacts/README.md) for generated feedback.
[Example paths](../config/paths.example.yaml) are relative to the repository root.

## Array shapes

Let `N` be the number of training examples. Keep the rows in the same order
as the training sequences. The Industry scripts use 4096-dimensional states,
10 negative rewards and 20 negative action samples per example.

| Input under `artifacts/` | Shape or columns |
| --- | --- |
| `states/llm_states.npy` | `(N, 4096)` |
| `states/llm_next_states.npy` | `(N, 4096)` |
| `models/Industry/item_token/reward_pos_item_token_mistral.npy` | `(N, 1)` |
| `models/Industry/item_token/reward10_neg_item_token_mistral.npy` | `(10 × N, 1)` |
| `actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv` | `(N, 3)` |
| `datasets/RM_dist_item_token_llama_neg_samples20.pkl` | `(20 × N, 5)`, including `action_sample` |
| `prompts/prompt_item_token_state_tokens.pkl` | `(N, 20)`, including `his_prompt`, `state_tokens` and `next_state_tokens` |

For scripts that read cached state tables, use
`states/LLM_State_train_data.pkl`. The corresponding test cache
`states/LLM_State_test_data.pkl` is optional.
