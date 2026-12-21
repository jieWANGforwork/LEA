# Models and generated feedback

Place the base language model under `models/llm/` in this directory.
The [feedback generation scripts](../docs/WORKFLOW.md) produce the inputs
used by the selected LE variant.

| Path relative to `artifacts/` | Contents |
| --- | --- |
| `models/llm/mistral/` or `models/llm/llama2/` | Language model files |
| `models/Industry/generation/item_token/mistral/` | LoRA adapters and score heads |
| `models/Industry/item_token/` | Reward arrays |
| `states/` | State and next-state arrays |
| `actions/` | Positive action samples |
| `datasets/` | Negative samples |
| `prompts/` | Tokenized prompts |
| `rewards/` | Cached rewards |

See [input filenames and shapes](../docs/DATA_AND_ARTIFACT_MANIFEST.md).
