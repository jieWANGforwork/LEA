# Artifacts Directory

This directory stores local generated files required by the experiments.

In this organized server copy, active Industry artifacts are already present as copied files or symlinks. Do not commit generated artifacts to the public repository.

Expected runtime artifacts include:

- `artifacts/models/llm/mistral/`: local Mistral model cache or symlink.
- `artifacts/models/llm/llama2/`: local LLaMA-2 model cache or symlink for legacy scripts.
- `artifacts/models/Industry/generation/item_token/mistral/`: LE LoRA adapters and score heads.
- `artifacts/models/Industry/item_token/`: generated reward arrays.
- `artifacts/states/llm_states.npy` and `artifacts/states/llm_next_states.npy`: generated state arrays.
- `artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv`: generated positive action samples.
- `artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl`: item-token negative sample cache.
- `artifacts/prompts/prompt_item_token_state_tokens.pkl`: text/token state prompt cache from the rl-prompt Industry pipeline.
- `artifacts/rewards/`: legacy reward-generation caches preserved as symlinks.

Large state and reward caches are symlinked to their original server files. See `docs/DATA_AND_ARTIFACT_MANIFEST.md` for source paths, checked dimensions, and legacy/missing artifact notes.

Validate the local artifact set with:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```
