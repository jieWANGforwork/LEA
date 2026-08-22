# Data Directory

This directory stores the local data contract for server-side reproduction.

In this organized server copy, the real Industry dataset has been copied to `data/external/Industry/`. These files remain ignored by git so the project can still be published as code/documentation.

The organized scripts expect the following active files by default:

- `item_data.csv`
- `item_metadata.csv` or `item_metadata.pkl`
- `Industry_train_data_sequence10_id_title.json`
- `Industry_test_data_sequence10_id_title.json`
- `Industry_val_data_sequence10_id_title.json`
- state-aware sequence JSON files when running State Model utilities

The local `item_metadata.pkl` is derived from the real `item_metadata.csv` and adds `track_name = title` to support older scripts that inherited LFM naming.

Generated rewards, generated LLM states, action samples, adapters, and checkpoints should be stored under `artifacts/`, not under `data/`. See `docs/DATA_AND_ARTIFACT_MANIFEST.md` for source paths and checked dimensions.
