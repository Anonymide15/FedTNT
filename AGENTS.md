# AGENTS.md

Guidance for coding agents working in this repository.

## Project Overview

FairFLUID is a PyTorch simulation framework for federated learning under concept drift. The main entry point is `main.py`, which configures datasets, drift behavior, federated network topology, recovery methods, and experiment output paths.

Core source folders:

- `data/`: dataset loading, preprocessing, and IID/non-IID partitioning.
- `drift_concepts/`: concept-drift definitions and drift application logic.
- `federated_network/`: client, server, topology, simulation loop, aggregation, and distribution flow.
- `models/`: PyTorch model definitions and train/test routines.
- `strategy/`: federated aggregation and recovery strategies.
- `distance_metrics/`: model-distance calculations.
- `log_utils/`: metric aggregation and log persistence.
- `plot_utils/`: plot generation.

## Files and Folders to Avoid

Do not inspect or modify these unless explicitly requested:

- `venv/`
- `.git/`
- `.idea/`
- generated plot/log output files

## Development Notes

- Prefer small, scoped edits that match the existing research-code style.
- Keep experiment configuration changes in `main.py` unless a reusable behavior belongs in a module.
- The main loop running in `federeated_network/network.py` should not be modified. 
- Use the existing strategy pattern under `strategy/` when adding or changing aggregation methods.
- The third party repositories (aggregation methods) that are being integrated into the project should be added as a strategy similar to the existing ones. 
Their instances should be created in a similar way to the existing ones (e.g., Oracle, FedAvg, etc.), which then will interact with the main loop in `federated_network/network.py`.
- Use existing constants from `constants.py` instead of adding duplicate string literals.
- Helper functions should be added in a cleaner way, i.e., use `utils.py` whenever possible, and keep the main logic in the core modules.
- Keep dataset handling inside `data/` and drift-specific behavior inside `drift_concepts/`.
- The code currently assumes CUDA in several modules via `torch.device("cuda")`; do not silently change this behavior unless the task is specifically about CPU compatibility.
- Use the existing multiline docstring style for functions and methods: start with a short description, then list `:param ...:` entries and `:return:` when applicable.
- Keep the existing vertical spacing style between functions: two blank lines between top-level functions and one blank line between class methods.

## FedCollab Integration Notes

- FedCollab is implemented under `strategy/FedCollab/` and selected by `constants.RecoveryAlgorithm.FEDCOLLAB`.
- Follow the upstream FedCollab behavior: solve client coalitions once before training and keep coalition membership static.
- Do not add periodic FedCollab re-clustering unless the user explicitly asks for a FairFLUID-specific extension.
- FedCollab uses one flat coalition server per solved coalition. Clients are assigned through `client.parent_server_id`.
- Coalition aggregation is sample-count weighted FedAvg inside each coalition.
- `fedcollab_distance_method='label_distribution'` is the cheap default distance estimator.
- `fedcollab_distance_method='discriminator'` enables the upstream-style pairwise binary discriminator estimator and is expensive, roughly quadratic in the number of clients.
- FedCollab-specific logic should stay in `strategy/FedCollab/` where possible, with small orchestration helpers in `federated_network/utils.py`.
- Evaluation and diagnostic model-distance logging must respect flat multi-server layouts for both FedCollab and Oracle.

## Ditto Integration Notes

- Ditto is implemented under `strategy/Ditto/` and selected by `constants.RecoveryAlgorithm.DITTO`.
- This integration is PyTorch-native and must not import the upstream TensorFlow Ditto implementation.
- Ditto keeps `client.model` as the local/upload model used for aggregation, and `client.ditto_personal_model` as the separate personalized model.
- Server aggregation for Ditto is ordinary sample-count weighted FedAvg over `client.model`; do not upload or aggregate `client.ditto_personal_model`.
- Keep `client_log.pkl` consistent with the rest of the framework: it records metrics for `client.model`.
- Ditto personalized metrics belong in Ditto-specific logs such as `ditto_personalized_client_log.pkl` and `ditto_personalized_drifted_class_log.pkl`.
- `ditto_dynamic_lambda=True` reserves a validation split from each client's sampled local training data, chooses among `ditto_lambda_candidates`, and logs selected values in `ditto_selected_lambda_log.pkl`.
- Robust aggregation options from upstream Ditto are out of scope for the first integration; add them later as independent aggregation strategies if needed.

## Running

Typical run command:

```bash
python main.py
```

Before running, confirm the intended `fed_net.run_simulation(...)` block is active in `main.py`.

## Testing and Verification

There is no dedicated test suite in the repository. For changes to simulation behavior, use the smallest feasible experiment configuration in `main.py` and run `python main.py` if dependencies and CUDA are available.

For documentation-only changes, read the edited Markdown file back after writing it.

## Output Locations

Simulation output paths are controlled by arguments passed to `FederatedNetwork.run_simulation(...)`.

Common outputs:

- plots under `plots/...`
- logs under `logs/...`

Avoid committing generated experiment artifacts unless the user specifically asks for them.
