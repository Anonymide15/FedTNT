# FedTNT

FedTNT is a PyTorch-based simulation framework for studying federated learning under concept drift; `FedEx` is its
development alias in the source code. The framework creates a network of clients and servers, partitions image datasets
across clients, injects configurable drift into selected clients, and evaluates how different aggregation and recovery
strategies respond to distribution shifts.

The main workflow is experiment driven: configure an experiment in `main.py`, choose the drift and recovery settings, then run the simulation.

## Features

- IID and non-IID client data partitioning.
- Synchronous and asynchronous client drift.
- Label-swapping and image-rotation drift modes.
- Flat and hierarchical federated server layouts.
- Client-side and server-side recovery strategies.
- Performance logging for clients and servers.
- Plot generation for accuracy, loss, data distribution, and model-distance metrics.

## Supported Methods

The project includes implementations or experiment hooks for:

- `FedAvg`
- `FedAU`
- `FLUID`
- `FedTNT` (`FedEx` in the source code)
- `RRT`
- `FedCollab`
- `Ditto`

These methods are selected through `drift_recovery_parameters` in `main.py`.

`FedRC` and `Oracle` are also implemented and selectable in the source code, but they are not the focus of the
project's evaluations and are therefore not included in the supported-method list above.

### FedCollab

FedCollab is integrated as a strategy under `strategy/FedCollab/`, following the upstream repository's static coalition
workflow:

1. Estimate pairwise client distribution distances.
2. Compute client sample quantities and `beta = m_i / sum_j(m_j)`.
3. Solve a fixed collaboration/coalition structure.
4. Train one FedAvg-style coalition server per solved coalition.

FedCollab uses sample-count weighted FedAvg inside each coalition. Coalition membership is computed once before
training and is not periodically recomputed, matching the original FedCollab implementation.

Important FedCollab configuration fields in `main.py`:

- `fedcollab_c`: trade-off parameter for the collaboration objective.
- `fedcollab_distance_method`: `label_distribution` or `discriminator`.
- `fedcollab_solver_iterations`, `fedcollab_solver_restarts`, `fedcollab_solver_seed`: solver controls.
- `fedcollab_discriminator_divergence`: `C` for feature+label conditional divergence or `H` for feature-only divergence.
- `fedcollab_discriminator_model`: `mlp` or `linear`.
- `fedcollab_discriminator_rounds`, `fedcollab_discriminator_iters`, `fedcollab_discriminator_batch_size`,
  `fedcollab_discriminator_lr`, `fedcollab_discriminator_optimizer`,
  `fedcollab_discriminator_eval_rounds`, `fedcollab_discriminator_early_stop`: discriminator estimator controls.

`label_distribution` is the default lightweight estimator. `discriminator` is closer to upstream FedCollab but is much
more expensive because it trains a binary discriminator for every client pair.

### Ditto

Ditto is integrated as a PyTorch-native strategy under `strategy/Ditto/`. The implementation follows the core Ditto
model split:

- `client.model`: the client's local/upload model. This model is trained locally, uploaded to the server, and aggregated.
- `client.ditto_personal_model`: the client's personalized model. This model is trained locally with the Ditto proximal
  objective and is not uploaded to the server.
- Server/global model: aggregated from uploaded `client.model` weights using ordinary sample-count weighted FedAvg.

Important Ditto configuration fields in `main.py`:

- `ditto_lambda`: proximal regularization strength. Smaller values allow more client-specific personalization; larger
  values keep the personalized model closer to the global model.
- `ditto_learning_rate`: learning rate for personalized Ditto training. `None` reuses the existing client learning-rate
  selection.
- `ditto_personal_epochs`: number of personalized Ditto training epochs. `None` reuses the existing client local epoch
  count.
- `ditto_dynamic_lambda`: when enabled, reserves a validation split from each client's local training sample and chooses
  lambda locally from `ditto_lambda_candidates`, following the upstream Ditto dynamic-lambda behavior.
- `ditto_lambda_candidates`: candidate lambda values used when `ditto_dynamic_lambda=True`. The upstream candidate set is
  `[0.1, 1.0, 2.0]`.
- `ditto_eval_personalized`: when enabled, writes extra personalized-model logs while keeping `client_log.pkl`
  consistent with the rest of the framework.

Ditto logging keeps the standard log meanings intact:

- `client_log.pkl`: metrics for `client.model`, consistent with other algorithms.
- `drifted_class_log.pkl`: drifted-class metrics for `client.model`.
- `ditto_personalized_client_log.pkl`: Ditto-only metrics for `client.ditto_personal_model`.
- `ditto_personalized_drifted_class_log.pkl`: Ditto-only drifted-class metrics for `client.ditto_personal_model`.
- `ditto_selected_lambda_log.pkl`: per-round, per-client selected lambda values when `ditto_dynamic_lambda=True`.
- `ditto_state_log.pkl`: Ditto metadata, including the active Ditto parameters and the personalized-log names.

Robust aggregation options from the upstream Ditto experiments are intentionally not part of this first integration.
Ditto currently uses the framework's ordinary weighted FedAvg aggregation over uploaded `client.model` parameters.

## Supported Datasets

Datasets are loaded through `data/dataset_loader.py`.

- MNIST
- Fashion-MNIST
- CIFAR-10

CIFAR-100 and Tiny ImageNet 200 loading and model support are also implemented, but these datasets are not the focus
of the project's evaluations and are therefore not included in the supported-dataset list above.

By default, datasets are stored under `~/FedTNT/datasets`, configured through `constants.Paths.DATASET`.

## Project Structure

```text
.
├── main.py                    # Experiment configuration and entry point
├── constants.py               # Shared constants for datasets, drift modes, methods, logs, and plots
├── data/                      # Dataset loading, preprocessing, and IID/non-IID splitting
├── drift_concepts/            # Drift definitions, drift scenarios, label swaps, and rotations
├── federated_network/         # Client, server, topology, simulation loop, and aggregation flow
├── models/                    # PyTorch models, training, evaluation, auxiliary models, and rapid retraining
├── strategy/                  # Aggregation and recovery strategies
│   ├── FedAU/
│   ├── FedAvg/
│   ├── FedCollab/
│   ├── Ditto/
│   ├── FedEx/
│   ├── FedRC/
│   └── Oracle/
├── distance_metrics/          # Model-distance calculations
├── log_utils/                 # Metric aggregation and log read/write helpers
├── plot_utils/                # Plotting utilities
└── plots/                     # Saved plot outputs
```

## Installation

Create and activate a Python environment, then install the core dependencies:

```bash
pip install scipy==1.14.1 matplotlib==3.9.2 torch==2.9.1 torchvision==0.24.1
```

For CPU-only use, install the matching CPU wheels from the PyTorch index:

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
```

On Linux, optional Tk-based interactive plotting may require:

```bash
apt-get install -y libx11-dev python3-tk tk-dev
```

The project uses Matplotlib's non-interactive `Agg` backend by default, so Tk packages are not needed for the standard plotting flow. Model and client code use CUDA when available and fall back to CPU otherwise. CPU execution is supported, though training may be slower.

## Running an Experiment

1. Open `main.py`.
2. Configure the dataset, number of clients, server layout, number of rounds, drift settings, and recovery method.
3. Uncomment the `fed_net.run_simulation(...)` block for the experiment you want to execute.
4. Run:

```bash
python main.py
```

The default active configuration in `main.py` runs a fresh MNIST FedAvg simulation with label-swapping drift.
Use `python main.py --fedex-ablation` to run the MNIST component ablation instead. The historical review mode
is also optional and runs only when `--scenario-a-review` is supplied.

## Storage Locations

Storage paths default to the current user's home directory; no author-specific path is required:

| Content | Default | Environment override | Command-line override |
| --- | --- | --- | --- |
| Logs | `~/FedTNT/logs` | `FEDTNT_LOG_ROOT` | `--logs-root` |
| Plots | `~/FedTNT/plots` | `FEDTNT_PLOT_ROOT` | `--plots-root` |
| Datasets | `~/FedTNT/datasets` | `FEDTNT_DATA_ROOT` | `--data-root` |

Set `FEDTNT_HOME` to change the common parent directory. A specific environment override takes precedence over
`FEDTNT_HOME`; a command-line override takes precedence over both. Paths may be absolute, relative to the working
directory, or start with `~`.

For example, to keep storage inside your checkout:

```bash
python main.py --logs-root ./logs --plots-root ./plots --data-root ./datasets
```

The notebooks use the same environment variables and contain optional root settings in their first code cell.
Their log paths retain the existing scenario, seed, dataset, and method subdirectories below the selected log root.
Existing output writers create their output directories as needed. Reading or analyzing existing logs still requires
the corresponding input files.

### Historical Review Runs

`--scenario-a-review` reruns an experiment using a saved configuration from an earlier run. For example, with
Scenario A-a, seed 42, MNIST, and FedTNT (`fedex`), the selected log root must contain:

```text
scenario_a_a/swap_seed42_pre_agg/MNIST/
├── backup/saved_logs_fedex/
│   ├── client_log.pkl
│   └── strategy_config_log.pkl
└── saved_logs_fedex/
```

Point `--logs-root` or `FEDTNT_LOG_ROOT` to a directory containing those saved inputs. Changing the storage root
does not create historical results or configurations. Fresh experiments configured in `main.py` generate new logs
without using this historical review mode.

## Key Configuration Areas

- Dataset: `dataset_name` in the `FederatedNetwork(...)` constructor.
- Clients: `num_iid_client_instances` and `num_noniid_client_instances`.
- Server topology: `server_tree_layout`.
- Drift behavior: `drift_specifications`.
- Recovery method: `drift_recovery_parameters["recovery_method"]`.
- Output paths: arguments passed to `fed_net.run_simulation(...)`.

## Outputs

Simulation outputs are written to the paths passed into `run_simulation()`:

- Plots are saved below the configured plot root (default `~/FedTNT/plots`).
- Logs are saved below the configured log root (default `~/FedTNT/logs`).

The exact location depends on the active experiment block in `main.py`.

## Notes

- `venv/`, `.git/`, and IDE metadata are not part of the project source.
- Generated plot files under `plots/` are outputs, not core simulation logic.
- The experiment blocks in `main.py` are intentionally verbose because they document different research scenarios and ablation runs.
