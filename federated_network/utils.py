"""
Description: This script contains utility functions required for operations of the federated network.

Author: Anonymous
Date: 09-12-2024
Version: 1.0
"""

import copy
from typing import List, OrderedDict, Dict, Any

import constants
import numpy as np
import torch
from data.utils import get_dataset_targets, get_num_classes_from_dataset
from drift_concepts.drift import apply_drift, Drift
from federated_network.client import (
    set_parameters,
    Client,
    change_client_drift_recovery_method,
    set_client_drift_ids,
)
from federated_network.server import Server, change_server_aggregation_strategy
from strategy.FedCollab import (
    choice_to_coalitions,
    compute_beta,
    compute_label_distribution_distance,
    compute_discriminator_distance,
    get_client_sample_counts,
    solve_collaboration_structure,
)
from strategy.FedRC import fedrc


def equal_distribution(num_clients: int, num_servers: int) -> List[int]:
    """
    Distribute clients as evenly as possible across servers.
    :param num_clients: Number of clients.
    :param num_servers: Number of servers.
    :return: List of integers representing the number of clients assigned to each server.
    """
    base_clients = num_clients // num_servers
    extra_clients = num_clients % num_servers

    # Distribute extra clients to the first few servers
    return [base_clients + (1 if i < extra_clients else 0) for i in range(num_servers)]


def first_server_lead_distribution(num_clients: int, num_servers: int) -> List[int]:
    """
    The 0th indexed (first server) get all the clients, others get none.
    :param num_clients: Number of clients.
    :param num_servers: Number of servers.
    :return: List of integers representing the number of clients assigned to each server.
    """
    return [num_clients] + [0] * (num_servers - 1)


def initialize_fedcollab_state(
    clients: List[Client], trainset, drift_recovery_parameters: Dict
) -> Dict:
    """
    Initialize FedCollab sample quantities, distance matrix, and solved coalitions.
    :param clients: List of clients in the federated network.
    :param trainset: Full training dataset, used to infer the number of classes.
    :param drift_recovery_parameters: Drift recovery parameters from the experiment configuration.
    :return: FedCollab state dictionary.
    """
    sample_counts = get_client_sample_counts(clients)
    beta = compute_beta(sample_counts)
    num_classes = get_num_classes_from_dataset(trainset)

    if drift_recovery_parameters['fedcollab_distance_method'] == 'label_distribution':
        distance_matrix = compute_label_distribution_distance(clients, num_classes)
    elif drift_recovery_parameters['fedcollab_distance_method'] == 'discriminator':
        distance_matrix = compute_discriminator_distance(
            clients,
            num_classes,
            divergence=drift_recovery_parameters['fedcollab_discriminator_divergence'],
            model_type=drift_recovery_parameters['fedcollab_discriminator_model'],
            rounds=drift_recovery_parameters['fedcollab_discriminator_rounds'],
            iters=drift_recovery_parameters['fedcollab_discriminator_iters'],
            batch_size=drift_recovery_parameters['fedcollab_discriminator_batch_size'],
            lr=drift_recovery_parameters['fedcollab_discriminator_lr'],
            optimizer_name=drift_recovery_parameters['fedcollab_discriminator_optimizer'],
            eval_rounds=drift_recovery_parameters['fedcollab_discriminator_eval_rounds'],
            early_stop=drift_recovery_parameters['fedcollab_discriminator_early_stop'],
        )
    else:
        raise ValueError(
            "Unsupported FedCollab distance method: "
            + str(drift_recovery_parameters['fedcollab_distance_method'])
        )

    choice, solver_error, solver_logs = solve_collaboration_structure(
        distance_matrix=distance_matrix,
        total_samples=sample_counts.sum(),
        beta=beta,
        c=drift_recovery_parameters['fedcollab_c'],
        max_iter=drift_recovery_parameters['fedcollab_solver_iterations'],
        restarts=drift_recovery_parameters['fedcollab_solver_restarts'],
        seed=drift_recovery_parameters['fedcollab_solver_seed'],
    )

    return {
        'sample_counts': sample_counts,
        'beta': beta,
        'distance_matrix': distance_matrix,
        'choice': choice,
        'solver_error': solver_error,
        'solver_logs': solver_logs,
        'coalitions': choice_to_coalitions(choice),
    }


def build_client_sample_counts_log(clients: List[Client]) -> Dict[int, int]:
    """
    Build a client sample-count log keyed by client ID.
    :param clients: List of clients in the federated network.
    :return: Dictionary of client training sample counts.
    """
    return {client.client_id: len(client.local_trainset) for client in clients}


def build_data_partitioning_log(
    clients: List[Client],
    data_partitioning_parameters: Dict,
    num_iid_client_instances: int,
    num_noniid_client_instances: int,
) -> Dict:
    """
    Build a log describing the initial client data partitions.
    :param clients: List of clients in the federated network.
    :param data_partitioning_parameters: Data partitioning configuration.
    :param num_iid_client_instances: Number of IID clients in the network.
    :param num_noniid_client_instances: Number of non-IID clients in the network.
    :return: Dictionary containing partition settings and per-client label counts.
    """
    return {
        'partitioning_parameters': dict(data_partitioning_parameters),
        'num_iid_client_instances': num_iid_client_instances,
        'num_noniid_client_instances': num_noniid_client_instances,
        'clients': {
            client.client_id: {
                'is_iid': client.iid,
                'train_sample_count': len(client.local_trainset),
                'test_sample_count': len(client.testset),
                'train_label_counts': _get_label_counts(client.local_trainset),
                'test_label_counts': _get_label_counts(client.testset),
            }
            for client in clients
        },
    }


def build_server_state_log(
    server_hierarchy: List[List[Server]], clients: List[Client], recovery_method: str
) -> Dict:
    """
    Build a structural server/client assignment log.
    :param server_hierarchy: Current server hierarchy.
    :param clients: List of clients in the federated network.
    :param recovery_method: Drift recovery method for the run.
    :return: Dictionary describing server layout and client parent servers.
    """
    return {
        'recovery_method': recovery_method,
        'server_hierarchy': [
            [
                {
                    'server_id': server.server_id,
                    'abs_id': server.abs_id,
                    'strategy_name': server.strategy.strategy_name,
                    'client_ids': list(server.client_ids),
                    'child_server_ids': list(server.child_server_ids),
                    'parent_server_id': server.parent_server_id,
                    'drift_id': server.drift_id,
                }
                for server in depth_level
            ]
            for depth_level in server_hierarchy
        ],
        'client_parent_servers': {client.client_id: client.parent_server_id for client in clients},
    }


def _get_label_counts(dataset) -> Dict[int, int]:
    """
    Count labels in a dataset or subset.
    :param dataset: Dataset or Subset to inspect.
    :return: Dictionary of label counts.
    """
    labels = _get_dataset_or_subset_targets(dataset)
    unique_labels, counts = np.unique(labels, return_counts=True)

    return {int(label): int(count) for label, count in zip(unique_labels, counts)}


def _get_dataset_or_subset_targets(dataset) -> np.ndarray:
    """
    Extract labels from a dataset or first-level Subset.
    :param dataset: Dataset or Subset to inspect.
    :return: Labels as a NumPy array.
    """
    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
        targets = get_dataset_targets(dataset.dataset)
        return targets[np.array(dataset.indices)]

    return get_dataset_targets(dataset)


def build_round_aggregation_weights_log(
    server_hierarchy: List[List[Server]], clients: List[Client], sampled_client_ids: List[int]
) -> Dict:
    """
    Build per-round aggregation weights for each server.
    :param server_hierarchy: Current server hierarchy.
    :param clients: List of clients in the federated network.
    :param sampled_client_ids: Client IDs selected for this round.
    :return: Dictionary containing normalized aggregation weights per hierarchy level.
    """
    client_map = {client.client_id: client for client in clients}
    sampled_client_ids = set(sampled_client_ids)
    levels = []

    for depth_level, servers_at_level in enumerate(server_hierarchy):
        server_logs = []
        is_leaf_level = depth_level == len(server_hierarchy) - 1

        for server in servers_at_level:
            if is_leaf_level:
                participating_client_ids = [
                    client_id
                    for client_id in server.client_ids
                    if client_id in sampled_client_ids and client_id in client_map
                ]
                sample_counts = {
                    client_id: len(client_map[client_id].local_trainset)
                    for client_id in participating_client_ids
                }
                total_samples = sum(sample_counts.values())
                weights = (
                    {
                        client_id: sample_counts[client_id] / total_samples
                        for client_id in participating_client_ids
                    }
                    if total_samples > 0
                    else {}
                )

                server_logs.append(
                    {
                        'server_id': server.server_id,
                        'strategy_name': server.strategy.strategy_name,
                        'aggregation_source': 'clients',
                        'client_ids': list(server.client_ids),
                        'participating_client_ids': participating_client_ids,
                        'sample_counts': sample_counts,
                        'aggregation_weights': weights,
                    }
                )
            else:
                child_server_ids = list(server.child_server_ids)
                child_weight = 1.0 / len(child_server_ids) if child_server_ids else 0.0
                server_logs.append(
                    {
                        'server_id': server.server_id,
                        'strategy_name': server.strategy.strategy_name,
                        'aggregation_source': 'child_servers',
                        'child_server_ids': child_server_ids,
                        'aggregation_weights': {
                            child_server_id: child_weight for child_server_id in child_server_ids
                        },
                    }
                )

        levels.append(server_logs)

    return {'levels': levels}


def build_fedcollab_state_log(fedcollab_state: Dict, drift_recovery_parameters: Dict) -> Dict:
    """
    Build a serializable FedCollab coalition-state log.
    :param fedcollab_state: FedCollab state produced during network initialization.
    :param drift_recovery_parameters: Drift recovery configuration.
    :return: Dictionary containing FedCollab solver inputs and outputs.
    """
    sample_counts = torch.as_tensor(fedcollab_state['sample_counts'])
    beta = torch.as_tensor(fedcollab_state['beta'])
    choice = torch.as_tensor(fedcollab_state['choice'])

    return {
        'distance_method': drift_recovery_parameters['fedcollab_distance_method'],
        'fedcollab_c': drift_recovery_parameters['fedcollab_c'],
        'solver_iterations': drift_recovery_parameters['fedcollab_solver_iterations'],
        'solver_restarts': drift_recovery_parameters['fedcollab_solver_restarts'],
        'solver_seed': drift_recovery_parameters['fedcollab_solver_seed'],
        'update_frequency': drift_recovery_parameters['fedcollab_update_frequency'],
        'discriminator_divergence': drift_recovery_parameters['fedcollab_discriminator_divergence'],
        'discriminator_model': drift_recovery_parameters['fedcollab_discriminator_model'],
        'discriminator_rounds': drift_recovery_parameters['fedcollab_discriminator_rounds'],
        'discriminator_iters': drift_recovery_parameters['fedcollab_discriminator_iters'],
        'discriminator_batch_size': drift_recovery_parameters['fedcollab_discriminator_batch_size'],
        'discriminator_lr': drift_recovery_parameters['fedcollab_discriminator_lr'],
        'discriminator_optimizer': drift_recovery_parameters['fedcollab_discriminator_optimizer'],
        'discriminator_eval_rounds': drift_recovery_parameters[
            'fedcollab_discriminator_eval_rounds'
        ],
        'discriminator_early_stop': drift_recovery_parameters['fedcollab_discriminator_early_stop'],
        'sample_counts': {
            client_id: int(sample_counts[client_id].item())
            for client_id in range(len(sample_counts))
        },
        'beta': {client_id: float(beta[client_id].item()) for client_id in range(len(beta))},
        'distance_matrix': _to_serializable(fedcollab_state['distance_matrix']),
        'choice': {client_id: int(choice[client_id].item()) for client_id in range(len(choice))},
        'coalitions': [list(coalition) for coalition in fedcollab_state['coalitions']],
        'solver_error': float(torch.as_tensor(fedcollab_state['solver_error']).item()),
    }


def build_ditto_state_log(clients: List[Client], drift_recovery_parameters: Dict) -> Dict:
    """
    Build a serializable Ditto state and configuration log.
    :param clients: List of clients in the federated network.
    :param drift_recovery_parameters: Drift recovery configuration.
    :return: Dictionary containing Ditto configuration and client state.
    """
    ditto_keys = [
        'ditto_lambda',
        'ditto_learning_rate',
        'ditto_personal_epochs',
        'ditto_dynamic_lambda',
        'ditto_lambda_candidates',
        'ditto_eval_personalized',
    ]

    return {
        'recovery_method': drift_recovery_parameters['recovery_method'],
        'ditto_parameters': {key: drift_recovery_parameters.get(key) for key in ditto_keys},
        'primary_client_log': constants.Logs.CLIENT_LOG,
        'primary_client_log_model': 'local/upload',
        'personalized_client_log': (
            constants.Logs.DITTO_PERSONALIZED_CLIENT_LOG
            if drift_recovery_parameters.get('ditto_eval_personalized', True)
            else None
        ),
        'personalized_drifted_class_log': (
            constants.Logs.DITTO_PERSONALIZED_DRIFTED_CLASS_LOG
            if drift_recovery_parameters.get('ditto_eval_personalized', True)
            else None
        ),
        'selected_lambda_log': (
            constants.Logs.DITTO_SELECTED_LAMBDA_LOG
            if drift_recovery_parameters.get('ditto_dynamic_lambda', False)
            else None
        ),
        'clients': {
            client.client_id: {
                'ditto_initialized': bool(client.ditto_initialized),
                'has_personal_model': client.ditto_personal_model is not None,
                'personalized_evaluation_enabled': bool(
                    client.ditto_parameters['ditto_eval_personalized']
                ),
                'selected_lambda': client.ditto_selected_lambda,
                'selected_lambdas': list(client.ditto_selected_lambdas),
            }
            for client in clients
        },
    }


def _to_serializable(value):
    """Convert tensors and nested containers into pickle/CSV-friendly Python values."""
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_serializable(item) for item in value)
    return value


def link_server_hierarchy(server_hierarchy: List[List[Server]]) -> None:
    """
    Link the servers in the hierarchy using a flexible-binary tree structure.
    :param server_hierarchy: List of servers in the hierarchy, where each list represents a level.
    :return: None
    """
    for depth_level in range(len(server_hierarchy) - 1, 0, -1):  # Start from the second-last level
        child_servers = server_hierarchy[depth_level]
        parent_servers = server_hierarchy[depth_level - 1]

        # Divide child servers evenly among parent servers
        num_parents = len(parent_servers)
        num_children = len(child_servers)
        children_per_parent = num_children // num_parents
        extra_children = num_children % num_parents  # Distribute extra children

        child_index = 0  # Track current child server index
        for i, parent_server in enumerate(parent_servers):
            # Assign children to the current parent
            assigned_children = children_per_parent + (1 if i < extra_children else 0)

            for _ in range(assigned_children):
                child_server = child_servers[child_index]
                child_server.parent_server_id = parent_server.server_id
                parent_server.child_server_ids.append(child_server.server_id)
                child_index += 1


def link_clients_to_servers(leaf_servers: List[Server], clients: List[List[Client]]) -> None:
    """
    Determines how the distribution of the clients to the servers at the leaves of the hierarchy should be done. Then
    links the servers to the clients accordingly.
    :param leaf_servers: List of servers at the leaves of the hierarchy
    :param clients: List of client instances
    :return: None
    """
    # Distribute the clients to the servers according to a given ratio (e.g., equally, etc.)
    num_servers = len(leaf_servers)

    for _clients in list(filter(len, clients)):  # Skip empty client lists
        # Get the distribution based on the strategy
        # client_distribution = equal_distribution(len(_clients), num_servers)
        client_distribution = first_server_lead_distribution(len(_clients), num_servers)

        if sum(client_distribution) != len(_clients):
            raise ValueError("The distribution strategy must allocate all clients.")

        # Number of clients already linked to the servers
        linked_client_count = 0

        # Distribute clients to servers in a sequence of ascending order of client IDs
        for i, server in enumerate(leaf_servers):
            server.client_ids.extend(
                _clients[j].client_id
                for j in range(linked_client_count, linked_client_count + client_distribution[i])
            )

            # Assign the server ID to the respective clients to which they are connected to
            # Build a quick-access map from client_id to client instance
            client_map = {client.client_id: client for client in _clients}

            # Assign parent server ID using direct lookup
            for _id in server.client_ids:
                client = client_map.get(_id)
                if client and client.parent_server_id is None:
                    client.parent_server_id = server.server_id

            linked_client_count += client_distribution[i]


def link_clients_to_servers_by_coalition(
    clients: List[Client], leaf_servers: List[Server], coalitions: List[List[int]]
) -> None:
    """
    Link clients to FedCollab coalition servers.
    :param clients: List of all client instances in the network.
    :param leaf_servers: List of servers representing FedCollab coalitions.
    :param coalitions: List of solved FedCollab coalitions, containing client IDs.
    :return: None
    """
    if len(leaf_servers) != len(coalitions):
        raise ValueError("FedCollab requires one leaf server per solved coalition.")

    client_map = {client.client_id: client for client in clients}

    for server in leaf_servers:
        server.client_ids = []

    for coalition_idx, coalition in enumerate(coalitions):
        server = leaf_servers[coalition_idx]
        for client_id in coalition:
            if client_id not in client_map:
                raise ValueError(
                    "FedCollab coalition references unknown client ID: " + str(client_id)
                )

            client = client_map[client_id]
            client.parent_server_id = server.server_id
            server.client_ids.append(client_id)


def apply_drift_to_clients(drift: Drift, all_clients: list[Client]) -> None:
    """
    Apply drift to the selected clients in the network if necessary.
    :param drift: Drift instance
    :param all_clients: List of all client instances
    :return: None
    """
    # Apply drift to the clients
    if drift.is_drift:
        # Sample data from the drift applied datasets
        _ = apply_drift(all_clients, drift)

        # Sampling clients refreshly after drift
        for client in all_clients:
            client.sample_data()  # refresh loaders from drifted datasets
    else:
        for client in all_clients:
            # Sample data from the original datasets
            client.sample_data()


def train_client_models(
    all_clients,
    sampled_client_ids,
    servers: List[Server],
    drift: Drift,
    simulation_parameters: Dict,
    drift_recovery_method: str,
    dataset_name: str,
    verbose: bool = False,
) -> List:
    """
    Train the client models in the network while applying drift if necessary.
    :param all_clients: List of all client instances
    :param sampled_client_ids: List of sampled client IDs
    :param servers: List of Server instance at a given depth level
    :param drift: Drift instance
    :param simulation_parameters: Parameters specifying the simulation scenarios
    :param drift_recovery_method: Drift recovery method to be used by the clients
    :param verbose: Flag to enable verbose logging
    :param dataset_name: Name of the dataset
    :return: List of loss and accuracy of each client after training
    """
    round_client_loss_and_accuracy = []
    round_class_loss_and_accuracy = []
    is_server_adaptability = simulation_parameters['is_server_adaptability']
    is_evaluate_downloaded_global_model = simulation_parameters[
        'is_evaluate_downloaded_global_model'
    ]

    if is_server_adaptability and is_evaluate_downloaded_global_model:
        raise ValueError(
            "Choose only one client evaluation timing: is_server_adaptability or "
            "is_evaluate_downloaded_global_model."
        )

    if verbose:
        print("Training client models...")

    for client in all_clients:
        # Get the server to which the client is connected
        server = servers[client.parent_server_id]

        if client.client_id in sampled_client_ids:
            # If the client is sampled in this global training round, then execute the following

            if verbose:
                print(
                    'server:' + str(server.server_id) + ' -> ' + 'client:' + str(client.client_id)
                )

            if is_server_adaptability:
                # Evaluate the current client model before downloading the server model.
                round_client_loss_and_accuracy.append(client.evaluate())

            # Download the server model parameters to the client.
            if not server.strategy.strategy_name in [
                constants.RecoveryAlgorithm.FEDEX,
                constants.RecoveryAlgorithm.FEDAU,
            ] or (
                is_evaluate_downloaded_global_model
                and server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDAU
            ):
                # FedEx strategy have already done this in network.model_distribution_fedex and
                # network.model_distribution_fedrc functions.
                # FedAU does this inside the client.fit() function.
                set_parameters(client.model, server.model.state_dict())

            if is_evaluate_downloaded_global_model:
                # Evaluate the downloaded server/global model on the client test data before local training.
                round_client_loss_and_accuracy.append(client.evaluate())

            # Train the client models using the server aggregated parameters
            client.learning_rate_round = drift.current_round
            expected_learning_rate = client.get_expected_fit_learning_rate(
                drift.drifted_client_indices
            )
            client.fit(
                drift.is_drift,
                drift.is_drift_end,
                server.model.state_dict(),
                client.client_id,
                client.drift_recovery_method,
                drift.drifted_client_indices,
                dataset_name,
                expected_learning_rate=expected_learning_rate,
            )
        else:
            # If the client is not sampled, keep its current model for this round.
            if is_server_adaptability:
                round_client_loss_and_accuracy.append(client.evaluate())

        if not is_server_adaptability and not is_evaluate_downloaded_global_model:
            # Evaluate the adaptability of the client models to the data
            round_client_loss_and_accuracy.append(client.evaluate())
            # Evaluate class-wise performance for drifted classes
            drifted_classes = {
                v for pairs in drift.drift_pattern_id_map.values() for tup in pairs for v in tup
            }
            round_class_loss_and_accuracy.append(
                client.evaluate_classwise_accuracy(drifted_classes)
            )

    return round_client_loss_and_accuracy, round_class_loss_and_accuracy


def update_progress(_round, num_training_rounds, verbose=True) -> None:
    """
    Update the progress of the simulation
    :param _round: Current simulation iteration number
    :param num_training_rounds: Total number of training rounds
    :param verbose: Flag to enable verbose logging
    :return: None
    """
    progress = (_round / num_training_rounds) * 100
    if verbose:
        print(f"\rSimulation Percentage completed: {progress:.2f}%", end="", flush=True)


def link_clients_to_servers_by_drift_id(clients: List[Client], server_hierarchy: List[Any]) -> None:
    """
    Clustering clients to servers based on their drift IDs.
    :param clients: List of client instances
    :param server_hierarchy: List of servers in the hierarchy
    :return: None
    """
    for server in server_hierarchy:
        server.client_ids = []  # reset the server's client IDs

        for client in clients:
            if client.drift_id == server.drift_id:
                client.parent_server_id = server.server_id
                server.client_ids.append(client.client_id)


def handle_after_drift_configurations(
    drift: Drift,
    server_hierarchy: List[Any],
    drift_recovery_parameters: Dict,
    clients: List[Client],
) -> None:
    """
    Set parameter configurations for the operations after the drift ends.
    :param drift: Drift instance
    :param server_hierarchy: List of servers in the hierarchy
    :param drift_recovery_parameters: Parameters specifying the drift recovery strategies
    :param clients: List of client instances
    :return: None
    """
    if drift.is_drift:  # execute only once: after the drift period ends
        if not drift_recovery_parameters['recovery_method'] == constants.RecoveryAlgorithm.FEDRC:
            # Ditto is the selected personalized-FL method for the run, not a transient drift-only fallback.
            server_recovery_method = drift_recovery_parameters['base_aggregation_method']
            client_recovery_method = drift_recovery_parameters['base_aggregation_method']
            if drift_recovery_parameters['recovery_method'] == constants.RecoveryAlgorithm.DITTO:
                server_recovery_method = constants.RecoveryAlgorithm.DITTO
                client_recovery_method = constants.RecoveryAlgorithm.DITTO

            # Change the aggregation strategy outside the drift window.
            change_server_aggregation_strategy(server_hierarchy, server_recovery_method, drift)

            if (
                not drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.FLUID
            ):
                # Change the clients' recovery method.
                change_client_drift_recovery_method(
                    clients, client_recovery_method, drift.drifted_client_indices
                )
            else:
                # FLUID
                # Change the clients' (only the drift affected clients) drift recovery method
                change_client_drift_recovery_method(
                    clients, constants.RecoveryAlgorithm.FLUID, drift.drifted_client_indices
                )

        drift.is_drift = False


def handle_in_drift_configurations(
    drift: Drift,
    server_hierarchy: List[Any],
    drift_recovery_parameters: Dict,
    clients: List[Client],
) -> None:
    """
    Set parameter configurations for the operations happening during the drift periods.
    :param drift: Drift instance
    :param server_hierarchy: List of servers in the hierarchy
    :param drift_recovery_parameters: Parameters specifying the drift recovery strategies
    :param clients: List of client instances
    :return: None
    """
    if not drift.is_drift:  # execute only once: at the beginning of the drift step
        # The server aggregation strategy needs to change for the FedAU's case, at the start of the drift step.
        change_server_aggregation_strategy(
            server_hierarchy, drift_recovery_parameters['recovery_method'], drift
        )

        # Change the clients' (all of them) drift recovery method. (This is not needed for Oracle.)
        change_client_drift_recovery_method(
            clients, drift_recovery_parameters['recovery_method'], drift.drifted_client_indices
        )

        drift.is_drift = True  # Drift occurs in the current step

    drift.current_drift_step += 1  # Move to the next drift step

    # For Oracle: Assign each drift affected client a drift group
    if not drift.is_synchronous:
        # set the drifted_client_indices to the current_drift_step's drifted client indices
        drift.drifted_client_indices = drift.drift_clustered_client_indices[
            drift.current_drift_step
        ]

        set_client_drift_ids(
            clients,
            drift.drifted_client_indices,
            drift.unique_drift_ids,
            drift.drift_patterns_over_time[drift.current_drift_step],
        )
        if drift_recovery_parameters['recovery_method'] == constants.RecoveryAlgorithm.ORACLE:
            # Cluster clients to servers based on their drift IDs
            link_clients_to_servers_by_drift_id(clients, server_hierarchy[-1])

    # should not happen in LABEL_SWAP_ONCE's case, because apply_drift() is called once in that case
    if not drift.drift_mode == constants.DriftMode.LABEL_SWAP_ONCE:
        drift.is_already_applied = False  # Reset the flag to apply drift again in the next step


def handle_drift_for_round(
    round_idx: int,
    drift: Drift,
    server_hierarchy: List[Any],
    drift_recovery_parameters: Dict,
    clients: List[Client],
) -> None:
    """
    Update drift state for the given round and switch server aggregation when needed.
    Mutates `drift.is_drift` and `drift.current_drift_step` and calls `change_aggregation_strategy` when
    entering/exiting drift steps.
    By default, the initial server aggregation strategy is FedAvg for non-clustering approaches (else Oracle or FedRC).
    :param round_idx: Current training round index
    :param drift: Drift instance
    :param server_hierarchy: List of servers in the hierarchy
    :param drift_recovery_parameters: Parameters specifying the drift recovery strategies
    :param clients: List of client instances
    :return: None
    """
    drift.current_round = round_idx

    # An opt-in FLUID experiment treats the final label change as the end of
    # the drift window. Apply that change before switching to rapid retraining.
    if (
        drift_recovery_parameters.get('fluid_final_onset_at_end', False)
        and round_idx == drift.drift_end_round
        and drift.is_drift
        and drift.current_drift_step + 1 == len(drift.drift_patterns_over_time) - 1
    ):
        if (
            drift_recovery_parameters['recovery_method'] != constants.RecoveryAlgorithm.FLUID
            or drift.drift_mode != constants.DriftMode.LABEL_SWAP_INCREMENTAL_STEPS
        ):
            raise ValueError('Final-onset transition supports FLUID incremental label swaps only.')
        handle_in_drift_configurations(drift, server_hierarchy, drift_recovery_parameters, clients)
        previous_methods = [client.drift_recovery_method for client in clients]
        try:
            # There is no auxiliary phase at this onset: FLUID switches to RRT.
            for client in clients:
                client.drift_recovery_method = constants.RecoveryAlgorithm.FEDAVG
            apply_drift(clients, drift)
        finally:
            for client, method in zip(clients, previous_methods):
                client.drift_recovery_method = method

    # Outside the global drift window
    if round_idx < drift.drift_start_round or round_idx >= drift.drift_end_round:
        # parameter updates for the operations after the drift ends
        handle_after_drift_configurations(
            drift, server_hierarchy, drift_recovery_parameters, clients
        )

        # Mark the end of the drift (in contrast to the before the drift starts), only once
        if round_idx >= drift.drift_end_round and not drift.is_drift_end:
            drift.is_drift_end = True
        return
    else:  # Inside the global drift window
        next_drift_step_round = drift.drift_step_rounds[drift.current_drift_step + 1]
        if round_idx >= next_drift_step_round:
            # parameter updates for the next drift step
            handle_in_drift_configurations(
                drift, server_hierarchy, drift_recovery_parameters, clients
            )
