"""
Description: This module defines a federated network.

Author: Anonymous
Date: 19-10-2024
Version: 1.0
"""

import random
import time
import math
from typing import List

import constants
from data.dataset_loader import load_datasets
from data.utils import (
    convert_dataset_to_loader,
    split_iid_dataset,
    split_noniid_dataset,
    get_unique_labels_per_subset,
    split_mnist_training_validation,
)
from drift_concepts.drift import drift_fn
from federated_network.client import client_fn, Client, client_initial_training
from federated_network.server import (
    server_fn,
    model_aggregation,
    model_distribution_fedex,
    server_hierarchy_evaluate,
    model_distribution_fedrc,
    model_distribution_hierarchy,
    change_server_aggregation_strategy,
    get_server_client_distances,
)
from federated_network.utils import (
    update_progress,
    link_server_hierarchy,
    train_client_models,
    link_clients_to_servers,
    handle_drift_for_round,
    apply_drift_to_clients,
    initialize_fedcollab_state,
    link_clients_to_servers_by_coalition,
    build_client_sample_counts_log,
    build_server_state_log,
    build_round_aggregation_weights_log,
    build_fedcollab_state_log,
    build_ditto_state_log,
    build_data_partitioning_log,
)
from log_utils.analysis_functions import (
    compute_client_average_metrics,
    compute_server_average_metrics,
    split_clients_loss_and_accuracy,
    convert_fedrc_metrics_to_pairs,
)
from log_utils.logging import write_logs, write_structured_log
from plot_utils.plotting import (
    plot_client_performance_vs_rounds,
    plot_server_performance_vs_rounds,
    plot_dataset_distribution,
    plot_client_avg_performance_vs_rounds,
    plot_fedcollab_distance_matrix,
    plot_fedcollab_coalition_sizes,
)


class FederatedNetwork:
    def __init__(
        self,
        num_iid_client_instances,
        num_noniid_client_instances,
        server_tree_layout,
        num_training_rounds,
        dataset_name,
        drift_specs,
        simulation_parameters,
        drift_recovery_parameters,
        learning_rates=None,
        client_select_fraction=0.5,
        minibatch_size=128,
        num_local_epochs=3,
        data_partitioning_parameters=None,
        learning_rate_seed=None,
    ):
        # Dataset name
        self.dataset_name = dataset_name

        # Store data partitioning settings while preserving the current default behavior.
        if data_partitioning_parameters is None:
            data_partitioning_parameters = dict(
                noniid_partitioning_strategy=constants.DatasetPartitionDistribution.PATHOLOGICAL,
                dirichlet_alpha=1.0,
                dirichlet_seed=None,
                dirichlet_min_partition_size=1,
            )
        self.data_partitioning_parameters = data_partitioning_parameters

        # Fraction of clients to be selected for each round (represented by C in originally by McMahan et al. 2017)
        self.client_select_fraction = client_select_fraction

        # Minibatch size for each client (represented by B in originally by McMahan et al. 2017)
        self.minibatch_size = minibatch_size

        # Number of local epochs for each client (represented by E in originally by McMahan et al. 2017)
        self.num_local_epochs = num_local_epochs

        # Number of training rounds
        self.num_training_rounds = num_training_rounds

        # Number of client instances with IID data
        self.num_iid_client_instances = num_iid_client_instances

        # Number of client instances with non-IID data and IID data
        self.num_noniid_client_instances = num_noniid_client_instances
        self.num_iid_client_instances = num_iid_client_instances
        self.num_client_instances = num_iid_client_instances + num_noniid_client_instances

        # Load the dataset
        self.trainset, self.testset = load_datasets(dataset_name)

        # Opt-in tuning split; the simulation loop evaluates validation data as usual.
        if self.data_partitioning_parameters.get('validation_fraction', 0):
            if dataset_name not in [
                constants.DatasetNames.MNIST,
                constants.DatasetNames.F_MNIST,
                constants.DatasetNames.CIFAR_10,
            ]:
                raise ValueError(
                    'The sensitivity validation split supports MNIST, Fashion-MNIST and CIFAR-10.'
                )
            self.trainset, self.testset = split_mnist_training_validation(
                self.trainset,
                self.data_partitioning_parameters['validation_fraction'],
                self.data_partitioning_parameters['validation_seed'],
            )

        # Partition the data set into subsets for each client
        # Configure partitioning distribution on the non-IID clients.
        noniid_partitioning_strategy = self.data_partitioning_parameters.get(
            'noniid_partitioning_strategy', constants.DatasetPartitionDistribution.PATHOLOGICAL
        )
        dirichlet_alpha = self.data_partitioning_parameters.get('dirichlet_alpha', 1.0)
        dirichlet_seed = self.data_partitioning_parameters.get('dirichlet_seed', None)
        dirichlet_test_seed = dirichlet_seed + 1 if dirichlet_seed is not None else None
        dirichlet_min_partition_size = self.data_partitioning_parameters.get(
            'dirichlet_min_partition_size', 1
        )
        partitioned_noniid_trainsets = split_noniid_dataset(
            self.trainset,
            self.num_client_instances,
            noniid_partitioning_strategy,
            dirichlet_alpha,
            dirichlet_seed,
            dirichlet_min_partition_size,
        )
        partitioned_noniid_testsets = split_noniid_dataset(
            self.testset,
            self.num_client_instances,
            noniid_partitioning_strategy,
            dirichlet_alpha,
            dirichlet_test_seed,
            dirichlet_min_partition_size,
        )
        partitioned_iid_trainsets = split_iid_dataset(self.trainset, self.num_client_instances)
        partitioned_iid_testsets = split_iid_dataset(self.testset, self.num_client_instances)

        # Pick num_noniid_client_instances number of random client instances from the partitioned non-IID datasets
        # Not implemented
        # Pick num_iid_client_instances number of random client instances from the partitioned IID datasets
        # Not implemented

        # For debugging purposes
        _labels_iid = get_unique_labels_per_subset(self.trainset, partitioned_iid_trainsets)
        _labels_noniid = get_unique_labels_per_subset(self.trainset, partitioned_noniid_trainsets)
        _labels_iid_test = get_unique_labels_per_subset(self.testset, partitioned_iid_testsets)
        _labels_noniid_test = get_unique_labels_per_subset(
            self.testset, partitioned_noniid_testsets
        )

        # Concept drift properties
        self.drift = drift_fn(self.num_client_instances, num_training_rounds, drift_specs)

        # Simulation parameters
        self.simulation_parameters = simulation_parameters

        # Drift recovery parameters
        self.drift_recovery_parameters = drift_recovery_parameters

        # Determine the cluster count based on the recovery method
        if self.drift_recovery_parameters['recovery_method'] == constants.RecoveryAlgorithm.FEDRC:
            _cluster_count = self.drift_recovery_parameters['fedrc_cluster_count']
        elif (
            self.drift_recovery_parameters['recovery_method'] == constants.RecoveryAlgorithm.ORACLE
        ):
            _cluster_count = self.drift_recovery_parameters['cluster_count']
            server_tree_layout = [
                _cluster_count
            ]  # Oracle method uses a flat server structure, with each server representing a cluster base
        else:
            # For all the other strategies, cluster size is 1, if not specified otherwise
            _cluster_count = 1

        _drifted_sample_proportion = drift_specs['async_drift_specs']['drifted_sample_proportion']
        # Create client instances
        self.noniid_clients = [
            client_fn(
                i,
                False,  # Non-IID clients
                self.num_local_epochs,
                self.minibatch_size,
                [partitioned_noniid_trainsets[i], partitioned_noniid_testsets[i]],
                self.drift_recovery_parameters['recovery_method'],
                _drifted_sample_proportion,
                _cluster_count,
                # for FedRC, each client maintains the same number of local models as the multiple global models the server maintains
                dataset_name,
                learning_rates,
                self.drift_recovery_parameters,
            )
            for i in range(num_noniid_client_instances)
        ]

        self.iid_clients = [
            client_fn(
                i + num_noniid_client_instances,
                True,  # IID clients
                self.num_local_epochs,
                self.minibatch_size,
                [partitioned_iid_trainsets[i], partitioned_iid_testsets[i]],
                self.drift_recovery_parameters['recovery_method'],
                _drifted_sample_proportion,
                _cluster_count,
                dataset_name,
                learning_rates,
                self.drift_recovery_parameters,
            )
            for i in range(num_iid_client_instances)
        ]

        # Combine all clients into a single list
        self.clients = self.noniid_clients + self.iid_clients

        if learning_rates and learning_rates.get('learning_rate_mode') == 'drifted_only':
            self._assign_client_learning_rate_groups(
                learning_rates['client_learning_rate_groups'], learning_rate_seed
            )

        # FedCollab solves the client collaboration structure before server creation. Then the server hierarchy is
        # flattened so each solved coalition can be represented by one server.
        if (
            self.drift_recovery_parameters['recovery_method']
            == constants.RecoveryAlgorithm.FEDCOLLAB
        ):
            self.fedcollab_state = initialize_fedcollab_state(
                self.clients, self.trainset, self.drift_recovery_parameters
            )
            server_tree_layout = [len(self.fedcollab_state['coalitions'])]
        else:
            self.fedcollab_state = None

        # Create instances for servers at each level of the server tree
        server_hierarchy = []
        absolute_index = 0

        for depth_level in range(len(server_tree_layout)):
            # For each level in the tree, create a list of server instances, by passing the absolute index
            servers_at_level = [
                server_fn(
                    server_id,
                    self.dataset_name,
                    absolute_index + i,
                    self.drift_recovery_parameters['recovery_method'],
                    self.drift_recovery_parameters['fedex_alpha'],
                    _cluster_count,
                )
                for i, server_id in enumerate(range(server_tree_layout[depth_level]))
            ]

            server_hierarchy.append(servers_at_level)
            absolute_index += server_tree_layout[depth_level]

        self.server_hierarchy = server_hierarchy

        # Link servers in the hierarchical structure
        link_server_hierarchy(self.server_hierarchy)

        # Distribute the clients to the leaf servers
        if (
            self.drift_recovery_parameters['recovery_method']
            == constants.RecoveryAlgorithm.FEDCOLLAB
        ):
            link_clients_to_servers_by_coalition(
                self.clients, self.server_hierarchy[-1], self.fedcollab_state['coalitions']
            )
        else:
            link_clients_to_servers(
                self.server_hierarchy[-1], [self.noniid_clients, self.iid_clients]
            )

    def _assign_client_learning_rate_groups(self, groups, seed):
        """
        Assign clients to fixed learning-rate groups using deterministic group sizes.
        :param groups: Learning-rate group definitions with fractions and rates.
        :param seed: Seed used to shuffle client assignment order.
        :return: None
        """
        client_count = len(self.clients)
        exact_group_sizes = [group['fraction'] * client_count for group in groups]
        group_sizes = [math.floor(size) for size in exact_group_sizes]
        remaining_clients = client_count - sum(group_sizes)
        remainder_order = sorted(
            range(len(groups)),
            key=lambda group_id: (exact_group_sizes[group_id] - group_sizes[group_id], -group_id),
            reverse=True,
        )
        for group_id in remainder_order[:remaining_clients]:
            group_sizes[group_id] += 1

        assignment_order = list(self.clients)
        random.Random(0 if seed is None else seed).shuffle(assignment_order)

        client_offset = 0
        for group_id, group_size in enumerate(group_sizes):
            for client in assignment_order[client_offset : client_offset + group_size]:
                client.learning_rate_group_id = group_id
            client_offset += group_size

    def sample_clients(self) -> List[Client]:
        """Sample clients from the client pool and returns a list of client instances"""
        if self.client_select_fraction >= 1:
            return self.clients
        if self.client_select_fraction <= 0:
            raise ValueError("client_select_fraction must be greater than 0.")

        sample_count = max(1, int(self.client_select_fraction * len(self.clients)))
        return random.sample(self.clients, sample_count)

    def run_simulation(self, file_save_path=None, log_save_path=None) -> None:
        """
        Run the simulation for the specified number of rounds
        :param file_save_path: Path to save the logs_
        :param log_save_path: Path to save the logs_
        :return: None
        """
        clients_loss_and_accuracy = (
            []
        )  # Store the loss and accuracy of the all the clients at each round
        class_loss_and_accuracy = (
            []
        )  # Store the loss and accuracy of each class of all the clients at each round
        sampled_clients_in_each_round = []  # To keep track of the client IDs sampled in each round
        server_state_in_each_round = []  # Store server/client assignment state at each round
        aggregation_weights_in_each_round = []  # Store train-size aggregation weights at each round
        server_loss_and_accuracy = (
            []
        )  # Store the loss and accuracy at each level of the server hierarchy
        client_model_distance = []  # Store the model distances of the clients at each round
        client_layer_distance = []  # Store the model distances of the clients at each round
        ditto_personalized_clients_loss_and_accuracy = (
            []
        )  # Store Ditto personalized client metrics per round
        ditto_personalized_class_loss_and_accuracy = (
            []
        )  # Store Ditto personalized drifted-class metrics per round
        ditto_selected_lambdas = (
            []
        )  # Store selected Ditto lambdas per client when dynamic lambda is enabled

        # Start the timer
        start_time = time.time()

        # Train the clients initially using their local data
        initial_client_loss_and_accuracy = client_initial_training(
            self.clients,
            self.drift.is_drift,
            self.drift.is_drift_end,
            self.drift_recovery_parameters['recovery_method'],
            self.drift.drifted_client_indices,
        )
        # clients_loss_and_accuracy.append(initial_client_loss_and_accuracy)

        # Load the test set for server evaluation
        server_test_set = convert_dataset_to_loader(
            _dataset=self.testset, _batch_size=self.minibatch_size
        )
        count = 0

        for _round in range(self.num_training_rounds + 1):
            # 1. Add drift to the clients
            handle_drift_for_round(
                _round,
                self.drift,
                self.server_hierarchy,
                self.drift_recovery_parameters,
                self.clients,
            )

            # 2. Sample clients participating in the current round
            sampled_clients = self.sample_clients()

            # Extract the sampled client IDs and store them
            sampled_client_ids = [client.client_id for client in sampled_clients]
            sampled_clients_in_each_round.append(sampled_client_ids)
            server_state_in_each_round.append(
                build_server_state_log(
                    self.server_hierarchy,
                    self.clients,
                    self.drift_recovery_parameters['recovery_method'],
                )
            )
            aggregation_weights_in_each_round.append(
                build_round_aggregation_weights_log(
                    self.server_hierarchy, self.clients, sampled_client_ids
                )
            )

            # 2. Server aggregation (upwards): Aggregate client model parameters to the edge model and edge model
            # parameters to the global model (returns the round_server_loss_and_accuracy, global_avg_loss_and_accuracy
            # after aggregating upwards, before the distribution stage)

            # If the clients download the model from the leaf servers of the hierarchy
            server_depth = len(self.server_hierarchy) - 1

            # pre-aggregation distances
            # if _round > 0:  # Start server aggregation after the initial client training
            #     # ADDITIONAL: calculate L2 (euclidean) distance between server and clients
            #     round_client_model_distance, round_client_layer_distance = get_server_client_distances(
            #         self.server_hierarchy[server_depth], self.clients)
            #
            #     client_model_distance.append(round_client_model_distance)
            #     client_layer_distance.append(round_client_layer_distance)

            _ = model_aggregation(
                self.server_hierarchy,
                server_test_set,
                sampled_clients,
                self.drift,
                self.drift_recovery_parameters['fedau_alpha'],
                self.simulation_parameters['servers_have_test_data'],
                self.dataset_name,
            )

            # 3. Updating (downwards) & evaluation: update the edge models using the global model parameters. (returns the
            # round_server_loss_and_accuracy, global_avg_loss_and_accuracy after both aggregating upwards and
            # distribution stage)
            global_server = self.server_hierarchy[0][
                0
            ]  # Assumes hierarchy has only one global server.
            if global_server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDEX:
                model_distribution_fedex(
                    self.server_hierarchy[server_depth],
                    self.clients,
                    self.drift,
                    _round,
                    round_client_layer_distance,
                    client_layer_distance,
                    self.dataset_name,
                )
            elif (
                self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.FEDCOLLAB
            ):
                # FedCollab uses a flat one-level server layout where each server represents a solved coalition.
                # Clients receive their coalition server model in train_client_models via client.parent_server_id.
                pass
            else:
                model_distribution_hierarchy(self.server_hierarchy)

            # post-aggregation distances
            # ADDITIONAL: calculate L2 (euclidean) distance between server and clients
            round_client_model_distance, round_client_layer_distance = get_server_client_distances(
                self.server_hierarchy[server_depth], self.clients
            )

            client_model_distance.append(round_client_model_distance)
            client_layer_distance.append(round_client_layer_distance)

            # 4. Evaluate server loss and accuracy after aggregation and distribution
            round_server_loss_and_accuracy = server_hierarchy_evaluate(
                self.server_hierarchy,
                server_test_set,
                self.clients,
                self.simulation_parameters['servers_have_test_data'],
                self.drift_recovery_parameters['recovery_method'],
            )
            if _round > 0:  # Start recording server performance after the initial client training
                server_loss_and_accuracy.append(round_server_loss_and_accuracy)

            # Additional: Update the progress of the simulation
            update_progress(_round=_round, num_training_rounds=self.num_training_rounds)

            # Break the federated learning training round.
            # A training round in FL is defined as follows:
            # 1. Server → Clients
            # 2. Clients (local training) & evaluation
            # 3. Clients → Server
            # 4. Server aggregation & evaluation
            if _round == self.num_training_rounds:
                break

            # 6. Apply drift to clients before local training
            apply_drift_to_clients(self.drift, self.clients)

            # 7. set server parameters to clients before local training
            # TODO: implement this by transferring the part of the code from train_client_models function to here

            # 8. Client local training and evaluation
            round_client_loss_and_accuracy, round_class_loss_and_accuracy = train_client_models(
                self.clients,
                sampled_client_ids,
                self.server_hierarchy[server_depth],
                self.drift,
                self.simulation_parameters,
                self.drift_recovery_parameters['recovery_method'],
                self.dataset_name,
            )
            clients_loss_and_accuracy.append(round_client_loss_and_accuracy)
            class_loss_and_accuracy.append(round_class_loss_and_accuracy)

            # Ditto keeps a personalized model beside each client's local/upload model.
            # client_log.pkl records the local/upload model, while these extra logs
            # record the personalized model in the same per-round format.
            if (
                self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.DITTO
            ):
                if self.drift_recovery_parameters.get('ditto_eval_personalized', True):
                    drifted_classes = {
                        drifted_class
                        for pairs in self.drift.drift_pattern_id_map.values()
                        for drift_pair in pairs
                        for drifted_class in drift_pair
                    }
                    ditto_personalized_clients_loss_and_accuracy.append(
                        [client.evaluate_personalized_model() for client in self.clients]
                    )
                    ditto_personalized_class_loss_and_accuracy.append(
                        [
                            client.evaluate_personalized_classwise_accuracy(drifted_classes)
                            for client in self.clients
                        ]
                    )
                if self.drift_recovery_parameters.get('ditto_dynamic_lambda', False):
                    ditto_selected_lambdas.append(
                        [client.ditto_selected_lambda for client in self.clients]
                    )

        # Stop the timer
        end_time = time.time()
        minutes, secs = divmod(end_time - start_time, 60)
        print(f"Runtime: {minutes} minutes {secs} seconds")

        if self.drift_recovery_parameters['recovery_method'] in [constants.RecoveryAlgorithm.FEDRC]:
            # ============================
            #          CLIENTS
            # ============================
            # Concert round_client_loss_and_accuracy of each cluster into a format compatible with logging functions
            cluster_clients_loss_and_accuracy = convert_fedrc_metrics_to_pairs(
                clients_loss_and_accuracy, self.drift_recovery_parameters['cluster_count']
            )
            file_save_path_stem = file_save_path
            log_save_path_stem = log_save_path
            for cluster_idx, clients_loss_and_accuracy in enumerate(
                cluster_clients_loss_and_accuracy
            ):
                # TODO: the following part also needs refactoring
                file_save_path = (
                    file_save_path_stem + f"cluster_{cluster_idx}/"
                    if file_save_path is not None
                    else None
                )

                # =========PLOTTING FUNCTION CALLS==============
                # plot data distribution of a given list of clients
                if self.simulation_parameters['is_plot_client_data_distributions']:
                    client_ids = self.simulation_parameters['client_ids_to_plot_data_distributions']
                    clients_to_plot = [self.clients[i] for i in client_ids]
                    plot_dataset_distribution(
                        clients_to_plot, self.dataset_name, file_save_path=file_save_path
                    )

                # # Plot layer-distance (between the layers of the client model and the corresponding edge server model)
                # plot_client_layer_distance_vs_rounds(client_layer_distance, file_save_path=file_save_path)

                # # Plot client-edgeserver-distance (overall L2 distance between client model weights and the edge model weights)
                # plot_client_distance_vs_rounds(client_model_distance, file_save_path=file_save_path)

                # Plot the performance of the clients
                plot_client_performance_vs_rounds(
                    clients_loss_and_accuracy, file_save_path=file_save_path
                )

                # Plot the performance of the server hierarchy
                plot_server_performance_vs_rounds(
                    server_loss_and_accuracy, file_save_path=file_save_path
                )

                # Get average performance of the clients    #TODO: fix for fedrc and uncomment
                client_averages = compute_client_average_metrics(clients_loss_and_accuracy)

                # ==========LOGGING FUNCTION CALLS==============
                # Split the client performance to drifted and non-drifted clients
                if self.drift.is_synchronous:
                    non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = (
                        split_clients_loss_and_accuracy(
                            clients_loss_and_accuracy, self.drift.drifted_client_indices, None
                        )
                    )
                else:
                    non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = (
                        split_clients_loss_and_accuracy(
                            clients_loss_and_accuracy,
                            self.drift.drifted_client_indices,
                            self.drift.async_drift_specs['drift_groups'],
                        )
                    )

                # Get average performance of the clients
                non_drifted_client_averages = compute_client_average_metrics(
                    non_drifted_clients_loss_and_accuracy
                )
                if self.drift.is_synchronous:
                    drifted_client_averages = compute_client_average_metrics(
                        drifted_clients_loss_and_accuracy
                    )
                else:
                    drifted_client_averages = []
                    for drifted_groups in drifted_clients_loss_and_accuracy:
                        drifted_client_averages.append(
                            compute_client_average_metrics(drifted_groups)
                        )

                log_save_path = log_save_path_stem + f"cluster_{cluster_idx}/"

                # Log the performance of the clients
                write_logs(
                    clients_loss_and_accuracy, file_name=log_save_path + constants.Logs.CLIENT_LOG
                )
                # Log the performance of the clients separated by drifted and non-drifted
                write_logs(
                    non_drifted_clients_loss_and_accuracy,
                    file_name=log_save_path + constants.Logs.NON_DRIFTED_CLIENT_LOG,
                )
                write_logs(
                    drifted_clients_loss_and_accuracy,
                    file_name=log_save_path + constants.Logs.DRIFTED_CLIENT_LOG,
                )
                # Average performance of the clients
                write_logs(
                    non_drifted_client_averages,
                    file_name=log_save_path + constants.Logs.NON_DRIFTED_CLIENT_AVG_LOG,
                )
                write_logs(
                    drifted_client_averages,
                    file_name=log_save_path + constants.Logs.DRIFTED_CLIENT_AVG_LOG,
                )
                # write_logs(client_averages, file_name=log_save_path + constants.Logs.CLIENT_AVG_LOG)

                # =========PLOTTING FUNCTION CALLS==============
                # Split the average performance of the clients to drifted and non-drifted clients
                non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = (
                    split_clients_loss_and_accuracy(
                        clients_loss_and_accuracy, self.drift.drifted_client_indices
                    )
                )
                non_drifted_client_averages = compute_client_average_metrics(
                    non_drifted_clients_loss_and_accuracy
                )
                drifted_client_averages = compute_client_average_metrics(
                    drifted_clients_loss_and_accuracy
                )

                # Plot average performances
                plot_client_avg_performance_vs_rounds(
                    [non_drifted_client_averages, drifted_client_averages],
                    self.drift.is_synchronous,
                    file_save_path=file_save_path,
                )
                # plot_server_lvl_avg_performance_vs_rounds(server_level_averages, file_save_path=file_save_path)
                # plot_server_overall_avg_performance_vs_rounds(server_overall_averages, file_save_path=file_save_path)

            # ============================
            #          SERVERS
            # ============================
            # Concert round_client_loss_and_accuracy of each cluster into a format compatible with logging functions
            cluster_server_loss_and_accuracy = convert_fedrc_metrics_to_pairs(
                server_loss_and_accuracy, self.drift_recovery_parameters['cluster_count']
            )

            for cluster_idx, server_loss_and_accuracy in enumerate(
                cluster_server_loss_and_accuracy
            ):
                # data formatting modification for server metrics
                server_loss_and_accuracy = [[t] for t in server_loss_and_accuracy]

                # ==========logging==================
                # Get average performance of the servers
                server_level_averages, server_overall_averages = compute_server_average_metrics(
                    server_loss_and_accuracy
                )

                # Log the performance of the server hierarchy
                write_logs(
                    server_loss_and_accuracy, file_name=log_save_path + constants.Logs.SERVER_LOG
                )
                write_logs(
                    server_level_averages,
                    file_name=log_save_path + constants.Logs.SERVER_LVL_AVG_LOG,
                )
                write_logs(
                    server_overall_averages,
                    file_name=log_save_path + constants.Logs.SERVER_OVERALL_AVG_LOG,
                )

        else:
            # =========PLOTTING FUNCTION CALLS==============
            # plot data distribution of a given list of clients
            if self.simulation_parameters['is_plot_client_data_distributions']:
                client_ids = self.simulation_parameters['client_ids_to_plot_data_distributions']
                clients_to_plot = [self.clients[i] for i in client_ids]
                plot_dataset_distribution(
                    clients_to_plot, self.dataset_name, file_save_path=file_save_path
                )

            # # Plot layer-distance (between the layers of the client model and the corresponding edge server model)
            # plot_client_layer_distance_vs_rounds(client_layer_distance, file_save_path=file_save_path)

            # # Plot client-edgeserver-distance (overall L2 distance between client model weights and the edge model weights)
            # plot_client_distance_vs_rounds(client_model_distance, file_save_path=file_save_path)

            # Plot the performance of the clients
            plot_client_performance_vs_rounds(
                clients_loss_and_accuracy, file_save_path=file_save_path
            )

            # Plot the performance of the server hierarchy
            plot_server_performance_vs_rounds(
                server_loss_and_accuracy, file_save_path=file_save_path
            )

            # Get average performance of the clients    #TODO: fix for fedrc and uncomment
            client_averages = compute_client_average_metrics(clients_loss_and_accuracy)

            # ==========LOGGING FUNCTION CALLS==============
            # Split the client performance to drifted and non-drifted clients
            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = (
                    split_clients_loss_and_accuracy(
                        clients_loss_and_accuracy, self.drift.drifted_client_indices, None
                    )
                )
            else:
                # TODO: do not implement yet. Implement only if needed
                pass
                # non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = split_clients_loss_and_accuracy(
                #     clients_loss_and_accuracy, self.drift.drifted_client_indices,
                #     self.drift.async_drift_specs['drift_groups'])

            # Get average performance of the clients
            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                non_drifted_client_averages = compute_client_average_metrics(
                    non_drifted_clients_loss_and_accuracy
                )
                if self.drift.is_synchronous:
                    drifted_client_averages = compute_client_average_metrics(
                        drifted_clients_loss_and_accuracy
                    )
                else:
                    drifted_client_averages = []
                    for drited_groups in drifted_clients_loss_and_accuracy:
                        drifted_client_averages.append(
                            compute_client_average_metrics(drited_groups)
                        )
            else:
                # TODO: do not implement yet. Implement only if needed
                # In Oracle (cluster based), we do not separate the drifted from the non-drifted clients. And the
                # average accuracies of each server is the average accuracies of the clients under that server. So
                # additional client performance averaging is not needed.
                pass

            if log_save_path is None:
                log_save_path = constants.Paths.LOG_SAVE_PATH

            strategy_config = {
                "dataset_name": self.dataset_name,
                "num_training_rounds": self.num_training_rounds,
                "num_iid_client_instances": self.num_iid_client_instances,
                "num_noniid_client_instances": self.num_noniid_client_instances,
                "client_select_fraction": self.client_select_fraction,
                "minibatch_size": self.minibatch_size,
                "num_local_epochs": self.num_local_epochs,
                "data_partitioning_parameters": self.data_partitioning_parameters,
                "simulation_parameters": self.simulation_parameters,
                "drift_recovery_parameters": self.drift_recovery_parameters,
            }

            # Log the performance of the clients
            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                write_logs(
                    clients_loss_and_accuracy, file_name=log_save_path + constants.Logs.CLIENT_LOG
                )
                # Log the performance of the clients separated by drifted and non-drifted
                write_logs(
                    non_drifted_clients_loss_and_accuracy,
                    file_name=log_save_path + constants.Logs.NON_DRIFTED_CLIENT_LOG,
                )
                write_logs(
                    drifted_clients_loss_and_accuracy,
                    file_name=log_save_path + constants.Logs.DRIFTED_CLIENT_LOG,
                )
                # Average performance of the clients
                write_logs(
                    non_drifted_client_averages,
                    file_name=log_save_path + constants.Logs.NON_DRIFTED_CLIENT_AVG_LOG,
                )
                write_logs(
                    drifted_client_averages,
                    file_name=log_save_path + constants.Logs.DRIFTED_CLIENT_AVG_LOG,
                )
                # Log server-client model/layer distances
                write_logs(
                    client_model_distance,
                    file_name=log_save_path + constants.Logs.MODEL_DISTANCES_LOG,
                )
                write_logs(
                    client_layer_distance,
                    file_name=log_save_path + constants.Logs.LAYER_DISTANCES_LOG,
                )
                # write_logs(client_averages, file_name=log_save_path + constants.Logs.CLIENT_AVG_LOG)
                # Log loss and accuracy of the drifted classes
                write_logs(
                    class_loss_and_accuracy,
                    file_name=log_save_path + constants.Logs.DRIFTED_CLASS_LOG,
                )
            else:
                write_logs(
                    clients_loss_and_accuracy, file_name=log_save_path + constants.Logs.CLIENT_LOG
                )

            write_structured_log(
                strategy_config, file_name=log_save_path + constants.Logs.STRATEGY_CONFIG_LOG
            )
            write_structured_log(
                {
                    'description': 'Actual optimizer parameter-group rates or manual RRT multipliers; round None is initial training.',
                    'clients': {
                        client.client_id: client.learning_rate_events for client in self.clients
                    },
                },
                file_name=log_save_path + constants.Logs.LEARNING_RATE_LOG,
            )
            if (
                self.clients
                and self.clients[0].learning_rates['learning_rate_mode'] == 'drifted_only'
            ):
                learning_rate_groups = self.clients[0].learning_rates['client_learning_rate_groups']
                drifted_only_specs = {
                    'learning_rate_mode': 'drifted_only',
                    'groups': [
                        {
                            'group_id': group_id,
                            'fraction': group['fraction'],
                            'learning_rate': group['learning_rate'],
                            'client_ids': [
                                client.client_id
                                for client in self.clients
                                if client.learning_rate_group_id == group_id
                            ],
                        }
                        for group_id, group in enumerate(learning_rate_groups)
                    ],
                }
                write_structured_log(
                    drifted_only_specs,
                    file_name=log_save_path + constants.Logs.DRIFTED_ONLY_SPECS_LOG,
                )
            write_structured_log(
                sampled_clients_in_each_round,
                file_name=log_save_path + constants.Logs.SAMPLED_CLIENTS_LOG,
            )
            write_structured_log(
                build_client_sample_counts_log(self.clients),
                file_name=log_save_path + constants.Logs.CLIENT_SAMPLE_COUNTS_LOG,
            )
            write_structured_log(
                build_data_partitioning_log(
                    self.clients,
                    self.data_partitioning_parameters,
                    self.num_iid_client_instances,
                    self.num_noniid_client_instances,
                ),
                file_name=log_save_path + constants.Logs.DATA_PARTITIONING_LOG,
            )
            write_structured_log(
                server_state_in_each_round,
                file_name=log_save_path + constants.Logs.SERVER_STATE_LOG,
            )
            write_structured_log(
                aggregation_weights_in_each_round,
                file_name=log_save_path + constants.Logs.AGGREGATION_WEIGHTS_LOG,
            )

            if (
                self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.FEDCOLLAB
            ):
                write_structured_log(
                    build_fedcollab_state_log(self.fedcollab_state, self.drift_recovery_parameters),
                    file_name=log_save_path + constants.Logs.FEDCOLLAB_STATE_LOG,
                )

            if (
                self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.DITTO
            ):
                write_structured_log(
                    build_ditto_state_log(self.clients, self.drift_recovery_parameters),
                    file_name=log_save_path + constants.Logs.DITTO_STATE_LOG,
                )
                if self.drift_recovery_parameters.get('ditto_eval_personalized', True):
                    write_logs(
                        ditto_personalized_clients_loss_and_accuracy,
                        file_name=log_save_path + constants.Logs.DITTO_PERSONALIZED_CLIENT_LOG,
                    )
                    write_logs(
                        ditto_personalized_class_loss_and_accuracy,
                        file_name=log_save_path
                        + constants.Logs.DITTO_PERSONALIZED_DRIFTED_CLASS_LOG,
                    )
                if self.drift_recovery_parameters.get('ditto_dynamic_lambda', False):
                    write_logs(
                        ditto_selected_lambdas,
                        file_name=log_save_path + constants.Logs.DITTO_SELECTED_LAMBDA_LOG,
                    )

            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                # Get average performance of the servers
                server_level_averages, server_overall_averages = compute_server_average_metrics(
                    server_loss_and_accuracy
                )

            # Log the performance of the server hierarchy
            write_logs(
                server_loss_and_accuracy, file_name=log_save_path + constants.Logs.SERVER_LOG
            )
            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                write_logs(
                    server_level_averages,
                    file_name=log_save_path + constants.Logs.SERVER_LVL_AVG_LOG,
                )
                write_logs(
                    server_overall_averages,
                    file_name=log_save_path + constants.Logs.SERVER_OVERALL_AVG_LOG,
                )

            # Log drift specifications
            if not self.drift.is_synchronous:
                drift_specs = {
                    "drift_step_rounds": self.drift.drift_step_rounds,
                    "drift_clustered_client_indices": self.drift.drift_clustered_client_indices,
                }
            else:
                drift_specs = {
                    "drift_step_rounds": self.drift.drift_step_rounds,
                    "drift_clustered_client_indices": self.drift.drifted_client_indices,
                }

            write_logs(drift_specs, file_name=log_save_path + constants.Logs.DRIFT_SPECS_LOG)

            # =========PLOTTING FUNCTION CALLS==============
            if (
                not self.drift_recovery_parameters['recovery_method']
                == constants.RecoveryAlgorithm.ORACLE
            ):
                # Split the average performance of the clients to drifted and non-drifted clients
                non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy = (
                    split_clients_loss_and_accuracy(
                        clients_loss_and_accuracy, self.drift.drifted_client_indices
                    )
                )
                non_drifted_client_averages = compute_client_average_metrics(
                    non_drifted_clients_loss_and_accuracy
                )
                drifted_client_averages = compute_client_average_metrics(
                    drifted_clients_loss_and_accuracy
                )

                # Plot average performances
                plot_client_avg_performance_vs_rounds(
                    [non_drifted_client_averages, drifted_client_averages],
                    self.drift.is_synchronous,
                    file_save_path=file_save_path,
                )
                if (
                    self.drift_recovery_parameters['recovery_method']
                    == constants.RecoveryAlgorithm.FEDCOLLAB
                ):
                    plot_fedcollab_distance_matrix(
                        self.fedcollab_state['distance_matrix'], file_save_path=file_save_path
                    )
                    plot_fedcollab_coalition_sizes(
                        self.fedcollab_state['coalitions'], file_save_path=file_save_path
                    )
                # plot_server_lvl_avg_performance_vs_rounds(server_level_averages, file_save_path=file_save_path)
                # plot_server_overall_avg_performance_vs_rounds(server_overall_averages, file_save_path=file_save_path)
