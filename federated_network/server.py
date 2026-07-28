"""
Description: This module defines a server of the federated network.

Author: Anonymous
Date: 19-10-2024
Version: 1.0
"""
import copy
import math
from typing import List, OrderedDict, Tuple, Dict, Any

import numpy as np
from torch import Tensor
from torch.utils.data import DataLoader

import constants
import strategy
from distance_metrics.distance_metrics import compute_euclidean_distance_weights
from drift_concepts.drift import Drift
from federated_network.client import DEVICE, Client
from models.model import SimpleModel, CNNModel, test, split_to_extractor_and_classifier, set_parameters, \
    CNNTinyImageNet, CNNCIFAR10, CNNCIFAR100, set_parameters_ema
from strategy.FedRC.fedrc import get_fedrc_client_model_params


class Server:
    def __init__(self, _server_id, _abs_id, _strategy, _model, _cluster_count, _fedex_alpha, _client_ids=None):
        self.server_id = _server_id
        self.abs_id = _abs_id  # Absolute ID that keeps a running count of the servers in the server hierarchy
        self.strategy = _strategy
        self.model = _model
        self.fedex_alpha = _fedex_alpha  # EMA weight (alpha) parameter for the FedEx algorithm
        self.client_ids = []  # List of client IDs the server is connected to in the federated network
        self.child_server_ids = []  # List of child server IDs in the server hierarchy
        self.parent_server_id = None  # Parent server ID in the server hierarchy
        self.drift_id = None  # For clustering-based methods, the drift pattern ID assigned to this server (e.g., Oracle)

        # Create a list of models of size '_cluster_count'
        if self.strategy.strategy_name == constants.RecoveryAlgorithm.FEDRC:
            self.multi_models = [copy.deepcopy(_model) for _ in range(_cluster_count)]
            self.model = None
        else:
            self.multi_models = None

    def train(self, client_model_parameters: Dict[str, OrderedDict],
              aux_classifier_parameters: Dict[str, OrderedDict] = None, ema_weight: float = None,
              _dataset_name: str = None) -> None:
        """
        Train the server model using the client model parameters.
        :param client_model_parameters: Dictionary of client model parameters
        :param aux_classifier_parameters: Dictionary of auxiliary classifier parameters from drifted clients
        :param ema_weight: EMA weight (alpha) parameter for the FedAU algorithm
        :param _dataset_name: Name of the dataset
        :return: None
        """
        if self.strategy.strategy_name in [constants.RecoveryAlgorithm.FEDAU, constants.RecoveryAlgorithm.FLUID,
                                           constants.RecoveryAlgorithm.FEDEX]:
            if aux_classifier_parameters:
                # check if all the elements in the aux_classifier_parameters are None
                if all(param is None for param in aux_classifier_parameters.values()):
                    return

                # FedAU: For servers with clients with auxiliary classifiers (i.e., leaf servers, having drifted nodes)
                self.strategy.aggregate_models(self.model, client_model_parameters, aux_classifier_parameters,
                                               ema_weight, _dataset_name)
        # elif self.strategy.strategy_name == constants.RecoveryAlgorithm.FEDEX:
        #     self.strategy.aggregate_models(self.model, client_model_parameters, aux_classifier_parameters, ema_weight)
        elif self.strategy.strategy_name == constants.RecoveryAlgorithm.ORACLE:
            self.strategy.aggregate_models(self.model, client_model_parameters)
        else:
            # FedAvg: For internal servers or when there are no drifted clients
            self.strategy.aggregate_models(self.model, client_model_parameters)

    def model_evaluate(self, _test_set: DataLoader) -> Tuple[float, float]:
        """
        Evaluate the server model using the validation data.
        :param _test_set: test data
        :return: loss and accuracy
        """
        loss, accuracy = test(self.model, _test_set)
        return float(loss), float(accuracy)

    def evaluate_multi_models(self, _test_set: DataLoader) -> Tuple[List[float], List[float]]:
        """
        Evaluate all multi-global models in clustering approach (e.g., FedRC, Oracle) in the client on the validation
        data and return the loss and accuracy
        :param _test_set: test data
        :return: list of losses and accuracies. e.g., ([loss1, loss2,...], [acc1, acc2,...])
        """
        losses = []
        accuracies = []
        for model in self.multi_models:
            loss, accuracy = test(model, _test_set)
            losses.append(float(loss))
            accuracies.append(float(accuracy))
        return losses, accuracies

    def average_client_evaluation_results(self, sampled_clients: List[Client]) -> tuple:
        """
        Get the train-size weighted average evaluation performance of the connected clients.
        :param sampled_clients: List of all clients
        :return: weighted average loss and accuracy of the connected clients to this server
        """
        round_server_loss_and_accuracy = []
        weights = []

        # Get the clients connected to this server
        connected_clients = [client for client in sampled_clients if client.client_id in self.client_ids]
        if not connected_clients:
            return 0.0, 0.0

        for client in connected_clients:
            round_server_loss_and_accuracy.append(client.evaluate())
            weights.append(len(client.local_trainset))

        arr = np.array(round_server_loss_and_accuracy)  # shape (N, 2)
        weights = np.array(weights, dtype=float)
        if weights.sum() <= 0:
            return tuple(arr.mean(axis=0))

        return tuple(np.average(arr, axis=0, weights=weights))


def model_aggregation_oracle(server: Server, sampled_clients: List[Client], verbose=False) -> None:
    """
    Aggregate the models of the clients to the server model for Oracle algorithm.
    :param server: Server instance
    :param sampled_clients: List of sampled clients
    :param verbose: Whether to print detailed logs or not
    """
    client_model_parameters = {}

    if sampled_clients:  # Star topology
        client_map = {client.client_id: client for client in sampled_clients}
        # Get model parameters from all participating clients
        client_model_parameters = {
            client_id: client_map[client_id].model.state_dict()
            for client_id in server.client_ids
            if client_id in client_map
        }

    if verbose:
        print('aggregate models: server:' + str(server.server_id) + ' -> ' + 'clients:' + str(server.client_ids))

    # Aggregate client models
    if client_model_parameters:  # check to avoid empty dict error
        server.train(client_model_parameters, None, None)


def model_aggregation_fedcollab(server: Server, sampled_clients: List[Client], verbose=False) -> None:
    """
    Aggregate the models of FedCollab coalition clients to their coalition server model.
    :param server: Server instance representing a FedCollab coalition.
    :param sampled_clients: List of sampled clients.
    :param verbose: Whether to print detailed logs or not.
    :return: None
    """
    client_map = {client.client_id: client for client in sampled_clients}
    client_model_parameters = {
        client_id: client_map[client_id].model.state_dict()
        for client_id in server.client_ids
        if client_id in client_map
    }
    # FedCollab follows upstream FedAvg semantics inside each coalition: weight each client by local sample count.
    client_sample_counts = {
        client_id: len(client_map[client_id].local_trainset)
        for client_id in server.client_ids
        if client_id in client_map
    }

    if verbose:
        print('aggregate models: server:' + str(server.server_id) + ' -> ' + 'clients:' + str(server.client_ids))

    # Aggregate client models
    if client_model_parameters:  # check to avoid empty dict error
        server.strategy.aggregate_models_weighted(server.model, client_model_parameters, client_sample_counts)


def model_aggregation_fedau_fluid(server: Server, sampled_clients: List[Client], drift: Drift, ema_weight,
                                  verbose=False, _dataset_name: str = None) -> None:
    """
    Aggregate the models of the clients to the server model for FedAU and FLUID algorithm.
    :param server: Server instance
    :param sampled_clients: List of sampled clients
    :param drift: Drift instance
    :param ema_weight: EMA weight (alpha) parameter for the FedAU algorithm
    :param verbose: Whether to print detailed logs or not
    :param _dataset_name: Name of the dataset
    """
    # Get auxiliary classifier parameters from drifted clients only, to a single set
    if not drift.is_synchronous:
        drifted_client_ids = {client_id for group in (drift.drifted_client_indices or []) for client_id in group}
    else:
        drifted_client_ids = set(drift.drifted_client_indices or [])

    if drift.is_drift and drifted_client_ids:
        client_map = {client.client_id: client for client in sampled_clients}
        participating_client_ids = [client_id for client_id in server.client_ids if client_id in client_map]
        # Collect the parameters to a dictionary (client_id: aux_classifier_parameters)
        client_aux_classifier_parameters = {
            client_id: (client_map[client_id].auxiliary_classifier_parameters
                        if client_id in drifted_client_ids else None)
            for client_id in participating_client_ids
        }

        # Get model parameters from all participating clients
        client_model_parameters = {
            client_id: client_map[client_id].model.state_dict()
            for client_id in participating_client_ids
        }

        if verbose:
            print('aggregate models: server:' + str(server.server_id) + ' -> ' + 'clients:' + str(server.client_ids))

        if client_model_parameters:
            server.train(client_model_parameters, client_aux_classifier_parameters, ema_weight,
                         _dataset_name=_dataset_name)


def model_aggregation_fedavg(server: Server, sampled_clients: List[Client], server_hierarchy, depth_level,
                             verbose=False) -> None:
    """
    In star-topology: Aggregate the models of the clients to the server model for FedAvg, RRT, FedEx algorithm.
    In hierarchical topology: Aggregate the models of the clients and child servers to the parent server model for
    FedAvg, RRT,
    :param server: Server instance
    :param sampled_clients: List of sampled clients
    :param server_hierarchy: List of servers in the hierarchy
    :param depth_level: Current depth level in the server hierarchy
    :param verbose: Whether to print detailed logs or not
    :return: None
    """
    if sampled_clients:  # Star topology
        client_map = {client.client_id: client for client in sampled_clients}
        # Get model parameters from all participating clients
        model_parameters = {
            client_id: client_map[client_id].model.state_dict()
            for client_id in server.client_ids
            if client_id in client_map
        }
        # Standard FedAvg weighs client updates by the number of local training samples.
        client_sample_counts = {
            client_id: len(client_map[client_id].local_trainset)
            for client_id in server.client_ids
            if client_id in client_map
        }

        if verbose:
            print('aggregate client models: server:' + str(server.server_id) + ' -> ' + 'clients:' + str(
                server.client_ids))

    elif server_hierarchy and depth_level is not None:  # Hierarchical topology
        # Get model parameters from all child servers
        model_parameters = {
            child_server: server_hierarchy[depth_level + 1][child_server].model.state_dict()
            for child_server in server.child_server_ids}
        # Child-server aggregation has no direct client sample counts here, so FedAvg falls back to equal weights.
        client_sample_counts = None

        if verbose:
            print('aggregate server models.')

    else:
        raise ValueError(
            "model_aggregation_fedavg: Either sampled_clients or server_hierarchy and depth_level must be provided")

    # Aggregate client models
    server.strategy.aggregate_models(server.model, model_parameters, client_sample_counts_dict=client_sample_counts)


def model_aggregation(server_hierarchy: List[List[Server]], server_test_set: DataLoader, sampled_clients: List[Client],
                      drift: Drift, ema_weight: float, _is_server_has_test_data: bool,
                      _dataset_name:str, verbose=False) -> List:
    """
    Aggregate the models of the clients to the server model.
    :param server_hierarchy: List of servers in the hierarchy
    :param server_test_set: List of test data for server model evaluation, once the aggregation is done
    :param sampled_clients: List of sampled clients
    :param drift: Drift instance
    :param ema_weight: EMA weight (alpha) parameter for the FedAU algorithm
    :param _is_server_has_test_data: Boolean flag to indicate whether server possesses test data to do in-server
    evaluations after client model aggregation. Else, the average of client evaluation results will be used as server
    evaluation performance.
    :param verbose: Whether to print detailed logs or not
    :param _dataset_name: Name of the dataset
    :return: List of loss and accuracy at each level of the server hierarchy; outer list: server hierarchy levels,
    inner list: loss and accuracy Tuple at each level (loss, accuracy)
    """
    # Store the loss and accuracy at each level of the server model hierarchy
    server_loss_and_accuracy = []

    # Evaluate server model on the upward traversal aggregation  only if the hierarchy has more than one level. Else,
    # this evaluation will be redundant as it is already done during the server model distribution phase.
    is_evaluate_server_model = False
    if _is_server_has_test_data and len(server_hierarchy) > 1:
        is_evaluate_server_model = True

    # TODO: refactor: aggregation and evaluation could be separated
    # Aggregate the models of the clients to the server model.Start by aggregating the leaves and move up the hierarchy
    for depth_level in range(len(server_hierarchy) - 1, -1, -1):
        loss_and_accuracy_at_level = []

        for server in server_hierarchy[depth_level]:
            if depth_level == len(server_hierarchy) - 1:  # ==== Leaf servers ====
                # Get client (learning) model parameters
                if server.strategy.strategy_name == constants.RecoveryAlgorithm.ORACLE:
                    model_aggregation_oracle(server, sampled_clients, verbose=verbose)

                elif server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDCOLLAB:
                    model_aggregation_fedcollab(server, sampled_clients, verbose=verbose)

                elif server.strategy.strategy_name in {constants.RecoveryAlgorithm.FEDAU,
                                                       constants.RecoveryAlgorithm.FLUID,
                                                       constants.RecoveryAlgorithm.FEDEX}:
                    model_aggregation_fedau_fluid(server, sampled_clients, drift, ema_weight, verbose=verbose,
                                                  _dataset_name=_dataset_name)

                elif server.strategy.strategy_name in {constants.RecoveryAlgorithm.FEDAVG,
                                                       constants.RecoveryAlgorithm.RRT,
                                                       constants.RecoveryAlgorithm.DITTO}:
                    model_aggregation_fedavg(server, sampled_clients, None, None, verbose=verbose)
                else:
                    raise ValueError("Server.model_aggregation: Unsupported recovery algorithm name")

            else:  # ==== Upper hierarchical servers (aggregate models from child servers) ====
                model_aggregation_fedavg(server, None, server_hierarchy, depth_level, verbose=verbose)

            # Evaluate the server model (not for FedEx)
            if is_evaluate_server_model and not server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDEX:
                loss, accuracy = server.model_evaluate(server_test_set)
                loss_and_accuracy_at_level.append((loss, accuracy))

        if is_evaluate_server_model and not server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDEX:
            server_loss_and_accuracy.append(loss_and_accuracy_at_level)

    if is_evaluate_server_model and not server.strategy.strategy_name == constants.RecoveryAlgorithm.FEDEX:
        server_loss_and_accuracy.reverse()  # Reverse the list to get the root first, to be consistent throughout the code

    return server_loss_and_accuracy


def model_distribution_hierarchy(server_hierarchy: List[List[Server]]) -> None:
    """
    The aggregated models are distributed down the hierarchy. I.e., the edge models are updated by the global model and
    leaf-server models are updated by the edge models.
    :param server_hierarchy: List of servers in the hierarchy
    :return: None
    """
    # Aggregate the global server to the edge server down the hierarchy starting from the leaf nodes
    for depth_level in range(len(server_hierarchy) - 1):
        # Update the edge server model with the global server model
        for server in server_hierarchy[depth_level + 1]:
            # Get global server parameters and update the edge server model
            parent_server = server_hierarchy[depth_level][server.parent_server_id]
            server_parameters = {server.server_id: server.model.state_dict(),
                                 parent_server.server_id: parent_server.model.state_dict()}
            # Update edge server models
            server.train(server_parameters, None, None)


def model_distribution_fedex(servers: List[Server], all_clients: List[Client], drift: Drift, round,
                             round_client_layer_distance, client_layer_distance, dataset_name) -> None:
    """
    Distribute the server model to (1)drifted clients (2)all clients.
    :param servers: The aggregated server models (to be distributed)
    :param all_clients: List of all clients
    :param drift: Drift instance
    :param round: Current round number
    :param round_client_layer_distance: The distance metrics between the server model and the client models at the layer
     level, for the current round
    :param client_layer_distance: The distance metrics between the server model and the client models at the layer
    level, for all rounds
    """

    def exponential_decay(t: int, k: float, delta_0: float = 0.99, T_d: int = 1):
        """
        Exponential saturation function to gradually increase the FedEx_alpha: classifier EMA weight, to converge close
        to 0.99 (starting from 0.01) over time. The function is defined as:
        f(t) = 1 - Δ0 * exp(-k * (t-T_d)) --- (1)
        Δ0 : initial gap to the asymptotic (saturation) value (≈ 0.99)
        k : convergence (growth) rate
        T_d : delay before the start of convergence (e.g., T_d=1 means the convergence starts after 1 round)
        :param t: time step for convergence
        :param k: convergence (growth) rate (1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round)
        :param delta_0: offset for the initial value at t=0 (1-0.99 = 0.01)
        :param T_d: delay before the start of convergence
        returns the value of the function at time t
        """
        t_delayed = max(0, t - T_d)  # Ensure that the function starts at t=0 and remains constant until T_d
        return 1 - delta_0 * math.exp(-k * t_delayed)

    for client in all_clients:  # TODO: here fedex is done to all cleints and not only drifted clients
        # Get the server to which the client is connected
        server = servers[client.parent_server_id]
        # get the extractor of the server model
        server_extractor, server_classifier = split_to_extractor_and_classifier(server.model, None, dataset_name)

        if server.fedex_alpha is not None and not client.client_id in drift.drifted_client_indices[
            0]:  # if FedEx is used with EMA
            # non-drifted clients
            set_parameters_ema(client.model, server_extractor, server.fedex_alpha['extractor'], False)
        else:  # drifted clients: Load the composite unlearning model ({E, W_hat}) to the server model
            # set_parameters(client.model, server.model.state_dict(), False)
            set_parameters_ema(client.model, server_extractor, server.fedex_alpha['extractor'], False)

            if dataset_name in [constants.DatasetNames.MNIST, constants.DatasetNames.F_MNIST]:
                if round > 39:
                    alpha_classifier = server.fedex_alpha['classifier']
                    if (round > 39 and round < 42) or (round > 59 and round < 62) or (round > 69 and round < 72):
                        if (round > 39 and round < 42):
                            t = round - 40
                        elif (round > 59 and round < 62):
                            t = round - 60
                        elif (round > 69 and round < 72):
                            t = round - 70

                        alpha_classifier = exponential_decay(t, k=server.fedex_alpha['convergence_rate'],
                                                             delta_0=server.fedex_alpha['classifier'],
                                                             T_d=server.fedex_alpha['delay'])
                    print(alpha_classifier)
                    set_parameters_ema(client.model, server_classifier, alpha_classifier, False)
            elif dataset_name in [constants.DatasetNames.CIFAR_10]:
                if round > 79:
                    alpha_classifier = server.fedex_alpha['classifier']
                    if (round > 79 and round < 82) or (round > 119 and round < 122) or (round > 139 and round < 142):
                        if (round > 79 and round < 82):
                            t = round - 80
                        elif (round > 119 and round < 122):
                            t = round - 120
                        elif (round > 139 and round < 142):
                            t = round - 140

                        alpha_classifier = exponential_decay(t, k=server.fedex_alpha['convergence_rate'],
                                                             delta_0=server.fedex_alpha['classifier'],
                                                             T_d=server.fedex_alpha['delay'])
                    print(alpha_classifier)
                    set_parameters_ema(client.model, server_classifier, alpha_classifier, False)
            elif dataset_name in [constants.DatasetNames.CIFAR_100]:
                if round > 119:
                    alpha_classifier = server.fedex_alpha['classifier']
                    if (round > 119 and round < 122) or (round > 179 and round < 182) or (round > 209 and round < 212):
                        if (round > 119 and round < 122):
                            t = round - 120
                        elif (round > 179 and round < 182):
                            t = round - 180
                        elif (round > 209 and round < 212):
                            t = round - 210

                        alpha_classifier = exponential_decay(t, k=server.fedex_alpha['convergence_rate'],
                                                             delta_0=server.fedex_alpha['classifier'],
                                                             T_d=server.fedex_alpha['delay'])
                    print(alpha_classifier)
                    set_parameters_ema(client.model, server_classifier, alpha_classifier, False)




def model_distribution_fedrc(server_list: List[Server], sampled_clients: List[Client]) -> None:
    """
    The aggregated server models are distributed to each participating clients. Each client get all k server models.
    I.e., each client also has k models in it.
    :param server_list: List of servers in the hierarchy
    :param sampled_clients: List of sampled clients
    :return: None
    """
    server = server_list[0]
    for client_idx, client in enumerate(sampled_clients):
        for cluster_idx in range(len(server.multi_models)):
            set_parameters(client.fedrc_models[cluster_idx], server.multi_models[cluster_idx].state_dict())


def get_server_client_distances(servers: List[Server], all_clients: List[Client]):
    """
    Computes the distance metrics between the server model and the client models, and returns the distance metrics in a
    dictionary.
    :param servers: The aggregated server models (to be distributed)
    :param all_clients: List of all clients
     """
    client_model_distances = {}
    client_layer_distance = {}

    server_map = {server.server_id: server for server in servers}

    for server_id, server in server_map.items():
        connected_clients = [
            client for client in all_clients
            if client.parent_server_id == server_id and client.client_id in server.client_ids
        ]
        if not connected_clients:
            continue

        client_ids = [client.client_id for client in connected_clients]
        client_params = [client.model.state_dict() for client in connected_clients]

        _, distances, layer_distances = compute_euclidean_distance_weights(server.model.state_dict(), client_params)

        client_model_distances.update(dict(zip(client_ids, distances)))
        client_layer_distance.update({
            client_id: layer_distances[idx]
            for idx, client_id in enumerate(client_ids)
        })

    return client_model_distances, client_layer_distance


def server_hierarchy_evaluate(server_hierarchy: List[List[Server]], server_test_set: DataLoader,
                              all_clients: List[Client],
                              _is_server_has_test_data: bool, _drift_recovery_method: str) -> List:
    """
    The aggregated models are distributed down the hierarchy. I.e., the edge models are updated by the global model and
    client models are updated by the edge models.
    :param server_hierarchy: List of servers in the hierarchy
    :param server_test_set: List of test data for server model evaluation, once the aggregation is done
    :param all_clients: List of all clients
    :param _is_server_has_test_data: Boolean flag to indicate whether server possesses test data to do in-server
    evaluations after client model aggregation. Else, the average of client evaluation results will be used as server
    evaluation performance.
    :param _drift_recovery_method: Drift recovery method
    :return: None
    """
    # Store the loss and accuracy at each level of the server model hierarchy
    server_loss_and_accuracy = []
    global_avg_loss_and_accuracy = None

    # Evaluate the accuracy of the root server model
    global_server = server_hierarchy[0][0]

    if _drift_recovery_method == constants.RecoveryAlgorithm.ORACLE:
        # ORACLE: multiple-server, clustering-based
        if _is_server_has_test_data:
            for server in server_hierarchy[0]:
                if server.client_ids:  # to avoid empty server case
                    loss, accuracy = server.model_evaluate(server_test_set)
                    server_loss_and_accuracy.append([(loss, accuracy)])
                else:
                    server_loss_and_accuracy.append([(0.0, 0.0)])  # placeholder for empty server
        else:
            for server in server_hierarchy[0]:
                if server.client_ids:  # to avoid empty server case
                    loss, accuracy = server.average_client_evaluation_results(all_clients)
                    server_loss_and_accuracy.append([(loss, accuracy)])
                else:
                    server_loss_and_accuracy.append([(0.0, 0.0)])  # placeholder for empty server
    elif _drift_recovery_method == constants.RecoveryAlgorithm.FEDCOLLAB:
        # FedCollab: one flat coalition server per solved collaboration group.
        loss_and_accuracy_at_level = []
        for server in server_hierarchy[0]:
            if server.client_ids:
                if _is_server_has_test_data:
                    loss, accuracy = server.model_evaluate(server_test_set)
                else:
                    loss, accuracy = server.average_client_evaluation_results(all_clients)
                loss_and_accuracy_at_level.append((loss, accuracy))
            else:
                loss_and_accuracy_at_level.append((0.0, 0.0))

        server_loss_and_accuracy.append(loss_and_accuracy_at_level)
    else:
        if _is_server_has_test_data:
            loss, accuracy = global_server.model_evaluate(server_test_set)
        else:
            loss, accuracy = global_server.average_client_evaluation_results(all_clients)

        # Store the loss and accuracy of the global server model
        server_loss_and_accuracy.append([(loss, accuracy)])

    # Evaluate the edge servers down the hierarchy starting upto the leaf servers
    for depth_level in range(len(server_hierarchy) - 1):
        loss_and_accuracy_at_level = []

        # Update the edge server model with the global server model
        for server in server_hierarchy[depth_level + 1]:
            # Evaluate the edge server model
            if _is_server_has_test_data:
                loss, accuracy = server.model_evaluate(server_test_set)
            else:
                loss, accuracy = server.average_client_evaluation_results(all_clients)

            loss_and_accuracy_at_level.append((loss, accuracy))

        server_loss_and_accuracy.append(loss_and_accuracy_at_level)

    return server_loss_and_accuracy


def change_server_aggregation_strategy(server_hierarchy: List[Any], drift_recovery_method: str, drift: Drift) -> None:
    """
    Change the aggregation strategy of the leaf servers (only) of the hierarchy.
    :param server_hierarchy: List of servers in the hierarchy
    :param drift_recovery_method: Drift recovery method
    :param drift: Drift instance
    :return: None
    """
    if (drift_recovery_method == constants.RecoveryAlgorithm.FEDAU or
            drift_recovery_method == constants.RecoveryAlgorithm.FLUID):
        for server in server_hierarchy[-1]:  # applied only to leaf servers
            # change the strategy only in the servers where drifted clients are connected
            # drifted = set(drift.drifted_client_indices or [])  # makes sure it's at least an empty set and not None
            # if set(server.client_ids) & drifted:  # checks if there is any intersection
            server.strategy = strategy.FedAU.aggregator_fn()

    elif drift_recovery_method == constants.RecoveryAlgorithm.FEDEX:
        for server in server_hierarchy[-1]:  # applied only to leaf servers
            # # change the strategy only in the servers where drifted clients are connected
            # drifted = set(drift.drifted_client_indices or [])  # makes sure it's at least an empty set and not None
            # if set(server.client_ids) & drifted:  # checks if there is any intersection
            server.strategy = strategy.FedEx.aggregator_fn()

    elif drift_recovery_method == constants.RecoveryAlgorithm.ORACLE:
        for idx, server in enumerate(server_hierarchy[-1]):  # applied only to leaf servers
            # assign drift_pattern ID for each server, so the clients with same drift pattern are connected to it.
            server.drift_id = drift.unique_drift_ids[idx]
            server.strategy = strategy.Oracle.aggregator_fn()

    elif drift_recovery_method == constants.RecoveryAlgorithm.FEDCOLLAB:
        for server in server_hierarchy[-1]:  # applied only to leaf servers
            server.strategy = strategy.FedCollab.aggregator_fn()

    elif drift_recovery_method == constants.RecoveryAlgorithm.DITTO:
        for server in server_hierarchy[-1]:  # applied only to leaf servers
            server.strategy = strategy.Ditto.aggregator_fn()

    else:
        # if the drift is ended, change the strategy back to FedAvg
        for server in server_hierarchy[-1]:
            server.strategy = strategy.FedAvg.aggregator_fn()


def server_fn(server_id: int, dataset_name: str, server_abs_id: int, drift_recovery_method: str, fedex_alpha: float,
              cluster_count: int) -> Server:
    """
    Create a server instances on demand for the optimal use of resources.
    :param server_id: Server ID
    :param dataset_name: Name of the dataset
    :param server_abs_id: Absolute server ID; a running count of all the servers created
    :param drift_recovery_method: Drift recovery method to be used by the client
    :param cluster_count: number of models (clusters) in the server (for multi-global-model methods, e.g.FedRC, Oracle)
    :param fedex_alpha: EMA weight (alpha) parameter for the FedEx algorithm
    :returns Server: A Server instance.
    """
    if drift_recovery_method == constants.RecoveryAlgorithm.FEDRC:
        aggregator_strategy = strategy.FedRC.aggregator_fn()
    elif drift_recovery_method == constants.RecoveryAlgorithm.ORACLE:
        aggregator_strategy = strategy.Oracle.aggregator_fn()
    elif drift_recovery_method == constants.RecoveryAlgorithm.FEDCOLLAB:
        aggregator_strategy = strategy.FedCollab.aggregator_fn()
    elif drift_recovery_method == constants.RecoveryAlgorithm.DITTO:
        aggregator_strategy = strategy.Ditto.aggregator_fn()
    else:
        aggregator_strategy = strategy.FedAvg.aggregator_fn()

    # model = SimpleModel().to(DEVICE)
    if dataset_name == constants.DatasetNames.MNIST or dataset_name == constants.DatasetNames.F_MNIST:
        model = CNNModel().to(DEVICE)
    elif dataset_name == constants.DatasetNames.CIFAR_10:
        model = CNNCIFAR10().to(DEVICE)
    elif dataset_name == constants.DatasetNames.CIFAR_100:
        model = CNNCIFAR100().to(DEVICE)
    elif dataset_name == constants.DatasetNames.TINY_IMAGENET_200:
        model = CNNTinyImageNet().to(DEVICE)
    else:
        raise ValueError("Unsupported dataset name")

    return Server(_server_id=server_id, _abs_id=server_abs_id, _strategy=aggregator_strategy, _model=model,
                  _cluster_count=cluster_count, _fedex_alpha=fedex_alpha)
