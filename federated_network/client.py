"""
Description: This module defines a client of the federated network.

Author: Anonymous
Date: 18-10-2024
Version: 1.0
"""

import copy
import random
from collections import OrderedDict
from typing import List, Dict

import torch
from torch.utils.data import Dataset, Subset, DataLoader

import constants
from data.utils import (
    convert_dataset_to_loader,
    get_num_classes_from_dataset,
    get_drifted_sample_indices,
)
from models.model import (
    train,
    test,
    CNNModel,
    rapid_train,
    fedau_clientside_train,
    set_parameters,
    CNNTinyImageNet,
    CNNCIFAR10,
    CNNCIFAR100,
    test_subset_class_accuracy,
)
from strategy.Ditto import train_ditto_personal_model
from strategy.FedRC import fedrc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Try "cuda" to train on GPU
print(f"Training on {DEVICE} using PyTorch {torch.__version__}")


class Client:
    def __init__(
        self,
        client_id,
        if_iid,
        model,
        epochs,
        mini_batch_size,
        local_trainset,
        testset,
        drift_recovery_method,
        drifted_sample_proportion,
        fedrc_cluster_count,
        learning_rates=None,
        drift_recovery_parameters=None,
    ):
        self.client_id = client_id
        self.iid = if_iid  # whether the client has IID data or not
        self.model = model
        self.epochs = epochs
        self.mini_batch_size = mini_batch_size
        self.local_trainset = local_trainset
        self.testset = testset
        self.drift_recovery_method = drift_recovery_method
        self.trainloader = None  # initialized only when sample_data() is called
        self.testloader = None  # initialized only when sample_data() is called
        self.parent_server_id = (
            None  # server ID in the server hierarchy to which the client is connected
        )
        self.auxiliary_classifier_parameters = (
            None  # distance of the client from the server in the server hierarchy
        )
        self.aux_trainloader = (
            None  # dateset with random labels for training the auxiliary classifier in FedAU
        )
        self.drift_id = None  # drift pattern ID assigned to this client (for clustering-based methods, e.g., or Oracle)
        self.learning_rate_group_id = None
        self.learning_rate_events = []
        self.learning_rate_round = None
        # If not specified externally, use identical learning rates for all clients.
        self.learning_rates = {
            'default_learning_rate': 0.001,
            'drifted_client_learning_rate': 0.001,
            'non_drifted_client_learning_rate': 0.001,
            'learning_rate_mode': 'drifted-non-drifted',
            'client_learning_rate_groups': None,
        }
        if learning_rates:
            self.learning_rates.update(learning_rates)
        self.learning_rates['learning_rate_mode'] = (
            self.learning_rates.get('learning_rate_mode') or 'drifted-non-drifted'
        )
        learning_rate_mode = self.learning_rates['learning_rate_mode']
        if learning_rate_mode not in ['drifted-non-drifted', 'drifted_only']:
            raise ValueError("Unsupported learning_rate_mode: " + str(learning_rate_mode))
        if learning_rate_mode == 'drifted_only':
            client_learning_rate_groups = self.learning_rates['client_learning_rate_groups']
            if not isinstance(client_learning_rate_groups, list) or not client_learning_rate_groups:
                raise ValueError(
                    "client_learning_rate_groups must be a nonempty list in drifted_only mode."
                )

            group_fractions = []
            for group in client_learning_rate_groups:
                if (
                    not isinstance(group, dict)
                    or 'fraction' not in group
                    or 'learning_rate' not in group
                ):
                    raise ValueError(
                        "Each client learning-rate group must define fraction and learning_rate."
                    )

                fraction = group['fraction']
                learning_rate = group['learning_rate']
                if not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
                    raise ValueError("Each client learning-rate group fraction must be in (0, 1].")
                if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
                    raise ValueError("Each client learning rate must be positive.")
                group_fractions.append(fraction)

            if abs(sum(group_fractions) - 1.0) > 1e-8:
                raise ValueError("Client learning-rate group fractions must sum to 1.0.")
        self.ditto_parameters = {
            'ditto_lambda': 0.05,
            'ditto_learning_rate': None,
            'ditto_personal_epochs': None,
            'ditto_dynamic_lambda': False,
            'ditto_lambda_candidates': [0.05, 0.1, 0.3],
            'ditto_eval_personalized': True,
        }
        if drift_recovery_parameters:
            self.ditto_parameters.update(
                {
                    key: value
                    for key, value in drift_recovery_parameters.items()
                    if key in self.ditto_parameters
                }
            )

        # ===== Ditto specific initializations =====
        self.ditto_personal_model = None
        self.ditto_personal_optimizer = None
        self.ditto_initialized = False
        self.ditto_validation_loader = None
        self.ditto_selected_lambda = None
        self.ditto_selected_lambdas = []
        if self.drift_recovery_method == constants.RecoveryAlgorithm.DITTO:
            # Ditto keeps a persistent personalized model separate from the local/upload model.
            # It is initialized lazily from the trained upload model, not from the random constructor state.
            self.ditto_selected_lambda = self.ditto_parameters['ditto_lambda']

        # Pick indices of samples to be drifted in the local training set, if drifted_sample_proportion < 1.0
        if drifted_sample_proportion < 1.0:
            # indices of samples to be drifted
            self.drifted_sample_indices_train = get_drifted_sample_indices(
                self.local_trainset.dataset, drifted_sample_proportion
            )
            self.drifted_sample_indices_test = get_drifted_sample_indices(
                self.testset.dataset, drifted_sample_proportion
            )
        else:
            self.drifted_sample_indices_train = None
            self.drifted_sample_indices_test = None

            # ===== FedRC specific initializations =====
        if self.drift_recovery_method == constants.RecoveryAlgorithm.FEDRC:
            # Create a list of models of size 'fedrc_cluster_count' (equivalent to the number of models server) in each client for FedRC
            self.fedrc_models = [copy.deepcopy(model) for _ in range(fedrc_cluster_count)]

            self.fedrc_optimizers = [
                torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                for model in self.fedrc_models
            ]

            self.model = None

            # Cluster weights for client i and cluster K (initialized to 1/K, according to the original paper)
            self.omega_i_k = torch.full(
                (fedrc_cluster_count,), 1.0 / fedrc_cluster_count, device=DEVICE
            )

            # Sample weights for client i, sample j, and cluster K (initialized to 1/K, according to the original paper)
            self.gamma_i_j_k = torch.full(
                (fedrc_cluster_count,), 1.0 / fedrc_cluster_count, device=DEVICE
            )

            # Original paper does not mention the initialization of C_y_k.
            # Following, I(x,y;theta_k) = exp(-f(x,y;theta_k))/C_y_k, we approximate C_y_k to 1.0 initially, since,
            # 1. It causes the denominator in I to not distort exp(-loss) initially,
            # 2. It avoids NaNs or division by zero.
            # Therefore, we start with uniform C_y,k = 1.0 for all labels/clusters
            self.num_classes = get_num_classes_from_dataset(self.local_trainset.dataset)
            # How much of cluster k is made up of label y
            self.C_y_k = torch.ones(self.num_classes, fedrc_cluster_count, device=DEVICE)
        else:
            self.fedrc_models = None

    def get_model_weights(self):
        """Get the model weights and biases"""
        return self.model.state_dict()

    def sample_data(self):
        """Sample data from the train and test datasets unique to each client and create DataLoaders"""
        # Create a DataLoader using a randomly sampled subset(fraction_of_data%) from the local training data
        fraction_of_data = 0.1
        subset_size = int(len(self.local_trainset) * fraction_of_data)
        indices = random.sample(range(len(self.local_trainset)), subset_size)

        if (
            self.drift_recovery_method == constants.RecoveryAlgorithm.DITTO
            and self.ditto_parameters['ditto_dynamic_lambda']
            and subset_size > 1
        ):
            # Upstream Ditto reserves 10% of each client's local training data for dynamic-lambda validation.
            validation_size = max(1, int(subset_size * 0.1))
            train_indices = indices[:-validation_size]
            validation_indices = indices[-validation_size:]
            train_subset = Subset(self.local_trainset, train_indices)
            validation_subset = Subset(self.local_trainset, validation_indices)
            self.ditto_validation_loader = convert_dataset_to_loader(
                _dataset=validation_subset, _batch_size=self.mini_batch_size, _is_shuffle=False
            )
        else:
            train_subset = Subset(self.local_trainset, indices)
            self.ditto_validation_loader = None

        self.trainloader = convert_dataset_to_loader(
            _dataset=train_subset, _batch_size=self.mini_batch_size
        )
        self.testloader = convert_dataset_to_loader(
            _dataset=self.testset, _batch_size=self.mini_batch_size, _is_shuffle=False
        )

    @staticmethod
    def _normalize_drifted_client_ids(_drifted_client_indices: List) -> set:
        """
        Flatten drifted-client indices into a set of client IDs.
        :param _drifted_client_indices: List of client indices or client-index groups
        :return: Set of drifted client IDs
        """
        drifted_client_ids = set()

        if not _drifted_client_indices:
            return drifted_client_ids

        for client_group in _drifted_client_indices:
            if isinstance(client_group, (list, tuple, set)):
                drifted_client_ids.update(Client._normalize_drifted_client_ids(client_group))
            else:
                drifted_client_ids.add(client_group)

        return drifted_client_ids

    def is_drifted_for_learning_rate(self, _drifted_client_indices: List) -> bool:
        """
        Check whether this client belongs to the drifted client group used for learning-rate selection.
        :param _drifted_client_indices: List of client indices or client-index groups
        :return: True if this client is in the drifted group
        """
        return self.client_id in self._normalize_drifted_client_ids(_drifted_client_indices)

    def get_expected_fit_learning_rate(self, _drifted_client_indices: List) -> float:
        """
        Select the expected fitting learning rate for this client.
        :param _drifted_client_indices: List of client indices or client-index groups
        :return: Expected learning rate to use for fitting this client
        """
        if self.learning_rates['learning_rate_mode'] == 'drifted_only':
            if self.learning_rate_group_id is None:
                raise ValueError("Client learning-rate group has not been assigned.")
            groups = self.learning_rates['client_learning_rate_groups']
            if self.learning_rate_group_id >= len(groups):
                raise ValueError("Client learning-rate group ID is outside the configured groups.")
            return groups[self.learning_rate_group_id]['learning_rate']

        if not _drifted_client_indices:
            return self.learning_rates['default_learning_rate']

        if self.is_drifted_for_learning_rate(_drifted_client_indices):
            return self.learning_rates['drifted_client_learning_rate']

        return self.learning_rates['non_drifted_client_learning_rate']

    def _get_fit_learning_rate(self, _client_id: int, _drifted_client_indices: List) -> float:
        """
        Select the fitting learning rate according to the configured learning-rate mode.
        :param _client_id: Client ID of the given client
        :param _drifted_client_indices: List of client indices or client-index groups that have experienced drift
        :return: Learning rate to use for fitting the given client
        """
        if _client_id != self.client_id:
            raise ValueError("Learning-rate selection client ID does not match this client.")

        return self.get_expected_fit_learning_rate(_drifted_client_indices)

    def _ensure_ditto_personal_model(self) -> None:
        """
        Ensure the persistent Ditto personalized model exists.
        :return: None
        """
        if self.ditto_personal_model is None:
            self.ditto_personal_model = copy.deepcopy(self.model)
            self.ditto_initialized = True

    def _fit_ditto(
        self, server_model_parameters: OrderedDict, _learning_rate: float, rate_observer=None
    ) -> None:
        """
        Train Ditto's upload/global model and persistent personalized model.
        :param server_model_parameters: Current server/global model parameters.
        :param _learning_rate: Learning rate selected for this client.
        :param rate_observer: Optional callback receiving actual training rates.
        :return: None
        """
        is_initial_training = server_model_parameters is None
        if server_model_parameters is None:
            # Initial training has no server model yet; anchor personalization to the trained upload model below.
            server_model_parameters = None

        # The uploaded model follows the existing global path and is the only model aggregated by the server.
        train(
            self.model,
            self.trainloader,
            _epochs=self.epochs,
            lr=_learning_rate,
            rate_observer=rate_observer,
        )
        if is_initial_training:
            server_model_parameters = copy.deepcopy(self.model.state_dict())

        self._ensure_ditto_personal_model()

        ditto_learning_rate = self.ditto_parameters['ditto_learning_rate']
        if ditto_learning_rate is None:
            ditto_learning_rate = _learning_rate

        ditto_personal_epochs = self.ditto_parameters['ditto_personal_epochs']
        if ditto_personal_epochs is None:
            ditto_personal_epochs = self.epochs

        selected_lambdas = train_ditto_personal_model(
            personal_model=self.ditto_personal_model,
            trainloader=self.trainloader,
            global_model_params=server_model_parameters,
            ditto_lambda=self.ditto_parameters['ditto_lambda'],
            epochs=ditto_personal_epochs,
            lr=ditto_learning_rate,
            dynamic_lambda=self.ditto_parameters['ditto_dynamic_lambda'],
            lambda_candidates=self.ditto_parameters['ditto_lambda_candidates'],
            validation_loader=self.ditto_validation_loader,
            rate_observer=rate_observer,
        )
        self.ditto_selected_lambdas = selected_lambdas
        self.ditto_selected_lambda = (
            selected_lambdas[-1] if selected_lambdas else self.ditto_parameters['ditto_lambda']
        )

    def fit(
        self,
        _is_drift: bool,
        _is_drift_end: bool,
        server_model_parameters: OrderedDict,
        _client_id: int,
        drift_recovery_method: str,
        _drifted_client_indices: List,
        _dataset_name: str,
        expected_learning_rate: float = None,
    ) -> None:
        """
        Train the client model using new data and server parameters and return the updated model weights and biases
        :param _is_drift: Flag indicating whether drift has occurred or not
        :param _is_drift_end: Flag indicating whether the drift period has ended or not
        :param server_model_parameters: Aggregated server model parameters
        :param drift_recovery_method: Drift recovery method to be used
        :param _drifted_client_indices: List of client indices or client-index groups that have experienced drift
        :param _client_id: Client ID of the given client
        :param _dataset_name: Name of the dataset
        :param expected_learning_rate: Optional non-mutating verification value computed before fit is called
        :return: None
        """
        _learning_rate = self._get_fit_learning_rate(_client_id, _drifted_client_indices)
        if (
            expected_learning_rate is not None
            and abs(_learning_rate - expected_learning_rate) > 1e-12
        ):
            raise ValueError(
                "Client learning-rate verification failed for client "
                + str(self.client_id)
                + ": expected "
                + str(expected_learning_rate)
                + ", got "
                + str(_learning_rate)
            )

        if not hasattr(self, 'learning_rate_events'):
            self.learning_rate_events = []

        def record_rate(stage, optimizer, rates):
            self.learning_rate_events.append(
                {
                    'round': getattr(self, 'learning_rate_round', None),
                    'client_id': self.client_id,
                    'method': drift_recovery_method,
                    'is_drift': bool(_is_drift),
                    'is_drift_end': bool(_is_drift_end),
                    'selected_rate': float(_learning_rate),
                    'stage': stage,
                    'optimizer': optimizer,
                    'actual_rates': rates,
                }
            )

        if drift_recovery_method == constants.RecoveryAlgorithm.DITTO:
            self._fit_ditto(server_model_parameters, _learning_rate, record_rate)
            return

        if not _is_drift:
            if (
                _is_drift_end and drift_recovery_method == constants.RecoveryAlgorithm.FLUID
            ):  # after drift ends
                # Rapid retraining (2nd order) + reinitialization of client parameters from the global model from scratch
                rapid_train(
                    self.model,
                    self.trainloader,
                    _epochs=self.epochs,
                    _batch_size=self.mini_batch_size,
                    _step_multiplier=_learning_rate,
                    _rate_observer=record_rate,
                )
            else:  # before drift begins
                # Train the client model using new data and server parameters
                train(
                    self.model,
                    self.trainloader,
                    _epochs=self.epochs,
                    lr=_learning_rate,
                    rate_observer=record_rate,
                )
        else:
            # Train the client model using new data and server parameters
            if drift_recovery_method in [
                constants.RecoveryAlgorithm.FEDAVG,
                constants.RecoveryAlgorithm.ORACLE,
                constants.RecoveryAlgorithm.FEDCOLLAB,
            ]:
                # Adam-based recovery (1st order) + reinitialization of client parameters from the global model from scratch
                train(
                    self.model,
                    self.trainloader,
                    _epochs=self.epochs,
                    lr=_learning_rate,
                    rate_observer=record_rate,
                )
            elif drift_recovery_method == constants.RecoveryAlgorithm.RRT:
                # Rapid retraining (2nd order) + reinitialization of client parameters from the global model from scratch
                rapid_train(
                    self.model,
                    self.trainloader,
                    _epochs=self.epochs,
                    _batch_size=self.mini_batch_size,
                    _rate_observer=record_rate,
                )
            elif drift_recovery_method in [
                constants.RecoveryAlgorithm.FEDAU,
                constants.RecoveryAlgorithm.FLUID,
                constants.RecoveryAlgorithm.FEDEX,
            ]:
                # FedAU client side operations
                self.auxiliary_classifier_parameters = fedau_clientside_train(
                    self.model,
                    self.trainloader,
                    self.aux_trainloader,
                    server_model_parameters,
                    _drifted_client_indices,
                    _client_id,
                    drift_recovery_method,
                    _epochs=self.epochs,
                    _mini_batch_size=self.mini_batch_size,
                    _dataset_name=_dataset_name,
                    _learning_rate=_learning_rate,
                    _rate_observer=record_rate,
                )

    def evaluate(self):
        """Evaluate the client model on the validation data and return the loss and accuracy"""
        loss, accuracy = test(self.model, self.testloader)
        return float(loss), float(accuracy)

    def evaluate_classwise_accuracy(self, drifted_classes: set):
        """Evaluate the client model on the validation data and return the class-wise accuracy"""
        loss, accuracy = test_subset_class_accuracy(self.model, self.testloader, drifted_classes)
        return float(loss), float(accuracy)

    def evaluate_personalized_model(self):
        """
        Evaluate the Ditto personalized client model on the validation data.
        :return: loss and accuracy
        """
        self._ensure_ditto_personal_model()
        loss, accuracy = test(self.ditto_personal_model, self.testloader)
        return float(loss), float(accuracy)

    def evaluate_personalized_classwise_accuracy(self, drifted_classes: set):
        """
        Evaluate the Ditto personalized client model on the drifted classes.
        :param drifted_classes: Classes affected by drift
        :return: loss and accuracy
        """
        self._ensure_ditto_personal_model()
        loss, accuracy = test_subset_class_accuracy(
            self.ditto_personal_model, self.testloader, drifted_classes
        )
        return float(loss), float(accuracy)

    def evaluate_fedrc_models(self):
        """Evaluate all FedRC models in the client on the validation data and return the loss and accuracy"""
        losses = []
        accuracies = []
        for model in self.fedrc_models:
            loss, accuracy = test(model, self.testloader)
            losses.append(float(loss))
            accuracies.append(float(accuracy))
        return losses, accuracies


def client_initial_training(
    _clients: List[Client],
    _is_drift: bool,
    _is_drift_end: bool,
    _drift_recovery_method: str = None,
    _drifted_client_indices: List = None,
) -> List:
    """
    Train the clients initially using their local data.
    :param _clients: List of client instances
    :param _is_drift: Flag indicating whether drift has occurred or not
    :param _is_drift_end: Flag indicating whether the drift period has ended or not
    :param _drift_recovery_method: Drift recovery method to be used by the client
    :param _drifted_client_indices: List of client indices or client-index groups selected to undergo drift
    :return:  List of loss and accuracy of each client after the initial training
        1. FedRC: [([loss1, loss2,...], [acc1, acc2,...]), ..., ]
        2. Others: [(loss, accuracy), ..., ]
    """
    initial_client_loss_and_accuracy = []
    # All the clients are trained individually using local data initially
    for client in _clients:
        client.sample_data()
        expected_learning_rate = client.get_expected_fit_learning_rate(_drifted_client_indices)
        client.fit(
            _is_drift,
            _is_drift_end,
            None,
            client.client_id,
            _drift_recovery_method,
            _drifted_client_indices,
            None,
            expected_learning_rate=expected_learning_rate,
        )

        if _drift_recovery_method == constants.RecoveryAlgorithm.FEDRC:
            # Evaluate all FedRC models in the client
            losses, accuracies = (
                client.evaluate_fedrc_models()
            )  # returns ([loss1, loss2,...], [acc1, acc2,...])
            initial_client_loss_and_accuracy.append((losses, accuracies))
        else:
            initial_client_loss_and_accuracy.append(client.evaluate())  # return (loss, accuracy)

    return initial_client_loss_and_accuracy


def change_client_drift_recovery_method(
    clients: List[Client], drift_recovery_method: str, drifted_client_indices: List[int]
) -> None:
    """
    Change the drift recovery method of the clients.
    :param clients: List of client instances
    :param drift_recovery_method: New drift recovery method to be set
    :param drifted_client_indices: List of client indices or client-index groups that have experienced drift
    """
    drifted_client_ids = Client._normalize_drifted_client_ids(drifted_client_indices)
    if not drift_recovery_method == constants.RecoveryAlgorithm.FEDEX:
        for client in clients:
            if client.client_id in drifted_client_ids:
                client.drift_recovery_method = drift_recovery_method
    else:  # for FedEx
        for client in clients:  # FedEx variant 1
            if client.client_id in drifted_client_ids:
                client.drift_recovery_method = drift_recovery_method


def set_client_drift_ids(
    clients: List[Client],
    drifted_client_indices: List[int],
    unique_drift_ids: List[int],
    current_step_drift_patterns: List[int],
) -> None:
    """
    Sets/changes the drift pattern IDs of the drifted clients.
    :param clients: List of client instances
    :param drifted_client_indices: List of drift-affected client indices arranged in clusters (each inner list represents a cluster)
    :param unique_drift_ids : List of unique drift IDs
    :param current_step_drift_patterns: List of drift pattern IDs for the current drift timestep
    :return: None
    """
    for client in clients:
        for idx, cluster in enumerate(drifted_client_indices):
            if client.client_id in cluster:
                client.drift_id = current_step_drift_patterns[idx]
                break
            else:
                client.drift_id = unique_drift_ids[0]  # non-drifted clients, drift_ID=0


def get_client_by_id(clients: List[Client], client_id: int) -> Client:
    """
    Get the client instance by its ID.
    :param clients: List of client instances
    :param client_id: Client ID
    :return: Client instance
    """
    for client in clients:
        if client.client_id == client_id:
            return client
    raise ValueError(f"Client with ID {client_id} not found.")


def client_fn(
    client_id: int,
    if_iid: bool,
    num_local_epochs: int,
    mini_batch_size: int,
    _dataset: List[Dataset],
    drift_recovery_method: str,
    drifted_sample_proportion: float,
    fedrc_cluster_count: int,
    dataset_name: str,
    learning_rates=None,
    drift_recovery_parameters=None,
) -> Client:
    """
    Create a client instances on demand for the optimal use of resources.
    :param client_id: client id
    :param if_iid: whether the client has IID data or not
    :param num_local_epochs: number of local epochs, before being aggregation ready
    :param mini_batch_size: size of the batches for the clients to train on
    :param _dataset: train and test datasets
    :param drift_recovery_method: Drift recovery method to be used by the client
    :param drifted_sample_proportion: proportion of samples in the local training set to be drifted
    :param fedrc_cluster_count: number of models (clusters) in the client (is equivalent to the number of multiple
    models (clusters) in the server. Used in FedRC)
    :param dataset_name: name of the dataset
    :param learning_rates: learning-rate configuration used by Client.fit()
    :param drift_recovery_parameters: Drift recovery configuration used by client-side algorithms.
    :returns Client: A Client instance.
    """
    # Load model
    if (
        dataset_name == constants.DatasetNames.MNIST
        or dataset_name == constants.DatasetNames.F_MNIST
    ):
        _model = CNNModel()
    elif dataset_name == constants.DatasetNames.CIFAR_10:
        _model = CNNCIFAR10()
    elif dataset_name == constants.DatasetNames.CIFAR_100:
        _model = CNNCIFAR100()
    elif dataset_name == constants.DatasetNames.TINY_IMAGENET_200:
        _model = CNNTinyImageNet()
    else:
        raise ValueError("Unsupported dataset name")

    # Unpacking _dataset (which contains a subset of the complete training set (e.g., MNIST) and the global test set)
    local_trainset, testset = _dataset

    # Create a  single Flower client representing a single organization
    return Client(
        client_id=client_id,
        if_iid=if_iid,
        model=_model,
        epochs=num_local_epochs,
        mini_batch_size=mini_batch_size,
        local_trainset=local_trainset,
        testset=testset,
        drift_recovery_method=drift_recovery_method,
        drifted_sample_proportion=drifted_sample_proportion,
        fedrc_cluster_count=fedrc_cluster_count,
        learning_rates=learning_rates,
        drift_recovery_parameters=drift_recovery_parameters,
    )
