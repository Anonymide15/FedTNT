"""
Description: This file contains the Ditto aggregation strategy and personalized training helpers.

Ditto is a personalized federated learning method. The global/upload model path delegates aggregation to FedAvg, while
each client can train a separate personalized model with proximal regularization toward the global model.

Author: Anonymous
Date: 10-06-2026
Version: 1.0
"""

import copy
from typing import Dict, List, OrderedDict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

import constants
from strategy.FedAvg import FedAvg


def compute_ditto_proximal_loss(
    personal_model: nn.Module, global_model_params: OrderedDict, ditto_lambda: float
) -> torch.Tensor:
    """
    Compute Ditto's proximal regularization loss.
    :param personal_model: Client's persistent personalized model.
    :param global_model_params: State dictionary of the current global/server model.
    :param ditto_lambda: Regularization strength toward the global model.
    :return: Proximal loss tensor.
    """
    if ditto_lambda < 0:
        raise ValueError("ditto_lambda must be non-negative.")
    if global_model_params is None:
        raise ValueError("global_model_params is required for Ditto proximal loss.")

    proximal_loss = None
    for param_name, personal_param in personal_model.named_parameters():
        if param_name not in global_model_params:
            raise KeyError("Global model parameters are missing Ditto parameter: " + param_name)

        global_param = (
            global_model_params[param_name]
            .detach()
            .to(device=personal_param.device, dtype=personal_param.dtype)
        )
        parameter_loss = torch.sum(torch.square(personal_param - global_param))
        proximal_loss = parameter_loss if proximal_loss is None else proximal_loss + parameter_loss

    if proximal_loss is None:
        reference_param = next(personal_model.parameters(), None)
        device = reference_param.device if reference_param is not None else torch.device('cpu')
        proximal_loss = torch.tensor(0.0, device=device)

    return 0.5 * ditto_lambda * proximal_loss


def evaluate_ditto_validation_loss(
    personal_model: nn.Module, validation_loader: DataLoader
) -> float:
    """
    Evaluate a Ditto personalized model on held-out validation data.
    :param personal_model: Client's persistent personalized model.
    :param validation_loader: Held-out validation data loader.
    :return: Average validation loss.
    """
    if validation_loader is None:
        raise ValueError("validation_loader is required for Ditto dynamic lambda selection.")

    reference_param = next(personal_model.parameters(), None)
    if reference_param is None:
        raise ValueError("Ditto validation requires a model with parameters.")
    device = reference_param.device

    criterion = nn.CrossEntropyLoss(reduction='sum')
    total_loss = 0.0
    total_samples = 0

    was_training = personal_model.training
    personal_model.eval()
    with torch.no_grad():
        for inputs, labels in validation_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = personal_model(inputs)
            total_loss += criterion(outputs, labels).item()
            total_samples += labels.size(0)

    if was_training:
        personal_model.train()

    if total_samples == 0:
        raise ValueError("Ditto dynamic lambda validation data is empty.")

    return total_loss / total_samples


def train_ditto_personal_model(
    personal_model: nn.Module,
    trainloader: DataLoader,
    global_model_params: OrderedDict,
    ditto_lambda: float,
    epochs: int,
    lr: float,
    max_batches_per_epoch: int = 10,
    verbose: bool = False,
    dynamic_lambda: bool = False,
    lambda_candidates: Optional[List[float]] = None,
    validation_loader: DataLoader = None,
    rate_observer=None,
) -> List[float]:
    """
    Train a Ditto personalized model with proximal regularization toward the global model.
    :param personal_model: Client's persistent personalized model.
    :param trainloader: Client training data loader.
    :param global_model_params: State dictionary of the current global/server model.
    :param ditto_lambda: Regularization strength toward the global model.
    :param epochs: Number of local personalized-training epochs.
    :param lr: Learning rate for the personalized model optimizer.
    :param max_batches_per_epoch: Maximum number of batches used per epoch.
    :param verbose: Whether to print training progress.
    :param dynamic_lambda: Whether to choose lambda locally using validation loss.
    :param lambda_candidates: Candidate lambda values for dynamic selection.
    :param validation_loader: Held-out client validation data for dynamic selection.
    :param rate_observer: Optional callback receiving actual optimizer parameter-group rates.
    :return: Selected lambda values, one entry per dynamic personalized update.
    """
    if trainloader is None:
        raise ValueError("trainloader is required for Ditto personalized training.")
    if epochs <= 0:
        return []
    if lr is None or lr <= 0:
        raise ValueError("A positive learning rate is required for Ditto personalized training.")
    if max_batches_per_epoch <= 0:
        raise ValueError("max_batches_per_epoch must be positive.")
    if dynamic_lambda and not lambda_candidates:
        raise ValueError("lambda_candidates are required when dynamic_lambda=True.")

    reference_param = next(personal_model.parameters(), None)
    if reference_param is None:
        raise ValueError("Ditto personalized training requires a model with parameters.")
    device = reference_param.device

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(personal_model.parameters(), lr=lr)
    if rate_observer is not None:
        rate_observer(
            'ditto_personalized', 'adam', [float(group['lr']) for group in optimizer.param_groups]
        )
    selected_lambdas = []

    personal_model.train()
    for epoch in range(epochs):
        correct, total, epoch_loss = 0, 0, 0.0

        for batch_idx, (_x, _y) in enumerate(trainloader):
            if batch_idx >= max_batches_per_epoch:
                break

            inputs = _x.to(device)
            labels = _y.to(device)

            if dynamic_lambda and validation_loader is not None:
                best_lambda = None
                best_loss = None
                best_model_params = None

                # Upstream Ditto tries candidate lambdas locally and keeps the update with the best validation loss.
                for candidate_lambda in lambda_candidates:
                    candidate_model = copy.deepcopy(personal_model).to(device)
                    candidate_optimizer = torch.optim.Adam(candidate_model.parameters(), lr=lr)
                    if rate_observer is not None:
                        rate_observer(
                            'ditto_lambda_candidate',
                            'adam',
                            [float(group['lr']) for group in candidate_optimizer.param_groups],
                        )

                    candidate_optimizer.zero_grad()
                    candidate_outputs = candidate_model(inputs)
                    candidate_task_loss = criterion(candidate_outputs, labels)
                    candidate_proximal_loss = compute_ditto_proximal_loss(
                        candidate_model, global_model_params, candidate_lambda
                    )
                    candidate_loss = candidate_task_loss + candidate_proximal_loss
                    candidate_loss.backward()
                    candidate_optimizer.step()

                    validation_loss = evaluate_ditto_validation_loss(
                        candidate_model, validation_loader
                    )
                    if best_loss is None or validation_loss < best_loss:
                        best_lambda = candidate_lambda
                        best_loss = validation_loss
                        best_model_params = copy.deepcopy(candidate_model.state_dict())

                personal_model.load_state_dict(best_model_params)
                selected_lambdas.append(float(best_lambda))

                outputs = personal_model(inputs)
                loss = criterion(outputs, labels) + compute_ditto_proximal_loss(
                    personal_model, global_model_params, best_lambda
                )
            else:
                optimizer.zero_grad()
                outputs = personal_model(inputs)
                task_loss = criterion(outputs, labels)
                proximal_loss = compute_ditto_proximal_loss(
                    personal_model, global_model_params, ditto_lambda
                )
                loss = task_loss + proximal_loss
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            total += labels.size(0)
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()

        if verbose:
            epoch_acc = correct / total if total > 0 else 0.0
            print(
                f"Ditto Personal Train Epoch {epoch + 1}: train loss {epoch_loss}, accuracy {epoch_acc}"
            )

    return selected_lambdas


class Ditto:
    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name
        self.fedavg = FedAvg(constants.RecoveryAlgorithm.FEDAVG)

    def aggregate_models(
        self,
        server_model: nn.Module,
        client_model_params_dict: Dict[str, OrderedDict],
        client_model_params_list: List[OrderedDict] = None,
        client_sample_counts_dict: Dict[int, int] = None,
    ) -> None:
        """
        Aggregate uploaded global client models using FedAvg.
        :param server_model: The server model to update.
        :param client_model_params_dict: Dictionary of client model parameters.
        :param client_model_params_list: Optional list of client model parameters.
        :param client_sample_counts_dict: Optional client sample counts for weighted aggregation.
        :return: None
        """
        self.fedavg.aggregate_models(
            server_model,
            client_model_params_dict,
            client_model_params_list,
            client_sample_counts_dict,
        )


def aggregator_fn():
    """Returns an instance of the Ditto aggregation strategy."""
    _strategy = Ditto(strategy_name=constants.RecoveryAlgorithm.DITTO)
    return _strategy
