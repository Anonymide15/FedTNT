"""
Description: This file contains the FedCollab aggregation strategy and collaboration solver helpers.

FedCollab is introduced in small steps. The strategy follows the same public interface as the existing strategies and
delegates aggregation to FedAvg until coalition-aware aggregation is wired into the federated network. The helper
functions below mirror the original FedCollab collaboration optimization objective.

Author: Anonymous
Date: 19-05-2026
Version: 1.0
"""

import copy
import math
from itertools import combinations
from typing import Dict, List, OrderedDict, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import constants
from models.model import set_parameters
from strategy.FedAvg import FedAvg


def get_client_sample_counts(clients: List) -> torch.Tensor:
    """
    Get each client's local training sample count.
    :param clients: List of federated clients.
    :return: Tensor of local training sample counts.
    """
    sample_counts = []
    for client in clients:
        if not hasattr(client, 'local_trainset'):
            raise AttributeError(
                "FedCollab sample-count extraction expects clients to have 'local_trainset'."
            )
        sample_counts.append(len(client.local_trainset))

    return torch.tensor(sample_counts, dtype=torch.float32)


def compute_beta(sample_counts) -> torch.Tensor:
    """
    Compute the FedCollab quantity vector beta_i = m_i / sum_j(m_j).
    :param sample_counts: Client sample counts.
    :return: Tensor of normalized client quantities.
    """
    sample_counts = torch.as_tensor(sample_counts, dtype=torch.float32)
    total_samples = sample_counts.sum()
    if total_samples <= 0:
        raise ValueError("FedCollab beta cannot be computed from zero total samples.")

    return sample_counts / total_samples


def compute_label_distribution_distance(clients: List, num_classes: int) -> torch.Tensor:
    """
    Compute pairwise client distances from normalized local label distributions.
    :param clients: List of federated clients.
    :param num_classes: Number of classes in the dataset.
    :return: N x N symmetric total-variation distance matrix.
    """
    if num_classes <= 0:
        raise ValueError("FedCollab label-distribution distance requires a positive num_classes.")
    if not clients:
        raise ValueError("FedCollab label-distribution distance requires at least one client.")

    label_distributions = []
    for client in clients:
        if not hasattr(client, 'local_trainset'):
            raise AttributeError(
                "FedCollab label-distance extraction expects clients to have 'local_trainset'."
            )

        labels = _extract_labels(client.local_trainset)
        if labels.numel() == 0:
            raise ValueError(
                "FedCollab label-distribution distance cannot use an empty client dataset."
            )
        if torch.any(labels < 0) or torch.any(labels >= num_classes):
            raise ValueError("FedCollab label values must be in [0, num_classes).")

        label_counts = torch.bincount(labels, minlength=num_classes).float()
        label_distributions.append(label_counts / label_counts.sum())

    label_distributions = torch.stack(label_distributions)
    distance_matrix = 0.5 * torch.cdist(label_distributions, label_distributions, p=1)
    distance_matrix.fill_diagonal_(0)

    return distance_matrix


def compute_discriminator_distance(
    clients: List,
    num_classes: int,
    divergence: str = 'C',
    model_type: str = 'mlp',
    rounds: int = 100,
    iters: int = 1,
    batch_size: int = 32,
    lr: float = 0.01,
    optimizer_name: str = 'sgd',
    eval_rounds: int = 10,
    early_stop: int = -1,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Estimate pairwise client divergence by training binary domain discriminators.
    :param clients: List of federated clients.
    :param num_classes: Number of dataset classes.
    :param divergence: FedCollab discriminator divergence type, 'C' uses labels and 'H' uses features only.
    :param model_type: Discriminator model type, 'mlp' or 'linear'.
    :param rounds: Number of discriminator communication rounds per client pair.
    :param iters: Local discriminator batches per client per round.
    :param batch_size: Discriminator training batch size.
    :param lr: Discriminator optimizer learning rate.
    :param optimizer_name: Optimizer name, 'sgd' or 'adam'.
    :param eval_rounds: Evaluate every k discriminator rounds.
    :param early_stop: Stop after this many evaluations without improvement; <= 0 disables early stopping.
    :param device: Torch device used for discriminator training.
    :return: N x N symmetric discriminator-based distance matrix.
    """
    if divergence not in {'C', 'H'}:
        raise ValueError("FedCollab discriminator divergence must be 'C' or 'H'.")
    if model_type not in {'mlp', 'linear'}:
        raise ValueError("FedCollab discriminator model_type must be 'mlp' or 'linear'.")
    if rounds <= 0:
        raise ValueError("FedCollab discriminator rounds must be positive.")
    if iters <= 0:
        raise ValueError("FedCollab discriminator iters must be positive.")
    if batch_size <= 0:
        raise ValueError("FedCollab discriminator batch_size must be positive.")
    if eval_rounds <= 0:
        raise ValueError("FedCollab discriminator eval_rounds must be positive.")
    if not clients:
        raise ValueError("FedCollab discriminator distance requires at least one client.")

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sample_shape = _get_sample_shape(clients[0].local_trainset)
    label_dim = max(2, num_classes) if divergence == 'C' else None
    distance_matrix = torch.zeros((len(clients), len(clients)), dtype=torch.float32)

    for client_i_idx, client_j_idx in combinations(range(len(clients)), 2):
        estimator = _DiscriminatorDistanceEstimator(sample_shape, label_dim, model_type).to(device)
        initial_state = copy.deepcopy(estimator.state_dict())
        best_metric = -math.inf
        rounds_no_improve = 0

        loader_i = DataLoader(
            clients[client_i_idx].local_trainset, batch_size=batch_size, shuffle=True
        )
        loader_j = DataLoader(
            clients[client_j_idx].local_trainset, batch_size=batch_size, shuffle=True
        )

        state_g = copy.deepcopy(initial_state)
        for round_idx in range(rounds):
            state_i = _train_discriminator_local(
                estimator,
                state_g,
                loader_i,
                domain_id=0,
                num_iters=iters,
                lr=lr,
                optimizer_name=optimizer_name,
                device=device,
            )
            state_j = _train_discriminator_local(
                estimator,
                state_g,
                loader_j,
                domain_id=1,
                num_iters=iters,
                lr=lr,
                optimizer_name=optimizer_name,
                device=device,
            )
            state_g = _average_state_dicts(state_i, state_j)

            if round_idx % eval_rounds == 0:
                estimator.load_state_dict(state_g, strict=True)
                metric = _evaluate_discriminator_accuracy(
                    estimator, loader_i, domain_id=0, device=device
                ) + _evaluate_discriminator_accuracy(
                    estimator, loader_j, domain_id=1, device=device
                )
                if metric > best_metric:
                    best_metric = metric
                    rounds_no_improve = 0
                else:
                    rounds_no_improve += 1
                    if 0 < early_stop <= rounds_no_improve:
                        break

        if best_metric == -math.inf:
            estimator.load_state_dict(state_g, strict=True)
            best_metric = _evaluate_discriminator_accuracy(
                estimator, loader_i, domain_id=0, device=device
            ) + _evaluate_discriminator_accuracy(estimator, loader_j, domain_id=1, device=device)

        # Upstream stores 1/2 divergence as summed balanced accuracy minus one.
        distance = max(0.0, float(best_metric - 1.0))
        distance_matrix[client_i_idx, client_j_idx] = distance
        distance_matrix[client_j_idx, client_i_idx] = distance

    return distance_matrix


def choice_to_fixed_alpha(choice, beta) -> torch.Tensor:
    """
    Convert a client-to-coalition assignment into fixed FedCollab collaboration weights.
    :param choice: Tensor/list where choice[i] is client i's coalition ID.
    :param beta: Quantity vector.
    :return: Collaboration matrix alpha.
    """
    choice = torch.as_tensor(choice, dtype=torch.long)
    beta = torch.as_tensor(beta, dtype=torch.float32)
    _validate_choice_and_beta(choice, beta)

    num_clients = len(choice)
    alpha = torch.zeros(num_clients, num_clients, dtype=torch.float32, device=beta.device)
    alpha[choice.view(-1, 1) == choice.view(1, -1)] = 1.0
    alpha = alpha * beta.view(1, -1)

    row_sums = alpha.sum(dim=1, keepdim=True)
    if torch.any(row_sums <= 0):
        raise ValueError("FedCollab alpha contains an empty coalition row.")

    return alpha / row_sums


def evaluate_collaboration(choice, distance_matrix, total_samples, beta, c) -> torch.Tensor:
    """
    Evaluate FedCollab's per-client collaboration objective.
    :param choice: Tensor/list where choice[i] is client i's coalition ID.
    :param distance_matrix: Pairwise client divergence/distance matrix.
    :param total_samples: Total number of client training samples, m in the FedCollab code.
    :param beta: Quantity vector.
    :param c: Trade-off between generalization error and distribution shift.
    :return: Per-client objective values.
    """
    choice = torch.as_tensor(choice, dtype=torch.long)
    beta = torch.as_tensor(beta, dtype=torch.float32)
    distance_matrix = torch.as_tensor(distance_matrix, dtype=torch.float32)
    total_samples = torch.as_tensor(total_samples, dtype=torch.float32)

    _validate_choice_and_beta(choice, beta)
    _validate_distance_matrix(distance_matrix, len(beta))

    if total_samples <= 0:
        raise ValueError("FedCollab objective requires positive total_samples.")

    distance_matrix = torch.clamp(distance_matrix, min=0)
    alpha = choice_to_fixed_alpha(choice, beta)
    gen_errors = torch.sqrt((torch.square(alpha) / beta.view(1, -1)).sum(dim=1) / total_samples)
    shift_errors = (alpha * distance_matrix).sum(dim=1)

    return c * gen_errors + shift_errors


def solve_collaboration_structure(
    distance_matrix,
    total_samples,
    beta,
    c,
    max_iter: int = 100,
    restarts: int = 100,
    seed: int = 0,
    shuffle: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, List]:
    """
    Solve FedCollab's discrete collaboration structure using the original greedy local-search pattern.
    :param distance_matrix: Pairwise client divergence/distance matrix.
    :param total_samples: Total number of client training samples, m in the FedCollab code.
    :param beta: Quantity vector.
    :param c: Trade-off between generalization error and distribution shift.
    :param max_iter: Maximum greedy passes per restart.
    :param restarts: Number of solver restarts.
    :param seed: Random seed for shuffled client visits.
    :param shuffle: Whether to visit clients in shuffled order.
    :return: Best choice tensor, best scalar objective, and optimization logs_ for each restart.
    """
    beta = torch.as_tensor(beta, dtype=torch.float32)
    distance_matrix = torch.as_tensor(distance_matrix, dtype=torch.float32)
    _validate_distance_matrix(distance_matrix, len(beta))

    if max_iter < 0:
        raise ValueError("max_iter must be non-negative.")
    if restarts <= 0:
        raise ValueError("restarts must be positive.")

    generator = torch.Generator(device='cpu')
    generator.manual_seed(seed)

    best_choice = None
    best_error = None
    logs = []

    for _ in range(restarts):
        choice, error, log = _discrete_solver(
            distance_matrix=distance_matrix,
            total_samples=total_samples,
            beta=beta,
            c=c,
            max_iter=max_iter,
            shuffle=shuffle,
            generator=generator,
        )
        if best_error is None or error < best_error:
            best_choice = choice.clone()
            best_error = error.clone()
        logs.append(log)

    return best_choice, best_error, logs


def choice_to_coalitions(choice) -> List[List[int]]:
    """
    Convert a client-to-coalition assignment into a list of coalitions.
    :param choice: Tensor/list where choice[i] is client i's coalition ID.
    :return: List of client-index coalitions.
    """
    choice = torch.as_tensor(choice, dtype=torch.long)
    coalitions = []
    for coalition_id in torch.unique(choice, sorted=True):
        coalition = torch.where(choice == coalition_id)[0].tolist()
        if coalition:
            coalitions.append(coalition)

    return coalitions


def _discrete_solver(
    distance_matrix,
    total_samples,
    beta,
    c,
    max_iter: int,
    shuffle: bool,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    """
    Internal implementation of the original FedCollab discrete solver.
    """
    num_clients = len(beta)
    choice = torch.arange(num_clients, dtype=torch.long)
    log = []

    for _ in range(max_iter):
        if shuffle:
            client_ids = torch.randperm(num_clients, generator=generator)
        else:
            client_ids = torch.arange(num_clients)

        early_stop = True

        for query_id in client_ids:
            previous_coalition = choice[query_id].item()
            previous_error = _reduce_objective(
                evaluate_collaboration(choice, distance_matrix, total_samples, beta, c)
            )
            log.append(float(previous_error))

            for coalition_id in range(num_clients):
                choice[query_id] = coalition_id
                error = _reduce_objective(
                    evaluate_collaboration(choice, distance_matrix, total_samples, beta, c)
                )

                if error < previous_error:
                    previous_coalition = coalition_id
                    previous_error = error
                    early_stop = False

            choice[query_id] = previous_coalition

        if early_stop:
            break

    error = _reduce_objective(
        evaluate_collaboration(choice, distance_matrix, total_samples, beta, c)
    )

    return choice, error, log


def _reduce_objective(errors: torch.Tensor) -> torch.Tensor:
    """Match the original FedCollab discrete solver's unweighted-average reduction."""
    return errors.mean()


def _validate_choice_and_beta(choice: torch.Tensor, beta: torch.Tensor) -> None:
    if choice.ndim != 1 or beta.ndim != 1:
        raise ValueError("FedCollab choice and beta must be 1-D.")
    if len(choice) != len(beta):
        raise ValueError("FedCollab choice and beta must have the same length.")
    if torch.any(beta <= 0):
        raise ValueError("FedCollab beta values must be positive.")


def _validate_distance_matrix(distance_matrix: torch.Tensor, num_clients: int) -> None:
    if distance_matrix.shape != (num_clients, num_clients):
        raise ValueError("FedCollab distance_matrix must be N x N, matching beta length.")


def _extract_labels(dataset) -> torch.Tensor:
    """
    Extract labels from common FedTNT/PyTorch dataset forms.
    """
    if hasattr(dataset, 'indices') and hasattr(dataset, 'dataset'):
        base_labels = _extract_labels(dataset.dataset)
        indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        return base_labels[indices].long().view(-1)

    if hasattr(dataset, 'targets'):
        return torch.as_tensor(dataset.targets, dtype=torch.long).view(-1)

    if hasattr(dataset, '_original_targets'):
        return torch.as_tensor(dataset._original_targets, dtype=torch.long).view(-1)

    if hasattr(dataset, 'labels'):
        return torch.as_tensor(dataset.labels, dtype=torch.long).view(-1)

    labels = []
    for sample in dataset:
        label = sample[1]
        if isinstance(label, torch.Tensor):
            label = label.item()
        labels.append(label)

    return torch.as_tensor(labels, dtype=torch.long).view(-1)


class _DiscriminatorDistanceEstimator(nn.Module):
    def __init__(self, sample_shape, label_dim=None, model_type: str = 'mlp'):
        super().__init__()
        self.use_label = label_dim is not None
        self.label_dim = label_dim
        flattened_dim = int(math.prod(sample_shape))

        if model_type == 'linear':
            hidden_dim = 1
            self.feature_layer = nn.Linear(flattened_dim, hidden_dim)
            self.label_layer = nn.Linear(label_dim, hidden_dim) if self.use_label else None
            self.output_layer = None
        else:
            hidden_dim = 200
            self.feature_layer = nn.Linear(flattened_dim, hidden_dim)
            self.label_layer = nn.Linear(label_dim, hidden_dim) if self.use_label else None
            self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x, y=None):
        x = x.view(x.size(0), -1).float()
        x = self.feature_layer(x)

        if self.use_label:
            y = F.one_hot(y.long(), num_classes=self.label_dim).float()
            y = self.label_dim / ((self.label_dim - 1) ** 0.5) * y
            x = x + 2 * self.label_layer(y)

        if self.output_layer is None:
            return x

        x = torch.relu(x)
        return self.output_layer(x)


def _get_sample_shape(dataset) -> Tuple[int, ...]:
    sample, _ = dataset[0]
    return tuple(sample.shape)


def _train_discriminator_local(
    model: nn.Module,
    initial_state: OrderedDict,
    loader: DataLoader,
    domain_id: int,
    num_iters: int,
    lr: float,
    optimizer_name: str,
    device: torch.device,
) -> OrderedDict:
    model.load_state_dict(initial_state, strict=True)
    model.train()
    optimizer = _create_discriminator_optimizer(model, optimizer_name, lr)
    criterion = nn.BCEWithLogitsLoss()
    iterator = iter(loader)

    for _ in range(num_iters):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)

        x = x.to(device)
        y = y.to(device)
        domain_targets = torch.full((y.size(0), 1), float(domain_id), device=device)

        optimizer.zero_grad()
        logits = model(x, y)
        loss = criterion(logits, domain_targets)
        loss.backward()
        optimizer.step()

    return copy.deepcopy(model.state_dict())


def _evaluate_discriminator_accuracy(
    model: nn.Module, loader: DataLoader, domain_id: int, device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            domain_targets = torch.full((y.size(0), 1), float(domain_id), device=device)
            logits = model(x, y)
            correct += logits.ge(0).eq(domain_targets.bool()).sum().item()
            total += y.size(0)

    return correct / total if total > 0 else 0.0


def _average_state_dicts(state_i: OrderedDict, state_j: OrderedDict) -> OrderedDict:
    averaged_state = copy.deepcopy(state_i)
    for key in averaged_state.keys():
        averaged_state[key] = (state_i[key] + state_j[key]) / 2

    return averaged_state


def _create_discriminator_optimizer(model: nn.Module, optimizer_name: str, lr: float):
    if optimizer_name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr)
    if optimizer_name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr)
    raise ValueError("FedCollab discriminator optimizer_name must be 'sgd' or 'adam'.")


class FedCollab:
    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name
        self.fedavg = FedAvg(constants.RecoveryAlgorithm.FEDAVG)

    def aggregate_models(
        self,
        server_model: nn.Module,
        client_model_params_dict: Dict[str, OrderedDict],
        client_model_params_list: List[OrderedDict] = None,
    ) -> None:
        """
        Aggregate client models using the current FedCollab fallback behavior.

        This first integration step intentionally delegates to FedAvg so the
        strategy can be imported and exercised before coalition-specific logic is
        introduced.
        :param server_model: The server model to update.
        :param client_model_params_dict: Dictionary of client model parameters.
        :param client_model_params_list: Optional list of client model parameters.
        :return: None
        """
        self.fedavg.aggregate_models(
            server_model, client_model_params_dict, client_model_params_list
        )

    def aggregate_models_weighted(
        self,
        server_model: nn.Module,
        client_model_params_dict: Dict[str, OrderedDict],
        client_sample_counts_dict: Dict[int, int],
    ) -> None:
        """
        Aggregate coalition client models using sample-count weighted FedAvg.
        :param server_model: The coalition server model to update.
        :param client_model_params_dict: Dictionary of client model parameters.
        :param client_sample_counts_dict: Dictionary of client local training sample counts.
        :return: None
        """
        client_ids = list(client_model_params_dict.keys())
        sample_counts = torch.tensor(
            [client_sample_counts_dict[client_id] for client_id in client_ids], dtype=torch.float32
        )
        total_samples = sample_counts.sum()
        if total_samples <= 0:
            raise ValueError("FedCollab weighted aggregation requires positive sample counts.")

        weights = sample_counts / total_samples
        client_model_params_list = [client_model_params_dict[client_id] for client_id in client_ids]
        updated_server_model_params = server_model.state_dict().copy()

        for key in updated_server_model_params.keys():
            parameter_stack = torch.stack(
                [
                    client_model_params[key].float()
                    for client_model_params in client_model_params_list
                ],
                0,
            )
            parameter_weights = weights.to(parameter_stack.device)
            updated_server_model_params[key] = (
                parameter_weights.view(-1, *([1] * (parameter_stack.dim() - 1))) * parameter_stack
            ).sum(dim=0)

        set_parameters(server_model, updated_server_model_params)


def aggregator_fn():
    """Returns an instance of the FedCollab aggregation strategy."""
    _strategy = FedCollab(strategy_name=constants.RecoveryAlgorithm.FEDCOLLAB)
    return _strategy
