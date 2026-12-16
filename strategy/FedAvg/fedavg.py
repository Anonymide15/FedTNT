"""
Description: This file consists the Averaging functions for FedAvg algorithm.

Author: Anonymous
Date: 19-10-2024
Version: 1.0
"""

from typing import List, OrderedDict, Dict

import torch
from torch import nn

import constants
from distance_metrics.distance_metrics import compute_euclidean_distance_weights
from models.model import set_parameters


class FedAvg:
    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name

    def aggregate_models(
        self,
        server_model: nn.Module,
        client_model_params_dict: Dict[str, OrderedDict],
        client_model_params_list: List[OrderedDict] = None,
        client_sample_counts_dict: Dict[int, int] = None,
    ) -> None:
        """
        Aggregate the client models to the global model, using weighted averaging, and returns the new aggregated model.
        :param server_model: The server (edge or global) model
        :param client_model_params_dict: Dictionary containing the server IDs (keys) and the corresponding state dicts of the client models
        :param client_model_params_list: List of state dicts of the client models (used in the FedAU implementation)
        :param client_sample_counts_dict: Dictionary of client local training sample counts for weighted averaging
        :return: None
        """
        # Keep the current server state as the template for the aggregated parameter dictionary.
        server_model_params = server_model.state_dict()

        if client_model_params_dict is not None:
            # Preserve the dictionary order so client IDs, model params, and sample counts stay aligned.
            client_ids = list(client_model_params_dict.keys())
            client_model_params_list = list(client_model_params_dict.values())
        else:
            # Older call sites may pass only a list of model params; synthetic IDs preserve list order.
            client_ids = list(range(len(client_model_params_list)))

        # Use sample-count weights for client aggregation when available; keep equal weights as a fallback for
        # server-to-server aggregation and older call sites.
        if client_sample_counts_dict is not None:
            # Build a sample-count tensor in the same order as client_model_params_list.
            sample_counts = torch.tensor(
                [client_sample_counts_dict[client_id] for client_id in client_ids],
                dtype=torch.float32,
            )
            # Normalize local data sizes into FedAvg aggregation weights.
            total_samples = sample_counts.sum()
            if total_samples <= 0:
                raise ValueError("FedAvg weighted aggregation requires positive sample counts.")
            aggregation_weights = sample_counts / total_samples
        else:
            # Equal weighting keeps the previous behavior for paths without client sample counts.
            aggregation_weights = torch.ones(
                len(client_model_params_list), dtype=torch.float32
            ) / len(client_model_params_list)

        # Start from a copy of the server parameters, then replace each tensor with its aggregate.
        updated_server_model_params = server_model_params.copy()
        for key in updated_server_model_params.keys():
            # for key in model_keys:
            # Previous simple averaging of weights:
            # updated_server_model_params[key] = torch.stack(
            #     [client_model_params[key].float() for client_model_params in client_model_params_list], 0).mean(0)
            # Stack the same parameter tensor from every participating client.
            parameter_stack = torch.stack(
                [
                    client_model_params[key].float()
                    for client_model_params in client_model_params_list
                ],
                0,
            )
            # Move weights to the parameter tensor device before multiplying.
            parameter_weights = aggregation_weights.to(parameter_stack.device)
            # Broadcast one scalar aggregation weight across every parameter tensor dimension.
            updated_server_model_params[key] = (
                parameter_weights.view(-1, *([1] * (parameter_stack.dim() - 1))) * parameter_stack
            ).sum(dim=0)

        # Load the FedAvg-ed parameters to the server model
        set_parameters(server_model, updated_server_model_params)


def aggregator_fn():
    """Returns an instance of the FedAvg aggregation strategy"""
    _strategy = FedAvg(strategy_name=constants.RecoveryAlgorithm.FEDAVG)
    return _strategy
