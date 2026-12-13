"""
Description: This module contains the functions to analyse the log data.

Author: Anonymous
Date: 10-01-2025
Version: 1.0
"""

from typing import List, Tuple, Union
import csv
import os
import statistics
import json
from pathlib import Path

import constants
from log_utils.logging import read_logs, write_structured_log
from plot_utils.plotting import plot_client_avg_performance_vs_rounds, plot_server_lvl_avg_performance_vs_rounds, \
    plot_server_overall_avg_performance_vs_rounds


def compare_mnist_reference_runs(reference_path: str, ablation_path: str) -> dict:
    """
    Compare completed reference runs only when their recorded training protocols match.
    Experiment labels are ignored; all network settings and software/source records must agree.
    :param reference_path: Sensitivity reference-check run directory
    :param ablation_path: Full FedTNT ablation run directory
    :return: Comparison status and exact metric equality, or reasons comparison was skipped
    """
    folders = [Path(reference_path), Path(ablation_path)]
    manifests = []
    for folder in folders:
        path = folder / 'run_manifest.json'
        if not path.exists():
            return dict(compared=False, reason='Missing run_manifest.json; rerun the documented full ablation first.', path=str(folder))
        manifest = json.loads(path.read_text())
        if manifest['status'] != 'completed':
            return dict(compared=False, reason='Run is not marked completed.', path=str(folder))
        manifests.append(manifest)
    protocols = []
    for manifest in manifests:
        configuration = manifest['configuration']
        recovery = configuration['drift_recovery_parameters']
        configuration['drift_recovery_parameters'] = {
            key: value for key, value in recovery.items()
            if key not in ['fedex_ablation_arm', 'sensitivity_point', 'sensitivity_alpha_target']
        }
        protocols.append(configuration)
    if protocols[0] != protocols[1]:
        return dict(compared=False, reason='Training/evaluation configurations differ; metrics need not match.')
    if any(manifests[0][key] != manifests[1][key] for key in ['package_versions', 'python', 'source_sha256', 'cuda']):
        return dict(compared=False, reason='Recorded software, CUDA hardware, or source hashes differ.')
    metrics = [read_logs(str(folder / (constants.Logs.CLIENT_LOG + constants.FileExtentions.PKL))) for folder in folders]
    return dict(compared=True, exact_client_log_match=metrics[0] == metrics[1],
                reference_path=reference_path, ablation_path=ablation_path,
                nta_note='NTA equality additionally requires the same counterfactual and calculation; this check compares raw loss/accuracy logs.')


def score_mnist_sensitivity(log_path: str, total_rounds: int = 100, start_round: int = 40) -> float:
    """
    Score a completed run using macro client validation accuracy over the selected rounds.
    :param log_path: Directory containing the standard client_log.pkl
    :param total_rounds: Expected number of logged rounds
    :param start_round: First round included in the score
    :return: Mean validation accuracy across clients and selected rounds
    """
    metrics = read_logs(os.path.join(log_path, constants.Logs.CLIENT_LOG + constants.FileExtentions.PKL))
    if len(metrics) != total_rounds:
        raise ValueError(f'Expected {total_rounds} round-indexed client logs.')
    return statistics.mean(statistics.mean(float(pair[1]) for pair in metrics[round_index])
                           for round_index in range(start_round, total_rounds))


def write_mnist_sensitivity_summary(rows: List[dict], output_path: str) -> None:
    """
    Save per-seed scores and a ranked table for the completed sensitivity points.
    Exact ties favor the earlier point; point zero is the reference configuration.
    :param rows: Completed runs with point index, parameters, seed and validation score
    :param output_path: Directory for CSV tables and selection metadata
    :return: None
    """
    os.makedirs(output_path, exist_ok=True)
    with open(os.path.join(output_path, 'sensitivity_runs.csv'), 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        grouped.setdefault(row['point_index'], []).append(row)
    summary = []
    for point_index, runs in grouped.items():
        scores = [run['validation_accuracy'] for run in runs]
        summary.append(dict(
            point_index=point_index,
            alpha=runs[0]['alpha'], delta_0=runs[0]['delta_0'],
            gamma=runs[0]['gamma'], delay=runs[0]['delay'],
            seed_count=len(scores), seeds=';'.join(str(run['seed']) for run in runs),
            mean_validation_accuracy=statistics.mean(scores),
            std_validation_accuracy=statistics.pstdev(scores) if len(scores) > 1 else '',
        ))
    summary.sort(key=lambda row: (-row['mean_validation_accuracy'], row['point_index']))
    with open(os.path.join(output_path, 'sensitivity_summary.csv'), 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    # Select only among points with the same completed seed set.
    seed_sets = {tuple(sorted(run['seed'] for run in runs)) for runs in grouped.values()}
    write_structured_log({
        'status': 'comparable' if len(seed_sets) == 1 else 'incomplete_seed_sets',
        'selected_among_completed_points': summary[0] if len(seed_sets) == 1 else None,
        'criterion': 'Maximize mean macro client validation accuracy over rounds 40..99, then average over seeds.',
        'tie_break': 'Lowest point index; reference configuration is point 0.',
        'scope': 'Completed sampled points only; not a Cartesian grid optimum or final test result.',
    }, os.path.join(output_path, 'sensitivity_selection'))


def as_scalar(x: Union[float, List[float]]) -> float:
    """
    #TODO: Docstring
    """
    if isinstance(x, list):
        return sum(x) / len(x) if len(x) > 0 else 0.0
    return float(x)


def compute_client_average_metrics(data: List[List[Tuple]]) -> List[Tuple[float, float]]:
    """
    Compute the average accuracy and loss for all clients in each round (epoch).

    :param data: List[List[Tuple[float, float]]], where:
                 - Outer List represents the number of epochs (rounds).
                 - Inner List represents the clients.
                 - Tuple contains (accuracy, loss) for each client.
    :return: List[Tuple[float, float]]: List of average (accuracy, loss) for each round.
    """
    averages = []

    for epoch_data in data:  # Iterate over each epoch
        total_loss = 0.0
        total_accuracy = 0.0
        num_clients = len(epoch_data)

        for client_metrics in epoch_data:  # Iterate over each client
            loss, accuracy = client_metrics

            total_loss += loss
            total_accuracy += accuracy

        # Calculate average accuracy and loss for the epoch
        avg_accuracy = total_accuracy / num_clients if num_clients > 0 else 0.0
        avg_loss = total_loss / num_clients if num_clients > 0 else 0.0

        averages.append((avg_accuracy, avg_loss))

    return averages


def compute_server_average_metrics(data: List[List[List[Tuple[float, float]]]]) -> Tuple[
    List[List[Tuple[float, float]]], List[Tuple[float, float]]]:
    """
    Compute the average accuracy and loss for all servers across depth levels in each round (epoch).
    Additionally, compute the overall average for all servers in each epoch.

    :param data: List[List[List[Tuple[float, float]]]], where:
                 - Outer List represents the number of epochs (rounds).
                 - Second List represents the depth levels of the hierarchy [root, ..., leaves].
                 - Inner List represents the servers inside a given depth level.
                 - Tuple contains (accuracy, loss) for each server.
    :return: Tuple containing:
             - List[List[Tuple[float, float]]]: Average (accuracy, loss) for each level in each epoch. [root, ..., leaves
             - List[Tuple[float, float]]: Overall average (accuracy, loss) for all servers in each epoch.
    """
    level_averages = []
    overall_averages = []

    for epoch_data in data:  # Iterate over each epoch
        epoch_level_averages = []
        total_accuracy = 0.0
        total_loss = 0.0
        num_servers_total = 0

        for depth_level_data in epoch_data:  # Iterate over each depth level
            level_accuracy = 0.0
            level_loss = 0.0
            num_servers_level = len(depth_level_data)

            for server_metrics in depth_level_data:  # Iterate over each server
                accuracy, loss = server_metrics
                level_accuracy += accuracy
                level_loss += loss

            # Calculate average for the current level
            avg_level_accuracy = level_accuracy / num_servers_level if num_servers_level > 0 else 0.0
            avg_level_loss = level_loss / num_servers_level if num_servers_level > 0 else 0.0
            epoch_level_averages.append((avg_level_accuracy, avg_level_loss))  # [root, ..., leaves]

            # Update overall totals
            total_accuracy += level_accuracy
            total_loss += level_loss
            num_servers_total += num_servers_level

        # Append level-wise averages for the current epoch
        level_averages.append(epoch_level_averages)

        # Calculate overall average for the epoch
        avg_epoch_accuracy = total_accuracy / num_servers_total if num_servers_total > 0 else 0.0
        avg_epoch_loss = total_loss / num_servers_total if num_servers_total > 0 else 0.0
        overall_averages.append((avg_epoch_accuracy, avg_epoch_loss))

    return level_averages, overall_averages


def split_clients_loss_and_accuracy(clients_loss_and_accuracy: List[List[Tuple[float, float]]],
                                    drifted_clients: List[int], drifted_groups: List[List[int]] = None
                                    ) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """
    Split the clients' loss and accuracy into drifted and non-drifted groups.

    :param clients_loss_and_accuracy: List of client performance data structured as,
                                      - Outer list represents epochs.
                                      - Inner list represents clients.
                                      - Tuple contains (loss, accuracy) for each client.
    :param drifted_clients: List of indices representing drifted clients.
    :param drifted_groups: List of lists representing drifted groups.
    :return: Two lists:
                - Non-drifted clients' loss and accuracy.
                - Drifted clients' loss and accuracy.
    """
    non_drifted_clients_loss_and_accuracy = [
        [performance for idx, performance in enumerate(epoch_data) if idx not in drifted_clients]
        for epoch_data in clients_loss_and_accuracy
    ]

    if drifted_groups is None:  # If synchronous drift
        drifted_clients_loss_and_accuracy = [
            [performance for idx, performance in enumerate(epoch_data) if idx in drifted_clients]
            for epoch_data in clients_loss_and_accuracy
        ]
    else:
        _drifted_groups = [drifted_groups[0], list(set(drifted_groups[1]) - set(drifted_groups[0]))]
        drifted_clients_loss_and_accuracy = []

        for group in _drifted_groups:
            drifted_clients_loss_and_accuracy.append(
                [[performance for idx, performance in enumerate(epoch_data) if idx in group]
                 for epoch_data in clients_loss_and_accuracy])

    return non_drifted_clients_loss_and_accuracy, drifted_clients_loss_and_accuracy


def plot_average_performance() -> None:
    """
    Read average performance logs_ and plot the average accuracy and loss for each round.
    :return: None
    """
    # Read the logs_
    client_file_name = constants.Paths.LOG_SAVE_PATH + constants.Logs.CLIENT_AVG_LOG + constants.FileExtesions.PKL
    server_lvl_file_name = constants.Paths.LOG_SAVE_PATH + constants.Logs.SERVER_LVL_AVG_LOG + constants.FileExtesions.PKL
    server_overall_file_name = constants.Paths.LOG_SAVE_PATH + constants.Logs.SERVER_OVERALL_AVG_LOG + constants.FileExtesions.PKL

    clients_avg_loss_and_accuracy = read_logs(client_file_name)
    server_lvl_avg_loss_and_accuracy = read_logs(server_lvl_file_name)
    server_overall_avg_loss_and_accuracy = read_logs(server_overall_file_name)

    # Plot the logs_
    plot_client_avg_performance_vs_rounds(clients_avg_loss_and_accuracy)
    plot_server_lvl_avg_performance_vs_rounds(server_lvl_avg_loss_and_accuracy)
    plot_server_overall_avg_performance_vs_rounds(server_overall_avg_loss_and_accuracy)


def convert_fedrc_metrics_to_pairs(data: List[List[List[Tuple[List[float], List[float]]]]], num_fedrc_clusters: int) -> List[
    List[List[List[Tuple[float, float]]]]]:
    """
    Reformat the FedRC loss and accuracy data structure to a logging compatible format.
    input -> [[([v1, v2, v3], [v4, v5, v6])]]
    output -> [(v1, v4)], [(v2, v5)], [(v3, v6)]
    :param data: FedRC loss and accuracy data
    :param num_fedrc_clusters: Number of FedRC clusters
    Returns: Re-formatted data
    """
    cluster_metrics = dict((cluster_idx, []) for cluster_idx in range(num_fedrc_clusters))

    # TODO: simplify this. Make this more meaningful. this is a quick and dirty solution.
    for epoch_data in data:
        cluster_epoch_metric = [[] for _ in range(num_fedrc_clusters)]
        for client_idx, client_metrics in enumerate(epoch_data): # here, len(epoch_data) = num_clients
            # if epoch contains exactly one element like [([..],[..])]
            acc_list, loss_list = client_metrics                # here, len(client_metrics) = 2, i.e., [acc_list, loss_list]
            reformatted_cluster_acc_loss = list(zip(acc_list, loss_list))   # here, len(reformatted_cluster_acc_loss) = num_fedrc_clusters

            for cluster_idx, reformatted_client_metrics in enumerate(reformatted_cluster_acc_loss):
                cluster_epoch_metric[cluster_idx].append(reformatted_client_metrics)

        # Append cluster-wise client-metrics for the epoch
        for cluster_idx in range(num_fedrc_clusters):
            cluster_metrics[cluster_idx].append(cluster_epoch_metric[cluster_idx])

    return list(cluster_metrics.values())
    # return [[list(group) for group in zip(*clients_metrics_reformatted)]]
