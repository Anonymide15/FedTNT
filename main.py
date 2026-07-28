"""
This is the main entry point for the simulation. You can run this script

Author: Anonymous
Date: 02-04-2025
Version: 2.0
"""
import constants
from federated_network.network import FederatedNetwork

import os
import random
import numpy as np
import torch

# Prevents the error on CUDA device-side assertion failure, which are likely triggered by invalid tensor operations
# (e.g., NaN, Inf, or out-of-bounds values) during loss computation in the training loop.
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make PyTorch deterministic enough for experiments
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return seed


def main():
    seed = 42
    experiment_seed = seed_everything(seed)

    async_drift_specs = dict(
        # num_drift_groups=2,  # Number of groups of clients that are affected by the drift asynchronously
        drift_groups=None,  # Groups of clients that are affected by the drift asynchronously
        drifted_sample_proportion=0.9,  # Portion of the client dataset that is affected by the drift
        # drift_split_round=0.8,  # Times at which the drift is split into multiple asynchronous drifts,
        # # Whether to read the asynchronous drift patterns from the ./drift_concepts/scenarios directory
        # is_read_scenarios=True,
        # # Scenario number for the asynchronous drift patterns defined in the ./drift_concepts/scenarios directory
        # scenario_num=1
    )

    # Define the drift mode
    drift_mode = constants.DriftMode.LABEL_SWAP_INCREMENTAL_STEPS
    is_synchronous = not (drift_mode in [constants.DriftMode.LABEL_SWAP_INCREMENTAL_STEPS])    # Asynchronous for LABEL_SWAP_INCREMENTAL_STEPS

    # Define the drift specifications
    drift_specifications = dict(
        # ==========================
        # General to all drift types
        # ==========================
        # drift_step_rounds[2], the last drift_step_round indicates the end of the drift period.
        is_synchronous=is_synchronous,  # If the drift is synchronous or asynchronous
        is_random=False, # Whether to randomly select the clients to be affected by the drift
        async_drift_specs=async_drift_specs,  # Specifications for the asynchronous case
        is_adopt_drift=True,  # Whether the drift should be adopted or rejected
        #--------------------------------------------------------------------------------
        # Scenario A- minority split
        # clients_fraction=1,
        clients_fraction=0.3,  # Fraction of clients that are drift affected(literature also uses a list of fractions)
        #--------------------------------------------------------------------------------
        # drift_group_proportions=[[0.1, 0.9],  # Scenario B
        #                          [0.8, 0.2]],
        drift_group_proportions=[[1], [1], [1]],
        # drift_group_proportions=[[1]],  # Proportions drift affected client groups sizes: outer list - timesteps: inner list: group size proportions
        # # Scenario B- balanced split
        # clients_fraction=0.5,
        # drift_group_proportions=[[1]],
        # # Scenario C- majority split
        # clients_fraction=0.8,
        # drift_group_proportions=[[1]],
        #--------------------------------------------------------------------------------
        drift_mode=drift_mode,  # Drift creation method
        # drift_mode = constants.DriftMode.[LABEL_SWAP_ONCE, LABEL_SWAP_INCREMENTAL_STEPS, ROTATION_GRADUAL,
        # ROTATION_GRADUAL_INCREMENTAL, ROTATION_STEP_INCREMENTAL]
        # --------------------------------------------------------------------------------
        drift_step_rounds=[0.4, 0.6, 0.7, 1],
        # drift_step_rounds=[0.4, 0.6, 0.85, 1],
        # drift_step_rounds=[0.4, 0.6, 0.95, 1],
        # drift_step_rounds=[0.4, 1],
        # --------------------------------------------------------------------------------
        # Therefore, it must have at least two entries (start and end of drift).
        max_rotation=45,  # Maximum rotation angle for the drift created by rotations
        class_pairs_to_swap=[[(1, 2), (3, 4)], [(5, 7)]],  # label indices (not the class names)
        #---------------------------------------------------------------------------------
        # MNIST, CIFAR-10: for asynchronous drift in clustering algorithms
        drift_pattern_id_map = {
            # 1: [(1, 2), (4, 3)],
            1: [(1, 2)],
        },  # 0 - no drift
        #----------------------------------------------------------------------------------
        # drift_patterns_over_time=[[1]],  # drift pattern IDs over time for each drift step,
        drift_patterns_over_time=[[1], [1], [1]],
        # drift_patterns_over_time=[[1,1], [2,1]],  # drift pattern IDs over time for each drift step,
        #----------------------------------------------------------------------------------
        # Classes to be swapped in the label-swapping drift method
        # class_pairs_to_swap=[[(1, 2), (5, 7)], [(1, 2), (5, 7)]],  # Classes to be swapped in the label-swapping drift method
        # class_pairs_to_swap=[[('T-shirt/top', 'Pullover'), ('Sandal', 'Sneaker')]],  # Classes to be swapped in F_MNIST
        # class_pairs_to_swap=[[('airplane', 'automobile'), ('bird', 'cat'), ('frog', 'horse')]],  # Classes to be swapped in CIFAR-10
        # class_pairs_to_swap=[[('bicycle', 'bus'), ('camel', 'fox'), ('dolphin', 'roses'), ('clock', 'bed'), ('bridge', 'cloud'), ('rocket', 'oak'), ('snake','crab')]],  # Classes to be swapped in CIFAR-100
        #----------------------------------------------------------------------------------
        label_swap_percentage_steps=[1, 1],  # Percentages to swap per step (label-swapping)
        #----------------------------------------------------------------------------------
        current_drift_step=-1,  # Current drift step (used internally during simulation. -1 represents no drift yet)
    )

    # Define simulation parameters
    simulation_parameters = dict(
        is_server_adaptability=False,  # Evaluate the adaptability of servers/clients to the data/drift distribution
        is_evaluate_downloaded_global_model=False,  # Evaluate clients after downloading the server model before local training
        is_plot_client_data_distributions=False,  # Whether to plot the client data distributions
        client_ids_to_plot_data_distributions=[0, 1],  # Client IDs whose internal data distributions to be plotted.
        # Whether servers have test data for evaluation or the server accuracy/loss is got by averaging the client test accuracy/losses
        servers_have_test_data=False
    )

    # Learning rates used by Client.fit() across all simulation runs
    learning_rates = dict(
        default_learning_rate=0.001,
        drifted_client_learning_rate=0.001,
        non_drifted_client_learning_rate=0.0001,
    )

    # Non-IID data partitioning configuration. The default keeps the existing sorted-label non-IID behavior.
    # To use Dirichlet non-IID clients, set noniid_partitioning_strategy to DIRICHLET and use non-IID clients below.
    data_partitioning_parameters = dict(
        # noniid_partitioning_strategy=constants.DatasetPartitionDistribution.PATHOLOGICAL,
        noniid_partitioning_strategy=constants.DatasetPartitionDistribution.DIRICHLET,
        dirichlet_alpha=1.0,
        dirichlet_seed=experiment_seed,
        dirichlet_min_partition_size=1,
    )

    # FedCollab configuration parameters
    fedcollab_parameters = dict(
        # Original repo experiments: C=10.0 for label/feature shift and C=8.0 for concept shift.
        # collab_opt.py default is C=1.
        fedcollab_c=10.0,
        # Original repo/paper uses learned pairwise divergence, usually divergence='C' in the provided experiments.
        # label_distribution is the initial FairFLUID-native estimator.
        fedcollab_distance_method='discriminator',
        # Discriminator distance options, used only when fedcollab_distance_method='discriminator'.
        fedcollab_discriminator_divergence='C',
        fedcollab_discriminator_model='mlp',
        fedcollab_discriminator_rounds=100,
        fedcollab_discriminator_iters=1,
        fedcollab_discriminator_batch_size=32,
        fedcollab_discriminator_lr=0.01,
        fedcollab_discriminator_optimizer='sgd',
        fedcollab_discriminator_eval_rounds=10,
        fedcollab_discriminator_early_stop=-1,
        fedcollab_solver_iterations=100,  # Original repo discrete_solver default: max_iter=100.
        # Original repo collab_opt.py runs the solver 100 times and keeps the lowest-error solution.
        fedcollab_solver_restarts=100,
        fedcollab_solver_seed=0,  # Original repo example scripts use seed=0 / solver_seed=0.
        # Original repo solves collaboration before FL; no periodic re-clustering during training.
        fedcollab_update_frequency=None,
    )

    # Ditto configuration parameters
    ditto_parameters = dict(
        # Upstream Ditto uses lambda to control how strongly personalized models stay close to the global model:
        # smaller lambda allows more client-specific adaptation; larger lambda keeps personalization closer to global.
        ditto_lambda=0.05,
        # None means reuse the existing client fit learning-rate selection.
        ditto_learning_rate=None,
        # None means reuse the existing client local epoch count.
        ditto_personal_epochs=None,
        # Dynamic lambda follows upstream Ditto: hold out validation data and choose among candidates locally.
        #### Parameters for the IID experiments ###
        # ditto_dynamic_lambda=True,
        # # Upstream dynamic lambda candidates are [0.1, 1.0, 2.0].
        # ditto_lambda_candidates=[0.1, 1.0, 2.0],
        #### Tuned parameters for the non-IID experiments ###
        ditto_dynamic_lambda=False,
        # Upstream dynamic lambda candidates are [0.05, 0.1, 0.3].
        ditto_lambda_candidates=[0.05, 0.1, 0.3],
        # Ditto keeps an additional personalized model per client beside the client's local/upload model.
        # When enabled, write extra logs for the personalized model while client_log.pkl stays local/upload.
        ditto_eval_personalized=True,
    )

    # 000000000000000000000000000000000000000000000
    # Define drift recovery algorithm related parameters
    drift_recovery_parameters = dict(
        recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
        base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
        # Aggregation algorithm used outside the drift period
        fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
        fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
        # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
        #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
        #   - '+1' -> for the non-drift affected client group
        cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
        fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
        **fedcollab_parameters,
        **ditto_parameters,
    )

    # Create a federated network
    fed_net = FederatedNetwork(
        num_iid_client_instances=20,  # Number of IID clients in the federated network
        # num_iid_client_instances=100,  # Suggested at FLTA
        num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
        server_tree_layout=[1],
        # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
        # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
        num_training_rounds=10,  # Number of training rounds (in literature, over 50 rounds are trained.)
        dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
        drift_specs=drift_specifications,  # Drift specifications
        simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
        client_select_fraction=1,  # Fraction of clients to be selected for each round
        drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
        learning_rates=learning_rates,  # Client fit learning-rate configuration
        data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    )
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/test/saved_plots_fedavg/',
    #     log_save_path='logs/swap/test/saved_logs_fedavg/')
    # print('break')

    # #0000000000000000000000000000000000000
    # # Paper 1  - performance experiments
    # #0000000000000000000000000000000000000
    # # #00000000000000000 MNIST 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/MNIST/saved_plots_fedavg/',
    #     log_save_path='logs/swap/MNIST/saved_logs_fedavg/')

    # #00000000000000000 FedEx 00000000000000000000
    # Define drift recovery algorithm related parameters
    drift_recovery_parameters = dict(
        recovery_method=constants.RecoveryAlgorithm.FEDEX,  # Aggregation method used during the drift period
        base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
        # Aggregation algorithm used outside the drift period
        fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
        fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
        # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
        #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
        #   - '+1' -> for the non-drift affected client group
        cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
        fedex_alpha={'extractor': 0.1, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
        # EMA weight (alpha) parameter for the FedEx algorithm
        **fedcollab_parameters,
        **ditto_parameters,
        # fedex_alpha={'extractor':0.1, 'classifier':0.1, 'convergence_rate':4.61, 'delay':1},  # EMA weight (alpha) parameter for the FedEx algorithm
        # 'convergence_rate'= 1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round
    )

    # Create a federated network
    fed_net = FederatedNetwork(
        num_iid_client_instances=20,  # Number of IID clients in the federated network
        # num_iid_client_instances=100,  # Suggested at FLTA
        num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
        server_tree_layout=[1],
        # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
        # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
        num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
        dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
        drift_specs=drift_specifications,  # Drift specifications
        simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
        client_select_fraction=1,  # Fraction of clients to be selected for each round
        drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
        learning_rates=learning_rates,  # Client fit learning-rate configuration
        data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    )

    # Running the simulation
    fed_net.run_simulation(
        file_save_path='plots/swap/MNIST/saved_plots_fedex/',
        log_save_path='logs/swap/MNIST/saved_logs_fedex/')
    print('break!!!!')

    # # # # #00000000000000000 FLUID 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FLUID,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=100,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/MNIST/saved_plots_fluid/',
    #     log_save_path='logs/swap/MNIST/saved_logs_fluid/')
    # print('break!!!')
    #
    # # # # #00000000000000000 FEDCOLLAB 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDCOLLAB,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=100,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/MNIST/saved_plots_fedcollab/',
    #     log_save_path='logs/swap/MNIST/saved_logs_fedcollab/')
    #
    # # # # #00000000000000000 DITTO 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.DITTO,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=100,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/MNIST/saved_plots_ditto/',
    #     log_save_path='logs/swap/MNIST/saved_logs_ditto/')
    # print('MNIST done')

    # # # 00000000000000000000000000000000000000000000000000000000000000
    # # # # 0000000000000000000000000 F_MNIST 000000000000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.F_MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/F_MNIST/saved_plots_fedavg/',
    #     log_save_path='logs/swap/F_MNIST/saved_logs_fedavg/')
    # print("F_MNIST-fedavg-complete!!!")
    #
    # # #00000000000000000 FedEx 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDEX,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha={'extractor': 0.1, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
    #     # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    #     # 'convergence_rate'= 1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.F_MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/F_MNIST/saved_plots_fedex/',
    #     log_save_path='logs/swap/F_MNIST/saved_logs_fedex/')
    # print("F_MNIST-fedex-complete!!!")
    #
    # # # # #00000000000000000 FLUID 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FLUID,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.F_MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/F_MNIST/saved_plots_fluid/',
    #     log_save_path='logs/swap/F_MNIST/saved_logs_fluid/')
    # print("F_MNIST-fluid-complete!!!")
    #
    # # # # #00000000000000000 FEDCOLLAB 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDCOLLAB,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.F_MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/F_MNIST/saved_plots_fedcollab/',
    #     log_save_path='logs/swap/F_MNIST/saved_logs_fedcollab/')
    # print("F_MNIST-fedcollab-complete!!!")
    #
    # # # # #00000000000000000 DITTO 00000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.DITTO,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=100,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.F_MNIST,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/F_MNIST/saved_plots_ditto/',
    #     log_save_path='logs/swap/F_MNIST/saved_logs_ditto/')
    # print("F_MNIST-ditto-complete!!!")
    #
    # # 00000000000000000000000000000000000000000000000000000000000000
    # # 0000000000000000000000000 CIFAR-10 000000000000000000000000000
    #
    # # # #000000000000000000 FEDAVG 0000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=200,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_10,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-10/saved_plots_fedavg/',
    #     log_save_path='logs/swap/CIFAR-10/saved_logs_fedavg/')
    # print("Cifar-10-fedavg-complete!!!")
    #
    # # # #000000000000000000 FEDEX 0000000000000000000
    #
    # # fedex_alpha_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # # for idx, _fedex_alpha in enumerate(fedex_alpha_list):
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDEX,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha={'extractor': 0.1, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
    #     # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    #     # 'convergence_rate'= 1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=200,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_10,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-10/saved_plots_fedex/',
    #     log_save_path='logs/swap/CIFAR-10/saved_logs_fedex/')
    # print("Cifar-10-fedex-complete!!!")
    #
    # #     # Running the simulation
    # #     fed_net.run_simulation(
    # #         file_save_path='plots/swap/CIFAR-10/saved_plots_fedex/alpha_' + str(idx+1) + '/',
    # #         log_save_path='logs/swap/CIFAR-10/saved_logs_fedex/alpha_' + str(idx+1) + '/')
    #
    # # 0000000000000000 FLUID 000000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FLUID,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=200,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_10,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-10/saved_plots_fluid/',
    #     log_save_path='logs/swap/CIFAR-10/saved_logs_fluid/')
    # print("Cifar-10-fluid-complete!!!")
    # #
    # # # #000000000000000000 FEDCOLLAB 0000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDCOLLAB,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=200,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_10,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-10/saved_plots_fedcollab/',
    #     log_save_path='logs/swap/CIFAR-10/saved_logs_fedcollab/')
    # print("Cifar-10-fedcollab-complete!!!")
    #
    # # # #000000000000000000 DITTO 0000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.DITTO,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=200,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_10,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-10/saved_plots_ditto/',
    #     log_save_path='logs/swap/CIFAR-10/saved_logs_ditto/')
    # print("Cifar-10-ditto-complete!!!")

    # # # # # 00000000000000000000000000000000000000000000000000000000000000
    # # # # 0000000000000000000000000 CIFAR-100 000000000000000000000000000
    # # Define the drift specifications
    # drift_specifications = dict(
    #     # ==========================
    #     # General to all drift types
    #     # ==========================
    #     # drift_step_rounds[2], the last drift_step_round indicates the end of the drift period.
    #     is_synchronous=is_synchronous,  # If the drift is synchronous or asynchronous
    #     is_random=False,  # Whether to randomly select the clients to be affected by the drift
    #     async_drift_specs=async_drift_specs,  # Specifications for the asynchronous case
    #     is_adopt_drift=True,  # Whether the drift should be adopted or rejected
    #     # --------------------------------------------------------------------------------
    #     # Scenario A- minority split
    #     # clients_fraction=1,
    #     clients_fraction=0.3,  # Fraction of clients that are drift affected(literature also uses a list of fractions)
    #     # --------------------------------------------------------------------------------
    #     # drift_group_proportions=[[0.1, 0.9],  # Scenario B
    #     #                          [0.8, 0.2]],
    #     drift_group_proportions=[[1], [1], [1]],
    #     # drift_group_proportions=[[1]],  # Proportions drift affected client groups sizes: outer list - timesteps: inner list: group size proportions
    #     # # Scenario B- balanced split
    #     # clients_fraction=0.5,
    #     # drift_group_proportions=[[1]],
    #     # # Scenario C- majority split
    #     # clients_fraction=0.8,
    #     # drift_group_proportions=[[1]],
    #     # --------------------------------------------------------------------------------
    #     drift_mode=drift_mode,  # Drift creation method
    #     # drift_mode = constants.DriftMode.[LABEL_SWAP_ONCE, LABEL_SWAP_INCREMENTAL_STEPS, ROTATION_GRADUAL,
    #     # ROTATION_GRADUAL_INCREMENTAL, ROTATION_STEP_INCREMENTAL]
    #     # --------------------------------------------------------------------------------
    #     drift_step_rounds=[0.4, 0.6, 0.7, 1],
    #     # drift_step_rounds=[0.4, 0.6, 0.85, 1],
    #     # drift_step_rounds=[0.4, 0.6, 0.95, 1],
    #     # drift_step_rounds=[0.4, 1],
    #     # --------------------------------------------------------------------------------
    #     # Therefore, it must have at least two entries (start and end of drift).
    #     max_rotation=45,  # Maximum rotation angle for the drift created by rotations
    #     class_pairs_to_swap=[[(1, 2), (3, 4)], [(5, 7)]],  # label indices (not the class names)
    #     # ---------------------------------------------------------------------------------
    #     # MNIST, CIFAR-10: for asynchronous drift in clustering algorithms (20 pairs swapped)
    #     drift_pattern_id_map={
    #         1: [(1, 2), (3, 4), (10, 11), (20, 12), (30, 13), (40, 14), (50, 15), (60, 16), (70, 17), (80, 18),
    #             (25, 35),
    #             (45, 55), (65, 75), (85, 95), (5, 7), (50, 70), (60, 80), (90, 81), (91, 82), (92, 83)],
    #     },  # 0 - no drift
    #     # ----------------------------------------------------------------------------------
    #     # drift_patterns_over_time=[[1]],  # drift pattern IDs over time for each drift step,
    #     drift_patterns_over_time=[[1], [1], [1]],
    #     # drift_patterns_over_time=[[1,1], [2,1]],  # drift pattern IDs over time for each drift step,
    #     # ----------------------------------------------------------------------------------
    #     # Classes to be swapped in the label-swapping drift method
    #     # class_pairs_to_swap=[[(1, 2), (5, 7)], [(1, 2), (5, 7)]],  # Classes to be swapped in the label-swapping drift method
    #     # class_pairs_to_swap=[[('T-shirt/top', 'Pullover'), ('Sandal', 'Sneaker')]],  # Classes to be swapped in F_MNIST
    #     # class_pairs_to_swap=[[('airplane', 'automobile'), ('bird', 'cat'), ('frog', 'horse')]],  # Classes to be swapped in CIFAR-10
    #     # class_pairs_to_swap=[[('bicycle', 'bus'), ('camel', 'fox'), ('dolphin', 'roses'), ('clock', 'bed'), ('bridge', 'cloud'), ('rocket', 'oak'), ('snake','crab')]],  # Classes to be swapped in CIFAR-100
    #     # ----------------------------------------------------------------------------------
    #     label_swap_percentage_steps=[1, 1],  # Percentages to swap per step (label-swapping)
    #     # ----------------------------------------------------------------------------------
    #     current_drift_step=-1,  # Current drift step (used internally during simulation. -1 represents no drift yet)
    # )
    #
    # # # #000000000000000000 FedAvg 0000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=300,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_100,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-100/saved_plots_fedavg/',
    #     log_save_path='logs/swap/CIFAR-100/saved_logs_fedavg/')
    # print("Cifar-100-fedavg-complete!!!")
    #
    # # 0000000000000000000 FedEx 000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDEX,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha={'extractor': 0.1, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
    #     # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    #     # 'convergence_rate'= 1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=300,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_100,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-100/saved_plots_fedex/',
    #     log_save_path='logs/swap/CIFAR-100/saved_logs_fedex/')
    # print("Cifar-100-fedex-complete!!!")
    #
    # # 00000000000000000000 FLUID 00000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FLUID,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=300,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_100,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-100/saved_plots_fluid/',
    #     log_save_path='logs/swap/CIFAR-100/saved_logs_fluid/')
    # print("Cifar-100-fluid-complete!!!")
    # #
    # # 00000000000000000000 FedCollab 00000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDCOLLAB,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=300,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_100,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-100/saved_plots_fedcollab/',
    #     log_save_path='logs/swap/CIFAR-100/saved_logs_fedcollab/')
    # print("Cifar-100-fedcollab-complete!!!")
    #
    # # 00000000000000000000 DITTO 00000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.DITTO,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=20,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=100,  # Suggested at FLTA
    #     num_noniid_client_instances=0,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=300,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.CIFAR_100,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    # )
    #
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path='plots/swap/CIFAR-100/saved_plots_ditto/',
    #     log_save_path='logs/swap/CIFAR-100/saved_logs_ditto/')
    # print("Cifar-100-ditto-complete!!!")

    # # # # 00000000000000000000000000000000000000000000000000000000000000
    # # # # 0000000000000000000000000 Tiny-ImageNet 000000000000000000000000000
    # # # Define the drift specifications
    # drift_specifications = dict(
    #     # ==========================
    #     # General to all drift types
    #     # ==========================
    #     # drift_step_rounds[2], the last drift_step_round indicates the end of the drift period.
    #     is_synchronous=is_synchronous,  # If the drift is synchronous or asynchronous
    #     is_random=False,  # Whether to randomly select the clients to be affected by the drift
    #     async_drift_specs=async_drift_specs,  # Specifications for the asynchronous case
    #     is_adopt_drift=True,  # Whether the drift should be adopted or rejected
    #     # --------------------------------------------------------------------------------
    #     # Scenario A- minority split
    #     # clients_fraction=1,
    #     clients_fraction=0.3,  # Fraction of clients that are drift affected(literature also uses a list of fractions)
    #     # --------------------------------------------------------------------------------
    #     # drift_group_proportions=[[0.1, 0.9],  # Scenario B
    #     #                          [0.8, 0.2]],
    #     drift_group_proportions=[[1], [1], [1]],
    #     # drift_group_proportions=[[1]],  # Proportions drift affected client groups sizes: outer list - timesteps: inner list: group size proportions
    #     # # Scenario B- balanced split
    #     # clients_fraction=0.5,
    #     # drift_group_proportions=[[1]],
    #     # # Scenario C- majority split
    #     # clients_fraction=0.8,
    #     # drift_group_proportions=[[1]],
    #     # --------------------------------------------------------------------------------
    #     drift_mode=drift_mode,  # Drift creation method
    #     # drift_mode = constants.DriftMode.[LABEL_SWAP_ONCE, LABEL_SWAP_INCREMENTAL_STEPS, ROTATION_GRADUAL,
    #     # ROTATION_GRADUAL_INCREMENTAL, ROTATION_STEP_INCREMENTAL]
    #     # --------------------------------------------------------------------------------
    #     drift_step_rounds=[0.4, 0.6, 0.7, 1],
    #     # drift_step_rounds=[0.4, 0.6, 0.85, 1],
    #     # drift_step_rounds=[0.4, 0.6, 0.95, 1],
    #     # drift_step_rounds=[0.4, 1],
    #     # --------------------------------------------------------------------------------
    #     # Therefore, it must have at least two entries (start and end of drift).
    #     max_rotation=45,  # Maximum rotation angle for the drift created by rotations
    #     class_pairs_to_swap=[[(1, 2), (3, 4)], [(5, 7)]],  # label indices (not the class names)
    #     # ---------------------------------------------------------------------------------
    #     # MNIST, CIFAR-10: for asynchronous drift in clustering algorithms (50 pairs swapped)
    #     drift_pattern_id_map={
    #         1: [(1, 2), (3, 4), (10, 11), (20, 12), (30, 13), (40, 14), (101, 102), (103, 104), (110, 111), (120, 112),
    #             (130, 113), (140, 114), (150, 115), (160, 116), (170, 117), (180, 118), (25, 35), (45, 55), (65, 75),
    #             (85, 95),
    #             (48, 49), (51, 52), (53, 54), (56, 57), (58, 59),
    #             (61, 62), (63, 64), (66, 67), (68, 69), (71, 72),
    #             (73, 74), (76, 77), (78, 79), (81, 82), (83, 84),
    #             (86, 87), (88, 89), (91, 92), (93, 94), (96, 97),
    #             (161, 162), (163, 164), (165, 166), (167, 168), (169, 171),
    #             (172, 173), (174, 175), (176, 177), (178, 179), (181, 182)],
    #     },  # 0 - no drift
    #     # ----------------------------------------------------------------------------------
    #     # drift_patterns_over_time=[[1]],  # drift pattern IDs over time for each drift step,
    #     drift_patterns_over_time=[[1], [1], [1]],
    #     # drift_patterns_over_time=[[1,1], [2,1]],  # drift pattern IDs over time for each drift step,
    #     # ----------------------------------------------------------------------------------
    #     # Classes to be swapped in the label-swapping drift method
    #     # class_pairs_to_swap=[[(1, 2), (5, 7)], [(1, 2), (5, 7)]],  # Classes to be swapped in the label-swapping drift method
    #     # class_pairs_to_swap=[[('T-shirt/top', 'Pullover'), ('Sandal', 'Sneaker')]],  # Classes to be swapped in F_MNIST
    #     # class_pairs_to_swap=[[('airplane', 'automobile'), ('bird', 'cat'), ('frog', 'horse')]],  # Classes to be swapped in CIFAR-10
    #     # class_pairs_to_swap=[[('bicycle', 'bus'), ('camel', 'fox'), ('dolphin', 'roses'), ('clock', 'bed'), ('bridge', 'cloud'), ('rocket', 'oak'), ('snake','crab')]],  # Classes to be swapped in CIFAR-100
    #     # ----------------------------------------------------------------------------------
    #     label_swap_percentage_steps=[1, 1],  # Percentages to swap per step (label-swapping)
    #     # ----------------------------------------------------------------------------------
    #     current_drift_step=-1,  # Current drift step (used internally during simulation. -1 represents no drift yet)
    # )
    #
    # # #0000000000000000000000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDAVG,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=0,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=0,  # Suggested at FLTA
    #     num_noniid_client_instances=20,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=600,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.TINY_IMAGENET_200,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # # Running the simulation
    # # fed_net.run_simulation(
    # #     file_save_path='plots/swap/Tiny/saved_plots_fedavg/',
    # #     log_save_path='logs/swap/Tiny/saved_logs_fedavg/')
    # # print("Tiny-fedavg-complete!!!")
    #
    # # 00000000000000000000000000000000000000000000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FEDEX,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.1,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha={'extractor': 0.1, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
    #     # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    #     # 'convergence_rate'= 1.53 achieves convergence in 3 rounds, 2.3 in 2 rounds, 4.61 in 1 round
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=0,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=0,  # Suggested at FLTA
    #     num_noniid_client_instances=20,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=600,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.TINY_IMAGENET_200,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # # Running the simulation
    # # fed_net.run_simulation(
    # #     file_save_path='plots/swap/Tiny/saved_plots_fedex/',
    # #     log_save_path='logs/swap/Tiny/saved_logs_fedex/')
    # # print("Tiny-fedex-complete!!!")
    #
    # # 0000000000000000000000000000000000000
    # # Define drift recovery algorithm related parameters
    # drift_recovery_parameters = dict(
    #     recovery_method=constants.RecoveryAlgorithm.FLUID,  # Aggregation method used during the drift period
    #     base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
    #     # Aggregation algorithm used outside the drift period
    #     fedau_alpha=0.9,  # EMA weight (alpha) parameter for the FedAU algorithm
    #     fedrc_cluster_count=3,  # Number of clusters (K) for the FedRC algorithm
    #     # Number of clusters (K) for the Oracle (multi-global-model-based) algorithm
    #     #   - drift_specifications['drift_group_proportions'][0] -> number of drift affected client groups
    #     #   - '+1' -> for the non-drift affected client group
    #     cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
    #     fedex_alpha=0.9,  # EMA weight (alpha) parameter for the FedEx algorithm
    #     **fedcollab_parameters,
    #     **ditto_parameters,
    # )
    #
    # # Create a federated network
    # fed_net = FederatedNetwork(
    #     num_iid_client_instances=0,  # Number of IID clients in the federated network
    #     # num_iid_client_instances=0,  # Suggested at FLTA
    #     num_noniid_client_instances=20,  # Number of non-IID clients in the federated network
    #     server_tree_layout=[1],
    #     # Number of servers at each level of the server tree of depth n = [n, n-1,..., 1]
    #     # num_training_rounds=100,  # In literature, over 50 rounds are trained. FLUID trains 100 rounds
    #     num_training_rounds=600,  # Number of training rounds (in literature, over 50 rounds are trained.)
    #     dataset_name=constants.DatasetNames.TINY_IMAGENET_200,  # Name of the dataset
    #     drift_specs=drift_specifications,  # Drift specifications
    #     simulation_parameters=simulation_parameters,  # Parameters specifying the simulation scenarios
    #     client_select_fraction=1,  # Fraction of clients to be selected for each round
    #     drift_recovery_parameters=drift_recovery_parameters,  # Drift recovery algorithm related parameters
    #     learning_rates=learning_rates,  # Client fit learning-rate configuration
    #     data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    # )
    #
    # # # Running the simulation
    # # fed_net.run_simulation(
    # #     file_save_path='plots/swap/Tiny/saved_plots_fluid/',
    # #     log_save_path='logs/swap/Tiny/saved_logs_fluid/')
    # # print("Tiny-fluid-complete!!!")






if __name__ == "__main__":
    main()
