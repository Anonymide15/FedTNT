"""
This is the main entry point for the simulation. You can run this script

Author: Anonymous
Date: 02-04-2025
Version: 2.0
"""
import constants
from federated_network.network import FederatedNetwork

import os
import copy
import argparse
import random
import pickle
import numpy as np
import torch
from log_utils.analysis_functions import score_mnist_sensitivity, write_mnist_sensitivity_summary, compare_mnist_reference_runs
from log_utils.logging import write_structured_log, write_experiment_readme
from utils import configure_storage_roots, data_path, expand_path, logs_path, plots_path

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
    parser = argparse.ArgumentParser(description='FedTNT experiments')
    parser.add_argument('--logs-root', default=None,
                        help='Log root; overrides FEDTNT_LOG_ROOT (default: ~/FedTNT/logs).')
    parser.add_argument('--plots-root', default=None,
                        help='Plot root; overrides FEDTNT_PLOT_ROOT (default: ~/FedTNT/plots).')
    parser.add_argument('--data-root', default=None,
                        help='Dataset root; overrides FEDTNT_DATA_ROOT (default: ~/FedTNT/datasets).')
    # Historical reruns are optional and require saved experiment configurations.
    parser.add_argument('--scenario-a-review', action='store_true', help='Rerun a scenario using historical backup logs.')
    parser.add_argument('--fedex-ablation', action='store_true', help='Run the MNIST FedEx component ablation.')
    parser.add_argument('--review-scenario', choices=['a', 'b', 'c', 'd'], default='a')
    parser.add_argument('--review-assignment', choices=['a', 'b'])
    parser.add_argument('--review-dataset', choices=['MNIST', 'F_MNIST', 'CIFAR-10'])
    parser.add_argument('--review-method', choices=['fedex', 'fluid'])
    parser.add_argument('--review-seed', type=int, default=42)
    parser.add_argument('--mnist-sensitivity', action='store_true',
                        help='Run the 14-point MNIST sensitivity sweep instead of the component ablation.')
    parser.add_argument('--fluid-post-drift-check', action='store_true',
                        help='Run MNIST FLUID with the final onset and RRT transition at round 70.')
    parser.add_argument('--mnist-review-pilot', choices=['extractor', 'schedule', 'parameter'],
                        help='Run one matched MNIST extractor or delay/gamma pilot point.')
    parser.add_argument('--pilot-extractor-weight', type=float, default=0.0,
                        help='Fraction of the local extractor retained in an extractor pilot.')
    parser.add_argument('--pilot-delay', type=int, default=1,
                        help='Activation delay for a schedule pilot.')
    parser.add_argument('--pilot-gamma', type=float, default=4.61,
                        help='Convergence rate for a schedule pilot.')
    parser.add_argument('--pilot-alpha', type=float, default=0.1,
                        help='Unlearning classifier mixing coefficient for a parameter pilot.')
    parser.add_argument('--pilot-delta-zero', type=float, default=0.99,
                        help='Initial schedule offset for a parameter pilot.')
    parser.add_argument('--pilot-seed', type=int, default=7,
                        help='Training seed for a matched reviewer pilot.')
    parser.add_argument('--pilot-dataset', choices=['MNIST', 'F_MNIST', 'CIFAR-10'], default='MNIST',
                        help='Dataset for a matched reviewer pilot.')
    parser.add_argument('--pilot-run-root', default=None,
                        help='Output root for matched reviewer pilot points.')
    parser.add_argument('--sensitivity-seeds', nargs='+', type=int, default=[7],
                        help='Tuning seeds; default 7 is separate from the ablation/evaluation seed 42.')
    parser.add_argument('--sensitivity-point', type=int, default=None,
                        help='Run only one sensitivity point (0 through 13).')
    parser.add_argument('--sensitivity-alpha-target', choices=['auxiliary', 'extractor'], default='auxiliary',
                        help='Coefficient varied by alpha; the other coefficient stays at 0.1.')
    parser.add_argument('--evaluation-stage', choices=['downloaded', 'post-local'], default=None,
                        help='Override log evaluation timing; post-local matches the Table 1 protocol.')
    parser.add_argument('--sensitivity-reference-check', action='store_true',
                        help='Verify sensitivity point 0 using the ablation data and seed; not a tuning run.')
    args = parser.parse_args()
    configure_storage_roots(logs=args.logs_root, plots=args.plots_root, datasets=args.data_root)
    constants.Paths.DATASET = data_path('')
    constants.Paths.LOG_SAVE_PATH = logs_path('saved_logs/')
    constants.Paths.PLOT_SAVE_PATH = plots_path('saved_plots/')
    args.pilot_run_root = (expand_path(args.pilot_run_root) if args.pilot_run_root
                           else logs_path('swap/MNIST/saved_logs_fedex/reviewer_pilots/'))
    if args.fluid_post_drift_check and args.mnist_sensitivity:
        parser.error('--fluid-post-drift-check cannot be combined with --mnist-sensitivity.')
    if args.sensitivity_reference_check and (not args.mnist_sensitivity or
            args.sensitivity_alpha_target != 'auxiliary' or args.sensitivity_point not in [None, 0]):
        parser.error('--sensitivity-reference-check requires --mnist-sensitivity, auxiliary alpha, and point 0.')
    seed = 42
    experiment_seed = seed_everything(seed)

    # Run the optional component ablation only when explicitly requested.
    fedex_ablation_arms = (
        constants.FedExAblation.FULL,
        constants.FedExAblation.NO_AUXILIARY,
        constants.FedExAblation.LOCAL_HEAD,
        constants.FedExAblation.UNLEARNING_ONLY,
    ) if args.fedex_ablation else ()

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
        is_evaluate_downloaded_global_model=True,  # Evaluate clients after downloading the server model before local training
        is_plot_client_data_distributions=False,  # Whether to plot the client data distributions
        client_ids_to_plot_data_distributions=[0, 1],  # Client IDs whose internal data distributions to be plotted.
        # Whether servers have test data for evaluation or the server accuracy/loss is got by averaging the client test accuracy/losses
        servers_have_test_data=False
    )

    # Learning rates used by Client.fit() across all simulation runs
    learning_rates = dict(
        # Keep the existing drifted/non-drifted behavior unless drifted_only is explicitly selected.
        learning_rate_mode='drifted-non-drifted',  # Options: 'drifted_only', 'drifted-non-drifted'
        # Used by the opt-in drifted_only mode; proportions should sum to 1.0.
        client_learning_rate_groups=[
            {'fraction': 0.5, 'learning_rate': 0.0001},
            {'fraction': 0.5, 'learning_rate': 0.0001},
        ],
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
        # label_distribution is the initial FedTNT-native estimator.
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

    # One shared manuscript reference for full FedTNT and sensitivity point zero.
    reference = dict(alpha=0.1, delta_0=0.99, gamma=4.61, delay=1)
    reference_extractor_weight = 0.0
    if args.evaluation_stage is not None:
        simulation_parameters['is_server_adaptability'] = False
        simulation_parameters['is_evaluate_downloaded_global_model'] = args.evaluation_stage == 'downloaded'
    shared_configuration = dict(
        dataset_name=constants.DatasetNames.MNIST, num_iid_client_instances=20,
        num_noniid_client_instances=0, server_tree_layout=[1], num_training_rounds=100,
        client_select_fraction=1, minibatch_size=128, num_local_epochs=3,
        drift_specs=copy.deepcopy(drift_specifications),
        simulation_parameters=copy.deepcopy(simulation_parameters),
        learning_rates=copy.deepcopy(learning_rates),
        data_partitioning_parameters=copy.deepcopy(data_partitioning_parameters),
    )

    if args.scenario_a_review:
        if not all([args.review_assignment, args.review_dataset, args.review_method]):
            parser.error('Scenario A requires --review-assignment, --review-dataset and --review-method.')
        paper_logs = logs_path()
        if args.review_scenario != 'a' and (args.review_dataset != 'MNIST' or args.review_seed != 42):
            parser.error('Scenario B-D review runs use the existing seed-42 MNIST configuration.')
        if args.review_scenario in ['c', 'd'] and args.review_assignment != 'a':
            parser.error('Scenarios C and D use the Scenario A-(a) learning-rate assignment.')
        scenario_folder = ('scenario_' + args.review_scenario + '_' + args.review_assignment
                           if args.review_scenario in ['a', 'b'] else 'scenario_' + args.review_scenario)
        parent = os.path.join(paper_logs, scenario_folder)
        if args.review_scenario == 'c':
            parent = os.path.join(parent, '30_percent_drifted')
        parent = os.path.join(parent, f'swap_seed{args.review_seed}_pre_agg', args.review_dataset)
        backup = os.path.join(parent, 'backup', 'saved_logs_' + args.review_method)
        run_path = os.path.join(parent, 'saved_logs_' + args.review_method) + '/'
        if not os.path.isfile(os.path.join(backup, 'client_log.pkl')) or not os.path.isdir(run_path):
            raise FileNotFoundError('Expected existing output and matching backup: ' + parent)
        with open(os.path.join(backup, 'strategy_config_log.pkl'), 'rb') as source:
            previous = pickle.load(source)
        recovery = copy.deepcopy(previous['drift_recovery_parameters'])
        recovery['experiment_seed'] = args.review_seed
        drift = copy.deepcopy(drift_specifications)
        if args.review_scenario == 'b':
            drift['clients_fraction'] = 0.7
        if args.review_method == 'fluid':
            drift['drift_step_rounds'] = [0.4, 0.6, 0.7]
            recovery['fluid_final_onset_at_end'] = True
        else:
            recovery['fedex_alpha'] = dict(extractor=reference_extractor_weight, classifier=reference['delta_0'],
                                           convergence_rate=reference['gamma'], delay=reference['delay'])
        rates = copy.deepcopy(learning_rates)
        if args.review_assignment == 'b':
            rates.update(drifted_client_learning_rate=0.0001, non_drifted_client_learning_rate=0.001)
        partition = dict(data_partitioning_parameters, dirichlet_seed=args.review_seed)
        dataset_names = {'MNIST': constants.DatasetNames.MNIST, 'F_MNIST': constants.DatasetNames.F_MNIST,
                         'CIFAR-10': constants.DatasetNames.CIFAR_10}
        config = dict(copy.deepcopy(shared_configuration), dataset_name=dataset_names[args.review_dataset],
                      num_iid_client_instances=previous['num_iid_client_instances'],
                      num_noniid_client_instances=previous['num_noniid_client_instances'],
                      num_training_rounds=200 if args.review_dataset == 'CIFAR-10' else 100,
                      drift_specs=drift, drift_recovery_parameters=recovery, learning_rates=rates,
                      learning_rate_seed=args.review_seed, data_partitioning_parameters=partition,
                      simulation_parameters=dict(simulation_parameters, is_server_adaptability=False,
                                                 is_evaluate_downloaded_global_model=False))
        details = dict(design=f'Scenario {args.review_scenario.upper()} review rerun; post-local evaluation; all clients participate.',
                       seed=args.review_seed, historical_backup=backup,
                       caveat='Matching a seed does not guarantee identical historical random-number state or client partitions.',
                       fluid_transition='Final onset and rapid retraining at round 70, or 140 for CIFAR-10.',
                       learning_rates=rates)
        seed_everything(args.review_seed)
        write_experiment_readme(run_path, config, details, 'running')
        try:
            fed_net = FederatedNetwork(**copy.deepcopy(config))
            fed_net.run_simulation(file_save_path=False, log_save_path=run_path)
        except BaseException:
            write_experiment_readme(run_path, config, details, 'failed')
            raise
        write_experiment_readme(run_path, config, details, 'completed')
        return

    if args.mnist_review_pilot:
        if args.mnist_sensitivity or args.fluid_post_drift_check:
            parser.error('--mnist-review-pilot cannot be combined with other experiment handles.')
        if not 0 <= args.pilot_extractor_weight <= 1:
            parser.error('--pilot-extractor-weight must be between 0 and 1.')
        if args.pilot_delay not in [1, 2, 3] or args.pilot_gamma not in [1.53, 4.61]:
            parser.error('Review schedule pilots require delay 1, 2 or 3 and gamma 1.53 or 4.61.')
        if args.mnist_review_pilot == 'schedule' and args.pilot_extractor_weight != reference_extractor_weight:
            parser.error('Schedule pilots require the reference extractor weight 0.0.')
        if args.mnist_review_pilot == 'parameter':
            if not (0 <= args.pilot_alpha <= 1 and 0 <= args.pilot_delta_zero <= 1):
                parser.error('Pilot alpha and initial offset must be between 0 and 1.')
            if args.pilot_extractor_weight != reference_extractor_weight:
                parser.error('Parameter pilots require the reference extractor weight 0.0.')

        pilot_seed = seed_everything(args.pilot_seed)
        pilot_simulation = dict(simulation_parameters, is_server_adaptability=False,
                                is_evaluate_downloaded_global_model=False)
        pilot_partition = dict(data_partitioning_parameters, validation_fraction=0.1, validation_seed=2026)
        pilot_recovery = dict(
            recovery_method=constants.RecoveryAlgorithm.FEDEX,
            base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
            fedau_alpha=args.pilot_alpha if args.mnist_review_pilot == 'parameter' else reference['alpha'],
            fedrc_cluster_count=3, cluster_count=2,
            fedex_alpha=dict(extractor=args.pilot_extractor_weight,
                             classifier=args.pilot_delta_zero if args.mnist_review_pilot == 'parameter' else reference['delta_0'],
                             convergence_rate=args.pilot_gamma, delay=args.pilot_delay),
            experiment_seed=pilot_seed,
        )
        pilot_dataset = {'MNIST': constants.DatasetNames.MNIST, 'F_MNIST': constants.DatasetNames.F_MNIST,
                         'CIFAR-10': constants.DatasetNames.CIFAR_10}[args.pilot_dataset]
        pilot_rounds = 200 if args.pilot_dataset == 'CIFAR-10' else 100
        first_drift = 80 if pilot_rounds == 200 else 40
        pilot_config = dict(copy.deepcopy(shared_configuration), dataset_name=pilot_dataset,
                            num_training_rounds=pilot_rounds,
                            simulation_parameters=pilot_simulation,
                            data_partitioning_parameters=pilot_partition, drift_recovery_parameters=pilot_recovery,
                            learning_rate_seed=pilot_seed)
        if args.mnist_review_pilot == 'extractor':
            point_name = f'extractor_{args.pilot_extractor_weight:g}'
        elif args.mnist_review_pilot == 'parameter':
            point_name = f'alpha_{args.pilot_alpha:g}_delta0_{args.pilot_delta_zero:g}'
        else:
            point_name = f'delay_{args.pilot_delay}_gamma_{args.pilot_gamma:g}'
        run_path = os.path.join(args.pilot_run_root, args.mnist_review_pilot, point_name, f'seed_{pilot_seed}') + '/'
        if os.path.exists(os.path.join(run_path, 'run_manifest.json')):
            raise FileExistsError('Refusing to overwrite an existing pilot: ' + run_path)
        details = dict(design=f'Single-seed matched {args.pilot_dataset} reviewer pilot; continuous exponential FedTNT schedule.',
                       point=point_name, seed=pilot_seed, tuning_split_seed=2026,
                       data=('45,000 training and 5,000 validation images' if pilot_rounds == 200 else
                             '54,000 training and 6,000 validation images') + '; standard test set unused.',
                       evaluation_stage='post-local', drift_onsets=[int(pilot_rounds * f) for f in [0.4, 0.6, 0.7]],
                       selection=f'Highest mean client validation accuracy over rounds {first_drift} through {pilot_rounds - 1}.',
                       limitation='Single tuning seed; results do not establish final test performance.')
        write_experiment_readme(run_path, pilot_config, details, 'running')
        fed_net = FederatedNetwork(**copy.deepcopy(pilot_config))
        fed_net.run_simulation(file_save_path=False, log_save_path=run_path)
        write_experiment_readme(run_path, pilot_config, details, 'completed')
        score = score_mnist_sensitivity(run_path, pilot_rounds, first_drift)
        write_structured_log(dict(point=point_name, validation_accuracy=score, seed=pilot_seed),
                             run_path + 'pilot_score')
        print(f'Completed {point_name}: validation accuracy {score:.8f}', flush=True)
        return

    if args.fluid_post_drift_check:
        # Apply the final onset at the end of the drift window, then use RRT through round 99.
        total_rounds = 100
        fluid_drift_specs = copy.deepcopy(drift_specifications)
        fluid_drift_specs['drift_step_rounds'] = [round_index / total_rounds for round_index in [40, 60, 70]]
        fluid_simulation_parameters = copy.deepcopy(simulation_parameters)
        fluid_simulation_parameters['is_server_adaptability'] = False
        fluid_simulation_parameters['is_evaluate_downloaded_global_model'] = False
        fluid_recovery = dict(
            recovery_method=constants.RecoveryAlgorithm.FLUID,
            base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
            fedau_alpha=reference['alpha'], fedrc_cluster_count=3,
            cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
            fedex_alpha=dict(extractor=reference_extractor_weight, classifier=reference['delta_0'],
                             convergence_rate=reference['gamma'], delay=reference['delay']),
            experiment_seed=experiment_seed, fluid_final_onset_at_end=True,
        )
        fluid_configuration = dict(
            copy.deepcopy(shared_configuration), num_training_rounds=total_rounds,
            drift_specs=fluid_drift_specs, simulation_parameters=fluid_simulation_parameters,
            drift_recovery_parameters=fluid_recovery, learning_rate_seed=experiment_seed,
        )
        fluid_log_path = logs_path('swap/MNIST/saved_logs_fluid/final_onset_end_seed42/')
        fluid_plot_path = plots_path('swap/MNIST/saved_plots_fluid/final_onset_end_seed42/')
        fluid_details = dict(
            design='MNIST FLUID: drift onsets 40, 60, 70; final onset and RRT transition at round 70; train through round 99.',
            seed=experiment_seed, evaluation_stage='post-local',
            data='60,000 MNIST training samples / 10,000 test samples',
            limitation='The final onset swaps to the previously drifted mapping; unlike the FLUID paper it does not restore original labels. RRT uses its separate manual update rule.',
            nta_reference='NTA is not computed by this diagnostic.',
        )
        write_experiment_readme(fluid_log_path, fluid_configuration, fluid_details, 'running')
        fed_net = FederatedNetwork(**fluid_configuration)
        fed_net.run_simulation(file_save_path=fluid_plot_path, log_save_path=fluid_log_path)
        write_experiment_readme(fluid_log_path, fluid_configuration, fluid_details, 'completed')
        return

    # Compact sensitivity sweep: vary one parameter at a time around the reference.
    # This covers the stated values without claiming all 162 Cartesian combinations.
    if args.mnist_sensitivity:
        sensitivity_ranges = dict(
            alpha=[value / 10 for value in range(1, 10)],
            delta_0=[0.1, 0.99], gamma=[1.53, 2.3, 4.61], delay=[0, 1, 2],
        )
        points = [reference.copy()]
        for parameter, values in sensitivity_ranges.items():
            for value in values:
                point = dict(reference, **{parameter: value})
                if point not in points:
                    points.append(point)
        if args.sensitivity_point is not None and not 0 <= args.sensitivity_point < len(points):
            parser.error('--sensitivity-point must be between 0 and 13.')
        if len(set(args.sensitivity_seeds)) != len(args.sensitivity_seeds):
            parser.error('--sensitivity-seeds must be unique.')
        if drift_specifications['drift_step_rounds'] != [0.4, 0.6, 0.7, 1]:
            parser.error('MNIST sensitivity requires drift at rounds 40, 60, and 70.')

        output_path = (logs_path('swap/MNIST/saved_logs_fedex/sensitivity/')
                       + args.sensitivity_alpha_target + '/')
        tuning_partitioning = dict(data_partitioning_parameters,
                                   validation_fraction=0.1, validation_seed=2026)
        if args.sensitivity_reference_check:
            output_path += 'reference_check/'
            tuning_partitioning = copy.deepcopy(data_partitioning_parameters)
            args.sensitivity_point = 0
            args.sensitivity_seeds = [experiment_seed]
        sensitivity_details = dict(
            design='Reference equivalence check only' if args.sensitivity_reference_check else 'One parameter at a time; 14 distinct configurations, not all Cartesian combinations.',
            manuscript_reference=reference, ranges=sensitivity_ranges, points=points,
            requested_point=args.sensitivity_point, seeds=args.sensitivity_seeds,
            alpha_target=args.sensitivity_alpha_target,
            evaluation_stage='downloaded' if simulation_parameters['is_evaluate_downloaded_global_model'] else 'post-local',
            data='60,000 MNIST training / 10,000 test, matching ablation' if args.sensitivity_reference_check else '54,000 MNIST training / 6,000 held-out validation; split seed 2026',
            selection='No tuning or selection; compare with ablation/full' if args.sensitivity_reference_check else 'Maximize mean macro client validation accuracy over rounds 40..99, then average over seeds; ties favor lowest point index.',
            nta_reference='NTA is calculated separately; record its exact counterfactual input and matching rule.',
        )
        sensitivity_configuration = dict(shared_configuration, data_partitioning_parameters=tuning_partitioning)
        write_experiment_readme(output_path, sensitivity_configuration, sensitivity_details, 'running')
        write_structured_log(dict(
            design=sensitivity_details['design'],
            ranges=sensitivity_ranges, points=points, seeds=args.sensitivity_seeds,
            requested_point=args.sensitivity_point,
            tuning_data=sensitivity_details['data'],
            validation_split_seed=None if args.sensitivity_reference_check else 2026,
            standard_mnist_test_set_used=args.sensitivity_reference_check,
            reference_equivalence_check=args.sensitivity_reference_check,
            final_evaluation='Run separately on the standard MNIST test set with independent seeds (e.g. 42).',
            alpha_target=args.sensitivity_alpha_target,
            alpha_mapping='fedau_alpha' if args.sensitivity_alpha_target == 'auxiliary' else "fedex_alpha['extractor']",
            extractor_weight_if_not_varied=reference_extractor_weight,
            auxiliary_weight_if_not_varied=reference['alpha'],
            selection_criterion=sensitivity_details['selection'],
            tie_break='Lowest point index; reference is point 0.',
            schedule='Exponential personalization schedule evaluated each round from the most recent drift onset.',
            limitation='Single-seed tuning results do not establish final test performance.',
            uncertainty='A single tuning seed does not measure variability across seeds.',
        ), output_path + 'sensitivity_plan')
        rows = []
        for point_index, point in enumerate(points):
            if args.sensitivity_point is not None and point_index != args.sensitivity_point:
                continue
            for tuning_seed in args.sensitivity_seeds:
                seed_everything(tuning_seed)
                recovery = dict(
                    recovery_method=constants.RecoveryAlgorithm.FEDEX,
                    base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
                    fedau_alpha=point['alpha'] if args.sensitivity_alpha_target == 'auxiliary' else reference['alpha'],
                    fedrc_cluster_count=3,
                    cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
                    fedex_alpha=dict(
                        extractor=point['alpha'] if args.sensitivity_alpha_target == 'extractor' else reference_extractor_weight,
                        classifier=point['delta_0'], convergence_rate=point['gamma'], delay=point['delay']),
                    sensitivity_point=point, experiment_seed=tuning_seed,
                    sensitivity_alpha_target=args.sensitivity_alpha_target,
                )
                run_path = (output_path + f'point_{point_index:02d}/seed_{tuning_seed}/')
                print(f'MNIST sensitivity point {point_index}/13, seed {tuning_seed}: {point}')
                run_configuration = dict(
                    copy.deepcopy(sensitivity_configuration), drift_recovery_parameters=recovery,
                    learning_rate_seed=tuning_seed,
                )
                run_details = dict(sensitivity_details, point_index=point_index, point=point, seed=tuning_seed)
                write_experiment_readme(run_path, run_configuration, run_details, 'running')
                fed_net = FederatedNetwork(**copy.deepcopy(run_configuration))
                fed_net.run_simulation(file_save_path=False, log_save_path=run_path)
                write_experiment_readme(run_path, run_configuration, run_details, 'completed')
                if args.sensitivity_reference_check:
                    comparison = compare_mnist_reference_runs(
                        run_path, logs_path('swap/MNIST/saved_logs_fedex/ablation/full/'))
                    write_structured_log(comparison, output_path + 'reference_comparison')
                    print('Reference comparison: ' + str(comparison))
                    del fed_net
                    continue
                rows.append(dict(point_index=point_index, **point, seed=tuning_seed,
                                 validation_accuracy=score_mnist_sensitivity(run_path)))
                write_mnist_sensitivity_summary(rows, output_path)
                del fed_net
        write_experiment_readme(output_path, sensitivity_configuration, sensitivity_details, 'completed')
        print('Sensitivity logs and summary tables: ' + output_path)
        return

    # Controlled MNIST ablation. Keep 100 rounds and drift at 40, 60, and 70:
    # FedEx's existing head-personalization windows are tied to those rounds.
    if fedex_ablation_arms:
        valid_arms = {
            constants.FedExAblation.FULL,
            constants.FedExAblation.NO_AUXILIARY,
            constants.FedExAblation.LOCAL_HEAD,
            constants.FedExAblation.UNLEARNING_ONLY,
        }
        if any(arm not in valid_arms for arm in fedex_ablation_arms):
            raise ValueError('Unsupported FedEx ablation arm.')
        if drift_specifications['drift_step_rounds'] != [0.4, 0.6, 0.7, 1]:
            raise ValueError('MNIST ablation requires drift_step_rounds=[0.4, 0.6, 0.7, 1].')

        ablation_path = logs_path('swap/MNIST/saved_logs_fedex/ablation/')
        ablation_details = dict(
            arms=list(fedex_ablation_arms), seed=experiment_seed, manuscript_reference=reference,
            data='60,000 MNIST training samples / 10,000 test samples',
            evaluation_stage='downloaded' if simulation_parameters['is_evaluate_downloaded_global_model'] else 'post-local',
            matching='Auxiliary training retained in all arms to preserve random-number consumption. Point 0 reference-check uses the same full-arm training configuration.',
            nta_reference='NTA calculated separately; specify exact reference file, client/round alignment and clipping rule.',
        )
        write_experiment_readme(ablation_path, shared_configuration, ablation_details, 'running')
        for arm in fedex_ablation_arms:
            seed_everything(experiment_seed)
            fedex_alpha = {
                'extractor': reference_extractor_weight, 'classifier': reference['delta_0'],
                'convergence_rate': reference['gamma'], 'delay': reference['delay'],
            }
            if arm == constants.FedExAblation.LOCAL_HEAD:
                fedex_alpha['classifier_local_weight'] = 1.0
            elif arm == constants.FedExAblation.UNLEARNING_ONLY:
                fedex_alpha['classifier_local_weight'] = 0.0

            # Retain auxiliary training in every arm to match random-number consumption.
            # alpha=1 removes its contribution from the aggregated classifier.
            auxiliary_disabled = arm in (
                constants.FedExAblation.NO_AUXILIARY, constants.FedExAblation.LOCAL_HEAD,
            )
            ablation_recovery_parameters = dict(
                recovery_method=constants.RecoveryAlgorithm.FEDEX,
                base_aggregation_method=constants.RecoveryAlgorithm.FEDAVG,
                fedau_alpha=1.0 if auxiliary_disabled else reference['alpha'],
                fedrc_cluster_count=3,
                cluster_count=len(drift_specifications['drift_group_proportions'][0]) + 1,
                fedex_alpha=fedex_alpha,
                fedex_ablation_arm=arm,
                experiment_seed=experiment_seed,
            )
            run_configuration = dict(
                copy.deepcopy(shared_configuration),
                drift_recovery_parameters=ablation_recovery_parameters,
                learning_rate_seed=experiment_seed,
            )
            run_path = ablation_path + arm + '/'
            run_details = dict(ablation_details, arm=arm)
            write_experiment_readme(run_path, run_configuration, run_details, 'running')
            fed_net = FederatedNetwork(**copy.deepcopy(run_configuration))
            # False disables plot saving; the usual log files and schema are preserved.
            fed_net.run_simulation(
                file_save_path=False,
                log_save_path=run_path,
            )
            write_experiment_readme(run_path, run_configuration, run_details, 'completed')
            del fed_net
        write_experiment_readme(ablation_path, shared_configuration, ablation_details, 'completed')
        return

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
        learning_rate_seed=experiment_seed,  # Seed for reproducible client learning-rate group assignment
        data_partitioning_parameters=data_partitioning_parameters,  # Data partitioning configuration
    )
    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path=plots_path('swap/test/saved_plots_fedavg/'),
    #     log_save_path=logs_path('swap/test/saved_logs_fedavg/'))
    # print('break')

    # #0000000000000000000000000000000000000
    # # Paper 1  - performance experiments
    #0000000000000000000000000000000000000
    # #00000000000000000 MNIST 00000000000000000000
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
        file_save_path=plots_path('swap/MNIST/saved_plots_fedavg/'),
        log_save_path=logs_path('swap/MNIST/saved_logs_fedavg/'))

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
        fedex_alpha={'extractor': reference_extractor_weight, 'classifier': 0.99, 'convergence_rate': 4.61, 'delay': 1},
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

    # # Running the simulation
    # fed_net.run_simulation(
    #     file_save_path=plots_path('swap/MNIST/saved_plots_fedex/'),
    #     log_save_path=logs_path('swap/MNIST/saved_logs_fedex/'))
    # print('break!!!!')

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
    #     file_save_path=plots_path('swap/MNIST/saved_plots_fluid/'),
    #     log_save_path=logs_path('swap/MNIST/saved_logs_fluid/'))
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
    #     file_save_path=plots_path('swap/MNIST/saved_plots_fedcollab/'),
    #     log_save_path=logs_path('swap/MNIST/saved_logs_fedcollab/'))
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
    #     file_save_path=plots_path('swap/MNIST/saved_plots_ditto/'),
    #     log_save_path=logs_path('swap/MNIST/saved_logs_ditto/'))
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
    #     file_save_path=plots_path('swap/F_MNIST/saved_plots_fedavg/'),
    #     log_save_path=logs_path('swap/F_MNIST/saved_logs_fedavg/'))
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
    #     file_save_path=plots_path('swap/F_MNIST/saved_plots_fedex/'),
    #     log_save_path=logs_path('swap/F_MNIST/saved_logs_fedex/'))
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
    #     file_save_path=plots_path('swap/F_MNIST/saved_plots_fluid/'),
    #     log_save_path=logs_path('swap/F_MNIST/saved_logs_fluid/'))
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
    #     file_save_path=plots_path('swap/F_MNIST/saved_plots_fedcollab/'),
    #     log_save_path=logs_path('swap/F_MNIST/saved_logs_fedcollab/'))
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
    #     file_save_path=plots_path('swap/F_MNIST/saved_plots_ditto/'),
    #     log_save_path=logs_path('swap/F_MNIST/saved_logs_ditto/'))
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
    #     file_save_path=plots_path('swap/CIFAR-10/saved_plots_fedavg/'),
    #     log_save_path=logs_path('swap/CIFAR-10/saved_logs_fedavg/'))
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
    #     file_save_path=plots_path('swap/CIFAR-10/saved_plots_fedex/'),
    #     log_save_path=logs_path('swap/CIFAR-10/saved_logs_fedex/'))
    # print("Cifar-10-fedex-complete!!!")
    #
    # #     # Running the simulation
    # #     fed_net.run_simulation(
    # #         file_save_path=plots_path('swap/CIFAR-10/saved_plots_fedex/alpha_') + str(idx+1) + '/',
    # #         log_save_path=logs_path('swap/CIFAR-10/saved_logs_fedex/alpha_') + str(idx+1) + '/')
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
    #     file_save_path=plots_path('swap/CIFAR-10/saved_plots_fluid/'),
    #     log_save_path=logs_path('swap/CIFAR-10/saved_logs_fluid/'))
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
    #     file_save_path=plots_path('swap/CIFAR-10/saved_plots_fedcollab/'),
    #     log_save_path=logs_path('swap/CIFAR-10/saved_logs_fedcollab/'))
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
    #     file_save_path=plots_path('swap/CIFAR-10/saved_plots_ditto/'),
    #     log_save_path=logs_path('swap/CIFAR-10/saved_logs_ditto/'))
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
    #     file_save_path=plots_path('swap/CIFAR-100/saved_plots_fedavg/'),
    #     log_save_path=logs_path('swap/CIFAR-100/saved_logs_fedavg/'))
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
    #     file_save_path=plots_path('swap/CIFAR-100/saved_plots_fedex/'),
    #     log_save_path=logs_path('swap/CIFAR-100/saved_logs_fedex/'))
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
    #     file_save_path=plots_path('swap/CIFAR-100/saved_plots_fluid/'),
    #     log_save_path=logs_path('swap/CIFAR-100/saved_logs_fluid/'))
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
    #     file_save_path=plots_path('swap/CIFAR-100/saved_plots_fedcollab/'),
    #     log_save_path=logs_path('swap/CIFAR-100/saved_logs_fedcollab/'))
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
    #     file_save_path=plots_path('swap/CIFAR-100/saved_plots_ditto/'),
    #     log_save_path=logs_path('swap/CIFAR-100/saved_logs_ditto/'))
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
    # #     file_save_path=plots_path('swap/Tiny/saved_plots_fedavg/'),
    # #     log_save_path=logs_path('swap/Tiny/saved_logs_fedavg/'))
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
    # #     file_save_path=plots_path('swap/Tiny/saved_plots_fedex/'),
    # #     log_save_path=logs_path('swap/Tiny/saved_logs_fedex/'))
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
    # #     file_save_path=plots_path('swap/Tiny/saved_plots_fluid/'),
    # #     log_save_path=logs_path('swap/Tiny/saved_logs_fluid/'))
    # # print("Tiny-fluid-complete!!!")






if __name__ == "__main__":
    main()
