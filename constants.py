"""
Description: This constants used in this project

Author: Anonymous
Date: 18-10-2024
Version: 1.0
"""


from utils import data_path, logs_path, plots_path


# Directory paths related to datasets
class Paths:
    # path to download and read the datasets
    DATASET = data_path('')

    # path related to saved plots_1
    PLOT_SAVE_PATH = plots_path('saved_plots/')

    # path related to saved logs_
    LOG_SAVE_PATH = logs_path('saved_logs/')


# File extensions
class FileExtentions:
    PKL = '.pkl'
    CSV = '.csv'


# String related to miscellaneous messages
class MiscMessages:
    ACCURACY = "accuracy"


# Names of the dataset
class DatasetNames:
    MNIST = 'MNIST'
    F_MNIST = 'FashionMNIST'
    CIFAR_10 = 'cifar-10-batches-py'
    CIFAR_100 = 'cifar-100-python'
    TINY_IMAGENET_200 = 'tiny-imagenet-200'

# Supported non-IID data partitioning distributions.
class DatasetPartitionDistribution:
    PATHOLOGICAL = 'pathological'
    DIRICHLET = 'dirichlet'


class FedExAblation:
    FULL = 'full'
    NO_AUXILIARY = 'no_auxiliary'
    LOCAL_HEAD = 'local_head'
    UNLEARNING_ONLY = 'unlearning_only'


class DatasetFileNames:
    # MNIST dataset file names
    MNIST_TRAIN_IMAGES = 'train-images-idx3-ubyte'
    MNIST_TRAIN_LABELS = 'train-labels-idx1-ubyte'
    MNIST_TEST_IMAGES = 't10k-images-idx3-ubyte'
    MNIST_TEST_LABELS = 't10k-labels-idx1-ubyte'

    # F_MNIST dataset file names
    F_MNIST_TRAIN_IMAGES = 'train-images-idx3-ubyte'
    F_MNIST_TRAIN_LABELS = 'train-labels-idx1-ubyte'
    F_MNIST_TEST_IMAGES = 't10k-images-idx3-ubyte'
    F_MNIST_TEST_LABELS = 't10k-labels-idx1-ubyte'

    def get_train_images(self, dataset_name: str):
        if dataset_name == DatasetNames.MNIST:
            return [self.MNIST_TRAIN_IMAGES]
        elif dataset_name == DatasetNames.F_MNIST:
            return [self.F_MNIST_TRAIN_IMAGES]
        else:
            pass

    def get_train_labels(self, dataset_name: str):
        if dataset_name == DatasetNames.MNIST:
            return [self.MNIST_TRAIN_LABELS]
        elif dataset_name == DatasetNames.F_MNIST:
            return [self.F_MNIST_TRAIN_LABELS]
        else:
            pass

    def get_test_images(self, dataset_name: str):
        if dataset_name == DatasetNames.MNIST:
            return [self.MNIST_TEST_IMAGES]
        elif dataset_name == DatasetNames.F_MNIST:
            return [self.F_MNIST_TEST_IMAGES]
        else:
            pass

    def get_test_labels(self, dataset_name: str):
        if dataset_name == DatasetNames.MNIST:
            return [self.MNIST_TEST_LABELS]
        elif dataset_name == DatasetNames.F_MNIST:
            return [self.F_MNIST_TEST_LABELS]
        else:
            pass


# Strings related to plots_1
class Plots:
    NUMBER_OF_ROUNDS = 'Rounds'
    LOSS = 'Loss'
    ACCURACY = 'Accuracy'
    # for client individual loss/accuracy vs rounds plot
    CLIENT_LOSS_VS_ROUNDS_TITLE = 'Loss per Client Across Rounds'
    CLIENT_ACCURACY_VS_ROUNDS_TITLE = 'Accuracy per Client Across Rounds'
    CLIENT_LOSS_VS_ROUNDS_PNG = 'client_loss_vs_rounds'
    CLIENT_ACCURACY_VS_ROUNDS_PNG = 'client_accuracy_vs_rounds'
    # for server individual loss/accuracy vs rounds plot
    SERVER_LOSS_VS_ROUNDS_TITLE = 'Loss per servers Across Rounds'
    SERVER_ACCURACY_VS_ROUNDS_TITLE = 'Accuracy per server Across Rounds'
    SERVER_LOSS_VS_ROUNDS_PNG = 'server_loss_vs_rounds'
    SERVER_ACCURACY_VS_ROUNDS_PNG = 'server_accuracy_vs_rounds'
    # for client level average loss/accuracy vs rounds plot
    CLIENT_AVG_LOSS_VS_ROUNDS_TITLE = 'Client Level Average Loss Across Rounds'
    CLIENT_AVG_LOSS_VS_ROUNDS_PNG = 'client_avg_loss_vs_rounds'
    CLIENT_AVG_ACCURACY_VS_ROUNDS_TITLE = 'Client Level Average Accuracy Across Rounds'
    CLIENT_AVG_ACCURACY_VS_ROUNDS_PNG = 'client_avg_accuracy_vs_rounds'
    # for server level average loss/accuracy vs rounds plot
    SERVER_LEVEL_AVG_LOSS_VS_ROUNDS_TITLE = 'Server Level Average Loss Across Rounds'
    SERVER_LEVEL_AVG_LOSS_VS_ROUNDS_PNG = 'server_level_avg_loss_vs_rounds'
    SERVER_OVERALL_AVG_LOSS_VS_ROUNDS_TITLE = 'Server Overall Average Loss Across Rounds'
    SERVEr_OVERALL_AVG_LOSS_VS_ROUNDS_PNG = 'server_overall_avg_loss_vs_rounds'
    SERVER_LEVEL_AVG_ACCURACY_VS_ROUNDS_TITLE = 'Server Level Average Accuracy Across Rounds'
    SERVER_LEVEL_AVG_ACCURACY_VS_ROUNDS_PNG = 'server_level_avg_accuracy_vs_rounds'
    SERVER_OVERALL_AVG_ACCURACY_VS_ROUNDS_TITLE = 'Server Overall Average Accuracy Across Rounds'
    SERVER_OVERALL_AVG_ACCURACY_VS_ROUNDS_PNG = 'server_overall_avg_accuracy_vs_rounds'
    # for client-edge server distance plot
    L2_DISTANCE = 'L2 Distance'
    CLIENT_EDGE_SERVER_DISTANCE_VS_ROUNDS_TITLE = 'Client-Edge Server Distance Across Rounds'
    CLIENT_EDGE_SERVER_DISTANCE_VS_ROUNDS_PNG = 'client_edge_server_distance_vs_rounds'
    # for client-edge-layer server distance plot
    CLIENT_SERVER_LAYER_DISTANCE_VS_ROUNDS_TITLE = 'Client-Server-Layer Distance Across Rounds'
    CLIENT_SERVER_LAYER_DISTANCE_VS_ROUNDS_PNG = 'client_server_layer_distance_vs_rounds'
    # for FedCollab diagnostics
    FEDCOLLAB_DISTANCE_MATRIX_TITLE = 'FedCollab Client Distance Matrix'
    FEDCOLLAB_DISTANCE_MATRIX_PNG = 'fedcollab_distance_matrix'
    FEDCOLLAB_COALITION_SIZES_TITLE = 'FedCollab Coalition Sizes'
    FEDCOLLAB_COALITION_SIZES_PNG = 'fedcollab_coalition_sizes'
    CLIENT_ID = 'Client ID'
    COALITION = 'Coalition'
    CLIENT_COUNT = 'Client Count'
    # label distribution plots_1 for iid and non-iid client data distribution
    LABELS = 'Labels'
    SAMPLES_COUNT = 'Samples Count'
    LABEL_DISTRIBUTION_TITLE = 'Label Distribution per Client'
    LABEL_DISTRIBUTION_PNG = 'label_distribution_per_client'


# Drift patterns
class DriftPatterns:
    ABRUPT = 'abrupt'
    GRADUAL = 'gradual'
    INCREMENTAL = 'incremental'
    REOCCURRING = 'reoccurring'
    INCREMENTAL_ABRUPT = 'incre-abrupt'
    ABRUPT_REOCURRING = 'abrupt-reoc'
    INCREMENTAL_REOCCURRING = 'incr-reoc'
    OUT_OF_CONTROL = 'out-of-control'


# Drift creation methods
class DriftCreationMethods:
    LABEL_SWAPPING = 'label_swapping'
    ROTATION = 'rotation'


# Advanced drift modes
class DriftMode:
    # two classes are swapped one time
    LABEL_SWAP_ONCE = 'label_swap_once'
    # two classes are swapped during the first step (e.g., in MNIST: 1,2), and four classes are swapped during the next
    # step (e.g., in MNIST: 3,4 and 5,6)
    LABEL_SWAP_INCREMENTAL_STEPS = 'label_swap_incremental_steps'
    # rotation angles are gradually increased over time. (samples that are rotated are fixed)
    ROTATION_GRADUAL = 'rotation_gradual'
    # rotation angles are gradually increased over time. Also, the number of samples to be rotated is gradually increased
    ROTATION_GRADUAL_INCREMENTAL = 'rotation_gradual_incremental'
    # rotation angles are randomly changed over time. Also, the number of samples to be rotated is gradually increased
    ROTATION_RANDOM_INCREMENTAL = 'rotation_random_incremental'
    # rotation angles are changed abruptly for a given set of samples in a class (e.g., rotation of the images by
    # +90 degrees). The number of samples to be rotated is gradually increased
    ROTATION_STEP_INCREMENTAL = 'rotation_step_incremental'


# file names related to logging
class Logs:
    CLIENT_LOG = 'client_log'
    SERVER_LOG = 'server_log'
    NON_DRIFTED_CLIENT_LOG = 'non_drifted_client_log'
    DRIFTED_CLIENT_LOG = 'drifted_client_log'
    NON_DRIFTED_CLIENT_AVG_LOG = 'non_drifted_client_avg_log'
    DRIFTED_CLIENT_AVG_LOG = 'drifted_client_avg_log'
    # CLIENT_LOG = 'non_drifted_client_log'
    # CLIENT_AVG_LOG = 'client_avg_log'
    SERVER_LVL_AVG_LOG = 'server_level_avg_log'
    SERVER_OVERALL_AVG_LOG = 'server_overall_avg_log'
    DRIFT_SPECS_LOG = 'drift_specs_log'
    DRIFTED_ONLY_SPECS_LOG = 'drifted_only_specs_log'
    MODEL_DISTANCES_LOG = 'model_distances_log'
    LAYER_DISTANCES_LOG = 'layer_distances_log'
    DRIFTED_CLASS_LOG = 'drifted_class_log'
    SAMPLED_CLIENTS_LOG = 'sampled_clients_log'
    CLIENT_SAMPLE_COUNTS_LOG = 'client_sample_counts_log'
    SERVER_STATE_LOG = 'server_state_log'
    AGGREGATION_WEIGHTS_LOG = 'aggregation_weights_log'
    STRATEGY_CONFIG_LOG = 'strategy_config_log'
    LEARNING_RATE_LOG = 'learning_rate_log'
    DATA_PARTITIONING_LOG = 'data_partitioning_log'
    FEDCOLLAB_STATE_LOG = 'fedcollab_state_log'
    DITTO_STATE_LOG = 'ditto_state_log'
    DITTO_PERSONALIZED_CLIENT_LOG = 'ditto_personalized_client_log'
    DITTO_PERSONALIZED_DRIFTED_CLASS_LOG = 'ditto_personalized_drifted_class_log'
    DITTO_SELECTED_LAMBDA_LOG = 'ditto_selected_lambda_log'


# Drift recovery algorithms
class RecoveryAlgorithm:
    # Client-side only algorithms
    FEDAVG = 'fedavg'  # Adam-based training
    # Server-side only algorithms
    RRT = 'rrt'
    ORACLE = 'oracle'   # Clustering-based
    # Both client-side and server-side algorithms
    FEDAU = 'fedau'
    FLUID = 'fluid'
    FEDEX = 'fedex'
    FEDRC = 'fedrc' # Clustering-based
    FEDCOLLAB = 'fedcollab'  # Collaboration-based clustering
    DITTO = 'ditto'  # Personalized federated learning



# Types of models used in the project
class ModelTypes:
    SIMPLE_MODEL = 'SimpleModel'
    CNN_MODEL = 'CNNModel'
    CNN_CIFAR_10 = 'CNNCIFAR10'
    CNN_CIFAR_100 = 'CNNCIFAR100'
    CNN_TINY_IMAGENET = 'CNNTinyImageNet'

