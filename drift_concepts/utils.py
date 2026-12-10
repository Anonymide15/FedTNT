"""
Description: This script contains helper functions related to drift generation.

Author: Anonymous
Date: 09-01-2026
Version: 1.0
"""
import copy
from typing import Dict, Any, List

import numpy as np
import torch
from scipy.ndimage import rotate
from torch.utils.data import Dataset

from data.utils import get_random_labels


def get_clients_indices_with_drift(_num_client_instances: int, _num_drifted_clients: int, is_synchronous: bool,
                                   is_random: bool) -> list[Any] | None:
    """
    Get the list of clients that have drifted data. This function is only applicable for the synchronous drift case.
    :param _num_client_instances: Total number of client instances in the federated network
    :param _num_drifted_clients: Number of client undergoing drift
    :param is_synchronous: Boolean indicating if the drift is synchronous or asynchronous
    :param is_random: Boolean indicating if the drifted clients are selected randomly at the beginning
    :return: Indices of clients with drifted data
    """
    if is_random:  # only for the synchronous drift case
        # get random permutation of client indices undergoing drift
        client_indices = torch.randperm(_num_client_instances).tolist()
        drifted_clients_indices = client_indices[:_num_drifted_clients]
        return drifted_clients_indices
    else:
        # Deterministic selection: first K clients
        return list(range(_num_drifted_clients))


def cluster_client_indices_by_drift_patterns(_num_client_instances: int, _num_drifted_clients: int,
                                             drift_group_sizes: list[list[int]], is_synchronous: bool,
                                             async_drift_specs: Dict) -> list[list[int]]:
    """
    Arrange client indices into groups (clusters) based on their drift patterns, w.r.t each drift timestep.
    :param _num_client_instances: Total number of client instances in the federated network
    :param _num_drifted_clients: Number of client undergoing drift
    :param drift_group_sizes: Sizes of the drift affected client groups at each drift_step_rounds
        - outer list : timesteps (len(drift_group_sizes) -> number of timesteps)
        - inner list : sizes of drift groups (len(drift_group_sizes[0]) ->sequence of drifted client group sizes)
    :param is_synchronous: Boolean indicating if the drift is synchronous or asynchronous
    :param async_drift_specs: Dictionary containing the specifications for asynchronous drift
    :return: Clustered client indices based on their drift patterns.
        - outer list : timesteps (len(drift_group_sizes) -> number of timesteps)
        - inner list : drift groups. i.e. client indices grouped together based on their drift patterns.

    """
    if not is_synchronous:  # only for asynchronous drift cases
        # get the first N clients as undergoing drift
        drift_clustered_client_indices = []

        for drift_timestep in drift_group_sizes:
            current_group = []
            client_idx = 0  # restart counting for each timestep

            for group_size in drift_timestep:
                # get consecutive client indices for the current drift group
                current_group.append(list(range(client_idx, client_idx + group_size)))
                client_idx += group_size

            drift_clustered_client_indices.append(current_group)

        async_drift_specs['drift_groups'] = drift_clustered_client_indices
        return drift_clustered_client_indices
    else:
        pass
        # raise ValueError("Synchronous drift case is not implemented yet.")


# no_grad decorator to avoid tracking in autograd, thereby saving memory and computations
@torch.no_grad()
def swap_labels_in_dataset(_dataset, _drifted_sample_indices: List[int],
                           _class_pair_to_swap: list[tuple[int, int]]):
    """
    Swap labels in a dataset based on the class pairs to swap.
    :param _dataset: Dataset to process
    :param _drifted_sample_indices: Indices of samples to be drifted
    :param _class_pair_to_swap: Tuple of the pair of classes whose labels should be swapped
    :return: Updated images and labels tensors
    """
    labels = _dataset.targets  # Access dataset labels

    if not _drifted_sample_indices is None:  # only swap labels for the specified drifted sample indices
        # Boolean mask for drifted samples
        num_samples = labels.shape[0]
        drift_mask = torch.zeros(num_samples, dtype=torch.bool)
        drift_mask[_drifted_sample_indices] = True

        for class_a, class_b in _class_pair_to_swap:
            # Indices that are BOTH drifted AND belong to class_a / class_b
            indices_a = ((labels == class_a) & drift_mask).nonzero(as_tuple=True)[0]
            indices_b = ((labels == class_b) & drift_mask).nonzero(as_tuple=True)[0]

            # Swap labels, if there are any indices to swap
            if indices_a.numel() > 0:
                labels[indices_a] = class_b
            if indices_b.numel() > 0:
                labels[indices_b] = class_a
    else:  # if no specific drifted sample indices are provided, swap labels for all samples belonging to the specified classes
        for class_a, class_b in _class_pair_to_swap:
            indices_a = (labels == class_a).nonzero(as_tuple=True)[0]
            indices_b = (labels == class_b).nonzero(as_tuple=True)[0]

            # Swap the labels
            labels[indices_a] = class_b
            labels[indices_b] = class_a

    _dataset.targets = labels
    return _dataset.data, _dataset.targets


def apply_gradual_rotation(dataset: Dataset, _drifted_sample_indices: List[int], _rotation_angle: int):
    """
    Apply gradually increasing rotation drift to a fraction of the images.
    :param dataset: Dataset to process
    :param _drifted_sample_indices: Indices of samples to be drifted
    :param _rotation_angle: Angle of rotation
    :return: Drifted images and original labels
    """

    def rotate_image(_images, _idx, _drifted_images):
        # If tensor, convert to NumPy (For MNIST, FashionMNIST)
        if isinstance(_images[_idx], torch.Tensor):
            img_np = _images[_idx].numpy()
        else:
            img_np = _images[_idx]  # already NumPy (For CIFAR-10, CIFAR-100)

        rotated_image = rotate(img_np, _rotation_angle, reshape=False)

        # keep type consistent
        if isinstance(_images[_idx], torch.Tensor):
            _drifted_images[_idx] = torch.as_tensor(rotated_image, dtype=_images[_idx].dtype)
        else:
            _drifted_images[_idx] = torch.tensor(rotated_image)

    images = dataset.data  # Access dataset images
    labels = dataset.targets  # Access dataset labels
    drifted_images = copy.copy(images)

    if not _drifted_sample_indices is None:  # only swap labels for the specified drifted sample indices
        for idx in _drifted_sample_indices:
            rotate_image(images, idx, drifted_images)
    else:  # if no specific drifted sample indices are provided, rotate all images
        for idx in range(len(images)):
            rotate_image(images, idx, drifted_images)

    return drifted_images, labels


def apply_gradual_incremental_rotation(dataset, _rotation_angle: float, _fraction_rotated: float, seed: int = 42):
    """
    Apply rotation gradually and incrementally  to a fraction of the images.
    :param dataset: Dataset to process
    :param _rotation_angle: Angle of rotation
    :param _fraction_rotated: Fraction of images to rotate
    :param seed: Random seed for reproducibility
    :return: Drifted images and original labels
    """
    _images = dataset.data  # Access dataset images
    _labels = dataset.targets  # Access dataset labels
    _drifted_images = copy.copy(_images)

    num_images = len(_images)
    num_images_to_rotate = int(_fraction_rotated * num_images)

    # pick random subset of indices to rotate
    rng = np.random.default_rng(seed)
    rotate_indices = rng.choice(num_images, size=num_images_to_rotate, replace=False)

    # apply rotation only to those indices
    for _idx in rotate_indices:
        # If tensor, convert to NumPy (For MNIST, FashionMNIST)
        if isinstance(_images[_idx], torch.Tensor):
            img_np = _images[_idx].numpy()
        else:
            img_np = _images[_idx]  # already NumPy (For CIFAR-10, CIFAR-100)

        rotated_image = rotate(img_np, _rotation_angle, reshape=False)
        _drifted_images[_idx] = torch.tensor(rotated_image)

    return _drifted_images, _labels


def create_auxiliary_dataset(_dataset, _drifted_sample_indices: List[int],
                             _class_pair_to_swap: list[tuple[int, int]], _is_adopt_drift):
    """
    Create an auxiliary dataset with swapped samples assigned to random labels for training the auxiliary model.
    :param _dataset: Training dataset to process
    :param _drifted_sample_indices: Indices of samples to be drifted
    :param _class_pair_to_swap: Tuple of the pair of classes whose labels should be swapped
    :param _is_adopt_drift: Boolean indicating if the drift needs to be adopted to the system (True)
    :return: Auxiliary images and labels tensors
    """
    # Shallow copy: cheap, copies only the object shell, not the tensors
    _aux_dataset = copy.copy(_dataset)
    _aux_dataset.targets = copy.deepcopy(_dataset.targets)

    # # Make completely independent copies of the original images and labels and store it in new attributes
    # _aux_dataset.data = copy.copy(_dataset.data)    # compatible with both Tensor and NumPy formats
    # _aux_dataset.targets = _dataset.targets.clone() # performance optimum for tensor format

    # aux_images = _dataset.aux_data  # Access dataset images
    aux_labels = _aux_dataset.targets  # Access dataset labels
    unique_labels = torch.unique(aux_labels).tolist()  # get the list of unique labels in the dataset

    if not _drifted_sample_indices is None:  # only swap labels for the specified drifted sample indices
        num_samples = aux_labels.shape[0]
        drift_mask = torch.zeros(num_samples, dtype=torch.bool)
        drift_mask[_drifted_sample_indices] = True

        # Only when adopting drift, we erase (goes into the aux-dataset) the original labels of non-drifted samples
        target_mask = ~drift_mask if _is_adopt_drift else drift_mask

        for class_a, class_b in _class_pair_to_swap:
            indices_a = ((aux_labels == class_a) & target_mask).nonzero(as_tuple=True)[0]
            indices_b = ((aux_labels == class_b) & target_mask).nonzero(as_tuple=True)[0]

            if indices_a.numel() > 0:  # if indices_a is not empty
                aux_labels[indices_a] = get_random_labels(unique_labels, num_elements=indices_a.numel())
            if indices_b.numel() > 0:
                aux_labels[indices_b] = get_random_labels(unique_labels, num_elements=indices_b.numel())
    else:  # if no specific drifted sample indices are provided, swap labels for all samples belonging to the specified classes
        for class_a, class_b in _class_pair_to_swap:
            indices_a = (aux_labels == class_a).nonzero(as_tuple=True)[0]
            indices_b = (aux_labels == class_b).nonzero(as_tuple=True)[0]

            # Swap the labels-to-swap with random labels
            aux_labels[indices_a] = get_random_labels(unique_labels, num_elements=indices_a.size()[0])
            aux_labels[indices_b] = get_random_labels(unique_labels, num_elements=indices_b.size()[0])

    _aux_dataset.targets = aux_labels
    return _aux_dataset
