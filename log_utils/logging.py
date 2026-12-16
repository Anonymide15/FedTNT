"""
Description: This module contains the functions to log the accuracy and loss of clients and servers.

Author: Anonymous
Date: 10-01-2025
Version: 1.0
"""

import csv
import os
import pickle
import hashlib
import importlib.metadata
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Dict, Any

import constants


def write_experiment_readme(
    output_path: str, configuration: Dict, details: Dict, status: str
) -> None:
    """
    Record the exact configuration and provenance alongside experiment outputs.
    Archive prior documentation when starting a new invocation in the same folder.
    :param output_path: Experiment root or individual run directory
    :param configuration: Actual network constructor arguments, or shared experiment configuration
    :param details: Experiment design, selected points, seeds and metric definitions
    :param status: running or completed
    :return: None
    """
    folder = Path(output_path)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    manifest_path = folder / 'run_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if status == 'running' and (previous or (folder / 'README.md').exists()):
        archive = (
            folder
            / 'documentation_history'
            / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        )
        archive.mkdir(parents=True)
        for name in ['README.md', 'run_manifest.json']:
            path = folder / name
            if path.exists():
                (archive / name).write_bytes(path.read_bytes())
    root = Path(__file__).resolve().parents[1]
    source_paths = list(root.glob('*.py'))
    for name in [
        'data',
        'drift_concepts',
        'federated_network',
        'models',
        'strategy',
        'log_utils',
        'plot_utils',
        'distance_metrics',
    ]:
        source_paths.extend((root / name).rglob('*.py'))
    source_hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source_paths)
    }
    versions = {}
    for package in ['torch', 'torchvision', 'numpy', 'scipy']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    torch_module = sys.modules.get('torch')
    cuda = {}
    if torch_module is not None:
        cuda = dict(
            build_version=torch_module.version.cuda,
            available=torch_module.cuda.is_available(),
            cudnn_version=torch_module.backends.cudnn.version(),
        )
        if cuda['available']:
            cuda['device_name'] = torch_module.cuda.get_device_name(
                torch_module.cuda.current_device()
            )
    manifest = dict(
        status=status,
        started_at_utc=previous.get('started_at_utc', now) if status == 'completed' else now,
        updated_at_utc=now,
        command=shlex.join([sys.executable] + sys.argv),
        working_directory=str(Path.cwd()),
        python=platform.python_version(),
        platform=platform.platform(),
        package_versions=versions,
        cuda=cuda,
        configuration=configuration,
        details=details,
        source_sha256=source_hashes,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    text = (
        '# MNIST experiment reproducibility record\n\n'
        f'Status: **{status}**. Started: {manifest["started_at_utc"]} (UTC).\n\n'
        'This record describes this invocation. Existing metrics may be overwritten when an output folder is reused; '
        'older metadata files can remain. Consult this manifest and the individual run status rather than old conditional logs.\n\n'
        '## Command\n\n```bash\n' + manifest['command'] + '\n```\n\n'
        'Working directory: `' + manifest['working_directory'] + '`.\n\n'
        '## Experiment design and metrics\n\n```json\n'
        + json.dumps(details, indent=2)
        + '\n```\n\n'
        '## Exact configuration\n\n```json\n' + json.dumps(configuration, indent=2) + '\n```\n\n'
        '## Interpretation\n\n'
        'The unlearning classifier is alpha * learning classifier + (1 - alpha) * auxiliary classifier. '
        'The alpha value is passed through fedau_alpha for the FedEx strategy. '
        'Extractor mixing is a separate coefficient.\n\n'
        'In drifted-non-drifted learning-rate mode, membership in the drifted client set selects the rate; '
        'the client_learning_rate_groups entries apply only in drifted_only mode.\n\n'
        'The current implementation uses the exponential head schedule only for two rounds after each onset; '
        'gamma is inactive in those windows when delay >= 1. '
        'During FedEx recovery, learning and auxiliary training use the train() default rate 0.001; '
        'non-drifted clients continue their configured training path.\n\n'
        'These simulation logs do not themselves define an NTA reference. Reproducing NTA requires the exact '
        'counterfactual file, evaluation data/state, client matching, rounds, and positive-clipping/averaging rule. '
        '## Software and source\n\n'
        f'Python {manifest["python"]}; {manifest["platform"]}.\n\n```json\n'
        + json.dumps(dict(packages=versions, cuda=cuda), indent=2)
        + '\n```\n\n'
        'Source-file SHA-256 hashes, timestamps and all settings are saved in `run_manifest.json`.\n'
    )
    (folder / 'README.md').write_text(text)


def write_logs(loss_and_accuracy: List[any], file_name: str) -> None:
    """
    Plot the loss of the models (of servers or clients) against the number of training rounds
    :param loss_and_accuracy: List of tuples containing the loss and accuracy of the models for each client or server
    :param file_name: Name of the file to save the logs_
    :return: None
    """

    def save_as_pkl(_loss_and_accuracy: List[any], _file_name: str) -> None:
        """Save the loss and accuracy data to a binary file"""
        _file_name = _file_name + constants.FileExtentions.PKL
        directory = os.path.dirname(_file_name)
        if directory:
            os.makedirs(directory, exist_ok=True)

        # Save to a binary file
        with open(_file_name, "wb") as file:
            pickle.dump(loss_and_accuracy, file)

    def save_as_csv(_loss_and_accuracy: List[any], _file_name: str) -> None:
        """Save the loss and accuracy data to a CSV file"""
        _file_name = _file_name + constants.FileExtentions.CSV
        directory = os.path.dirname(_file_name)
        if directory:
            os.makedirs(directory, exist_ok=True)

        # Save to a CSV file
        with open(_file_name, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(loss_and_accuracy)

    save_as_pkl(loss_and_accuracy, file_name)
    save_as_csv(loss_and_accuracy, file_name)


def read_logs(file_name: str) -> List[any]:
    """
    Read the loss and accuracy data from a binary file
    :param file_name: Name of the file to read the logs_
    :return: List of tuples containing the loss and accuracy of the models for each client or server
    """

    # Read from a binary file
    with open(file_name, "rb") as file:
        loss_and_accuracy = pickle.load(file)

    return loss_and_accuracy


def write_structured_log(data: Any, file_name: str) -> None:
    """
    Write nested structured diagnostic data to a pickle file.
    :param data: Any pickle-serializable diagnostic object
    :param file_name: Name of the file to save the log
    :return: None
    """
    _file_name = file_name + constants.FileExtentions.PKL
    directory = os.path.dirname(_file_name)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(_file_name, "wb") as file:
        pickle.dump(data, file)
