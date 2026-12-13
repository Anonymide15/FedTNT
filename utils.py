"""User-configurable storage paths for FedTNT experiments.

Author: Anonymous
"""

import os
from pathlib import Path


_STORAGE_VARIABLES = {
    'logs': 'FEDTNT_LOG_ROOT',
    'plots': 'FEDTNT_PLOT_ROOT',
    'datasets': 'FEDTNT_DATA_ROOT',
}


def expand_path(path):
    """
    Expand a user-selected path without creating files or directories.
    :param path: Absolute, relative, or home-relative filesystem path
    :return: Absolute path as a string
    """
    return os.path.abspath(os.path.expanduser(os.path.expandvars(os.fspath(path))))


def storage_root(kind):
    """
    Resolve a storage root from environment settings or the user's home.
    :param kind: logs, plots, or datasets
    :return: Absolute root directory as a Path
    """
    variable = _STORAGE_VARIABLES[kind]
    override = os.environ.get(variable)
    if override:
        return Path(expand_path(override))
    home = os.environ.get('FEDTNT_HOME') or str(Path.home() / 'FedTNT')
    return Path(expand_path(home)) / kind


def configure_storage_roots(logs=None, plots=None, datasets=None):
    """
    Apply explicit command-line roots to the current process.
    :param logs: Optional log directory override
    :param plots: Optional plot directory override
    :param datasets: Optional dataset directory override
    :return: None
    """
    for kind, value in [('logs', logs), ('plots', plots), ('datasets', datasets)]:
        if value is not None:
            os.environ[_STORAGE_VARIABLES[kind]] = expand_path(value)


def _storage_path(kind, relative_path=''):
    """
    Resolve a path while preserving trailing separators used by log writers.
    :param kind: Storage root name
    :param relative_path: Path below that root, or an explicit absolute path
    :return: Resolved path as a string
    """
    text = os.path.expandvars(os.fspath(relative_path))
    path = Path(text).expanduser()
    result = str(path if path.is_absolute() else storage_root(kind) / path)
    if text.endswith(('/', '\\')) and not result.endswith(os.sep):
        result += os.sep
    return result


def logs_path(relative_path=''):
    """
    Resolve an experiment log path.
    :param relative_path: Path below the configured log root
    :return: Filesystem path as a string
    """
    return _storage_path('logs', relative_path)


def plots_path(relative_path=''):
    """
    Resolve an experiment plot path.
    :param relative_path: Path below the configured plot root
    :return: Filesystem path as a string
    """
    return _storage_path('plots', relative_path)


def data_path(relative_path=''):
    """
    Resolve a dataset path.
    :param relative_path: Path below the configured dataset root
    :return: Filesystem path as a string
    """
    return _storage_path('datasets', relative_path)
