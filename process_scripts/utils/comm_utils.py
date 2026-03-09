"""Common utility functions."""

import os
import json
import random
import logging
import hashlib
from datetime import datetime

import yaml
from contextlib import contextmanager
import warnings
from functools import wraps
import torch
from typing import Any, Callable


def rank_0_only(fn: Callable) -> Callable:
    """Call a function only on rank 0 in distributed settings.

    Meant to be used as an decorator.

    """

    @wraps(fn)
    def wrapped_fn(*args: Any, **kwargs: Any) -> Any:
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = int(os.getenv("RANK", 0))

        if rank == 0:
            return fn(*args, **kwargs)

        return None

    return wrapped_fn


def tfold_init(path=None, verb_levl=None, show_cfg=True, is_master=True, skip_config=False, config=None):
    """Initialize the tFold-xxx framework.

    Args:
    * (optional) path: path to the configuration YAML file
    * (optional) verb_levl: verbose level for the <logging> module
    * (optional) show_cfg: whether to show the full dict of configurations
    * (optional) is_master: whether this is a master worker (higher verbose level)
    * (optional) skip_config: whether to skip loading job_param.json
    * (optional) config: existing configuration object (dict or ConfigDict)

    Returns:
    * config: dict of configurations
    """

    # determine the verbose level
    if verb_levl is None:
        verb_levl = 'INFO' if is_master else 'WARNING'
    else:
        assert verb_levl in ['ERROR', 'WARNING', 'INFO', 'DEBUG'], \
            f'unrecognized verbose level: {verb_levl}'
    setup_logger(verb_levl)

    # load configurations from the YAML file
    if config is None:
        config = {}

    if (path is not None) and os.path.exists(path):
        with open(path, 'r', encoding='UTF-8') as i_file:
            yaml_config = yaml.safe_load(i_file)
            if hasattr(config, 'update'):
                config.update(yaml_config)
            else:
                for k, v in yaml_config.items():
                    config[k] = v

    # over-ride configurations with the additional JSON file
    def _set_val(cfg, keys, val):
        key = keys[0]
        if len(keys) == 1:
            cfg[key] = val
        else:
            if key not in cfg:
                cfg[key] = {}
            _set_val(cfg[key], keys[1:], val)

    jzw_path_key = 'JIZHI_WORKSPACE_PATH'
    if jzw_path_key in os.environ and not skip_config:
        jsn_fpath = os.path.join(os.getenv(jzw_path_key), 'job_param.json')
        if os.path.exists(jsn_fpath):
            with open(jsn_fpath, 'r', encoding='UTF-8') as i_file:
                jsn_data = json.load(i_file)
            for key, val in jsn_data.items():
                try:
                    _set_val(config, key.split('.'), val)
                except Exception as e:
                    logging.warning(f"Failed to set config key {key}: {e}")

            # Special handling for hyper_parameters to override config
            if 'hyper_parameters' in jsn_data and isinstance(jsn_data['hyper_parameters'], dict):
                logging.info("Applying hyper_parameters from job_param.json...")
                for hp_key, hp_val in jsn_data['hyper_parameters'].items():
                    try:
                        _set_val(config, hp_key.split('.'), hp_val)
                    except Exception as e:
                        logging.warning(f"Failed to apply hyper_parameter {hp_key}: {e}")

    # configure the logging facility
    logging.basicConfig(
        format='[%(asctime)-15s %(levelname)s %(filename)s:L%(lineno)d] %(message)s',
        level=verb_levl,
    )

    # display all the configuration items
    def _show_cfg(cfg, prefix=''):
        items = getattr(cfg, 'items', None)
        if not callable(items):
            return

        for key, val in cfg.items():
            if hasattr(val, 'items'):
                logging.info('%s%s:', prefix, key)
                _show_cfg(val, prefix + '  ')
            else:
                logging.info('%s%s: %s', prefix, key, str(val))

    if show_cfg and is_master:
        logging.info('=== CONFIGURATION - BELOW ===')
        _show_cfg(config)
        logging.info('=== CONFIGURATION - ABOVE ===')

    return config


def setup_logger(verb_levl='INFO'):
    logger = logging.getLogger()
    logger.setLevel(verb_levl)

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(stream_handler)


def get_md5sum(x_str, as_int=False):
    """Get the MD5 sum of the given string.

    Args:
    * x_str: input string
    * as_int: whether to return the MD5 sum as an integer

    Returns:
    * md5sum: MD5 sum string / integer
    """

    md5sum = hashlib.md5(x_str.encode('utf-8')).hexdigest()
    if as_int:
        md5sum = int(md5sum, 16)

    return md5sum


def get_rand_str():
    """Get a randomized string.

    Args: n/a

    Returns:
    * rand_str: randomized string
    """

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
    rand_val = random.random()
    rand_str_raw = f'{timestamp}_{rand_val}'
    rand_str = hashlib.md5(rand_str_raw.encode('utf-8')).hexdigest()

    return rand_str


def get_num_threads():
    """Get the number of parallel threads.

    Arg: n/a

    Returns:
    * num_threads: number of parallel threads
    """

    if 'NUM_THREADS' not in os.environ:
        num_threads = 1
    else:
        num_threads = int(os.getenv('NUM_THREADS'))

    return num_threads


def make_config_list(**kwargs):
    """Make a list of configurations from (key, list of values) pairs.

    Args:
    * kwargs: (key, list of values) pairs

    Returns:
    * config_list: list of configurations
    """

    config_list = []
    for key, values in kwargs.items():
        if not config_list:
            config_list = [{key: value} for value in values]
        else:
            config_list_new = []
            for config in config_list:
                config_list_new.extend([{**config, key: value} for value in values])
            config_list = config_list_new

    return config_list


@contextmanager
def all_logging_disabled(highest_level=logging.CRITICAL):
    """
    A context manager that will prevent any logging messages
    triggered during the body from being processed.

    :param highest_level: the maximum logging level in use.
        This would only need to be changed if a custom level greater than CRITICAL
        is defined.
    """
    # https://gist.github.com/simon-weber/7853144

    previous_level = logging.root.manager.disable

    logging.disable(highest_level)

    try:
        yield
    finally:
        logging.disable(previous_level)


warn_rank_0 = rank_0_only(warnings.warn)
