"""Enforce the user's competition rule: no external training data or inherited external priors.

The historical sources remain unchanged. Three external corrections become explicit
identity/zero branches, and all their affected downstream fits must be regenerated.
This changes the historical model and invalidates its published score as a candidate.
"""
import importlib
from pathlib import Path
import sys

import numpy as np


EXTERNAL_DIRECTORIES = frozenset({'fi2010_transfer_v1', 'external_event_prior_v1',
    'lobster_event_replication_v1', 'lobster_samples', 'y3_cross_market_marked_renewal_v1',
    'y3_external_panel_message_origins_v1', 'joint_first_event_transfer_v1',
    'joint_conditional_first_wait_v1'})


def forbidden_path(value):
    if not isinstance(value, (str, bytes, Path)):
        return False
    path = str(value).replace('\\', '/').lower()
    return bool(EXTERNAL_DIRECTORIES.intersection(path.split('/'))) or path.split('/')[-1] == 'fi2010.zip'


def reject_external(*args, **kwargs):
    raise RuntimeError('Competition rule prohibits external data. This external training stage is disabled.')


def zero_correction(raw, *args):
    return np.zeros(np.asarray(raw).shape[:2], dtype=np.float32)


def zero_all_targets(raw, *args):
    return np.zeros((*np.asarray(raw).shape[:2], 3), dtype=np.float32)


def audit_hook(event, args):
    if event == 'open' and args and forbidden_path(args[0]):
        raise RuntimeError('External artifact access blocked by domestic-only policy: '+str(args[0]))
    if event in {'socket.connect', 'socket.getaddrinfo'}:
        raise RuntimeError('Network access is disabled during model training/inference')


def install(prior_src, *, guard=True):
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 6000))
    prior_src = str(Path(prior_src).resolve())
    if prior_src not in sys.path:
        sys.path.insert(0, prior_src)
    fi = importlib.import_module('experiment_fi2010_transfer_v1')
    event = importlib.import_module('experiment_external_event_prior_v1')
    lobster = importlib.import_module('experiment_lobster_event_replication_v1')
    renewal = importlib.import_module('experiment_y3_cross_market_marked_renewal_v1')
    panel = importlib.import_module('experiment_y3_external_panel_message_origins_v1')
    first = importlib.import_module('experiment_joint_first_event_transfer_v1')
    wait = importlib.import_module('experiment_joint_conditional_first_wait_v1')
    fi.external_data = fi.screen = fi.main = reject_external
    fi.load = fi.peer.PARENT.load
    event.external = event.screen = reject_external
    event.load = event.parent.load
    lobster.source = reject_external
    renewal.external = renewal.train = reject_external
    renewal.correction = lambda: zero_correction
    panel.source_day = panel.train = reject_external
    panel.correction = lambda: zero_correction
    # These two stages fit tables using renewal.external(), so keeping their
    # original training functions would inherit external data indirectly.
    for dependent in (first, wait):
        dependent.train = reject_external
        dependent.correction = lambda: zero_all_targets
    if guard:
        sys.addaudithook(audit_hook)
    return {'rule': 'EXTERNAL_DATA_PROHIBITED_USER_CONFIRMED',
        'external_event_prior': 'omitted; use existing in-domain parent',
        'fi2010_neural_transfer': 'disabled; use existing in-domain parent if called',
        'cross_market_marked_renewal': 'external correction omitted',
        'external_panel_message_origins': 'external correction omitted',
        'joint_first_event_transfer_and_conditional_wait': 'external-derived corrections omitted',
        'network_during_model_execution': 'blocked', 'downstream_refit_required': True}
