"""Run the original, preselected training functions; no new model or parameter search."""
import argparse
import importlib
from pathlib import Path
import sys

import torch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--prior-src', type=Path, required=True)
    cli.add_argument('--component', choices=['pressure', 'spread', 'bar', 'factor'], required=True)
    args = cli.parse_args()
    sys.path.insert(0, str(args.prior_src.resolve()))
    from domestic_only_policy import install
    install(args.prior_src)
    torch.set_num_threads(2)
    names = {'pressure': 'experiment_symmetric_pressure_network_v1',
             'spread': 'experiment_pairwise_spread_decoder_v1',
             'bar': 'experiment_shared_bar_gru_v1', 'factor': 'experiment_dynamic_factor_return_net_v1'}
    model = importlib.import_module(names[args.component])
    model.OUT.mkdir(parents=True, exist_ok=True)
    if args.component == 'pressure':
        model.phase.train(16, seed=9883, out=model.OUT, model_class=model.PressureNet,
                          make_features=model.features, make_aux=model.auxiliary)
    else:
        model.train(16)
    weight = model.OUT/'net_16.pth'
    if not weight.is_file():
        raise FileNotFoundError('Original training function returned no net_16.pth')
    print('Existing component trained:', args.component, weight, flush=True)


if __name__ == '__main__':
    main()
