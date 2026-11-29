"""Execute an existing source entry under the domestic-data-only policy."""
import argparse
from pathlib import Path
import runpy
import sys

from domestic_only_policy import install


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--prior-src', type=Path, required=True)
    cli.add_argument('--script', required=True)
    cli.add_argument('arguments', nargs=argparse.REMAINDER)
    args = cli.parse_args()
    prior = args.prior_src.resolve()
    script = (prior/args.script).resolve()
    if not script.is_relative_to(prior) or not script.is_file():
        raise ValueError('Entry must be a file within the isolated original source')
    policy = install(prior)
    print('Applied domestic-only policy:', policy, flush=True)
    sys.argv = [str(script), *args.arguments]
    if script.name == 'reproduce_restart_k16.py':
        import reproduce_restart_k16 as reproduction
        from resume_k16 import install as install_resume
        install_resume(reproduction)
        reproduction.main()
    else:
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
