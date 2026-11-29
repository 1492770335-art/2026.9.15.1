"""Trace explicit external sources and conservatively mark static import dependants."""
import argparse
import ast
from pathlib import Path

from common import write_json


SOURCES = {'experiment_fi2010_transfer_v1', 'experiment_external_event_prior_v1',
    'experiment_lobster_event_replication_v1', 'experiment_y3_cross_market_marked_renewal_v1',
    'experiment_y3_external_panel_message_origins_v1'}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    args = cli.parse_args()
    repo = args.repo.resolve()
    upstream = repo/'project_restart/releases/causal_16d_best'
    dependencies, paths = {}, {}
    for path in sorted(upstream.rglob('*.py')):
        # Use all implementations for conservative dependency tracing, including unused training imports.
        paths.setdefault(path.stem, []).append(path.relative_to(repo).as_posix())
        imports = dependencies.setdefault(path.stem, set())
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split('.')[0])
    affected = set(SOURCES)
    while True:
        more = {name for name, imports in dependencies.items() if imports & affected}
        if more <= affected:
            break
        affected |= more
    write_json(repo/'project_restart/releases/official_submission_20d/results/external_dependency_audit.json', {
        'status': 'STATIC_INVENTORY_NOT_FINAL_PROVENANCE_PASS',
        'competition_rule': 'EXTERNAL_DATA_PROHIBITED_USER_CONFIRMED',
        'external_sources': {name: paths.get(name, []) for name in sorted(SOURCES)},
        'conservative_import_dependants_count': len(affected),
        'conservative_import_dependants': sorted(affected),
        'note': 'Import dependence alone does not prove a trained weight used external data. Shared helper imports may occur in public-only components. Actual training inputs, artifact reads and downstream fits require separate review.',
        'historical_score_eligible_for_submission': False,
        'required_action': 'Omit external learned signals; regenerate affected forecasts/readouts from public-only parents.'})
    print('External-source modules:', len(SOURCES), 'conservative import closure:', len(affected))


if __name__ == '__main__':
    main()
