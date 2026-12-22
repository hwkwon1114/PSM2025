"""Run from repository root: python -m calibration.ewcal [prepare|evaluate] ..."""
import argparse
import json
import sys
from pathlib import Path
from .common import resolve, load_config, initial_parameters
from .prepare import prepare_case
from .runner import Evaluator


def main():
    p = argparse.ArgumentParser(description='English Wheel calibration CLI')
    p.add_argument('action', choices=['prepare', 'evaluate'])
    p.add_argument('--config', default='calibration/configs/run1.json')
    p.add_argument('--executable', help='Solver binary override')
    p.add_argument('--parameters', help='JSON file mapping physical parameter names to values')
    p.add_argument('--scan', help='Raw scan mesh (.stl/.vtp) override for prepare')
    p.add_argument('--case', help='Case ID filter for prepare')
    p.add_argument('--output', help='Output directory')
    args = p.parse_args()

    c = load_config(resolve(args.config))
    if args.executable:
        c['solver']['executable'] = args.executable
    if args.output:
        c['output_dir'] = args.output

    if args.action == 'prepare':
        cases = [case for case in c['cases'] if not args.case or case['id'] == args.case]
        if not cases:
            raise ValueError(f"Case '{args.case}' not found in configuration")
        if args.scan and len(cases) > 1:
            raise ValueError('--scan applies to a single case; pass --case <id> to select one')
        metas = []
        for case in cases:
            case_cfg = dict(case)
            if args.scan:
                case_cfg['scan'] = args.scan
            if not case_cfg.get('scan'):
                raise ValueError(f"Case '{case_cfg['id']}' has no 'scan' path; pass --scan <raw.stl>")
            metas.append(prepare_case(c, case_cfg))
        print(json.dumps(metas[0] if len(metas) == 1 else metas, indent=2))
        return 0

    values = json.loads(Path(args.parameters).read_text()) if args.parameters else initial_parameters(c)
    rec = Evaluator(c).evaluate_parameters(values)
    print(json.dumps(rec, indent=2))
    return 0 if rec.get('valid') else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(1)
