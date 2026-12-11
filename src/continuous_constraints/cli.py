"""Set numerical-library threads before importing NumPy; thin CLI only."""
import argparse
import os
from pathlib import Path
import tomllib


def main() -> None:
    parser = argparse.ArgumentParser(description='Affine-Gaussian frozen-FM controls; CPU only.')
    parser.add_argument('command',choices=['check-config','smoke','run','train','angles','check-angle-config'],
                        help='validate only, tiny plumbing smoke, or configured experiment')
    parser.add_argument('--config',type=Path,default=None)
    parser.add_argument('--output',type=Path,default=Path('local/runs'))
    parser.add_argument('--checkpoint',type=Path,help='frozen trained checkpoint for run only')
    parser.add_argument('--threads',type=int,help='override BLAS/OpenMP threads')
    parser.add_argument('--batch',type=int,help='override oracle/projection batch size')
    parser.add_argument('--seed',type=int,help='override master seed')
    parser.add_argument('--dtype',choices=['float32','float64'])
    parser.add_argument('--device',choices=['cpu'])
    args = parser.parse_args()
    try:
        # Resolve thread count without triggering a NumPy import.
        config_path = args.config or Path('configs/train_gaussian2d.toml' if args.command=='train' else 'configs/pilot_gaussian2d.toml')
        if args.config is None and args.command in ('angles','check-angle-config'):
            config_path = Path('configs/angle_gaussian4d.toml')
        raw = tomllib.loads(config_path.read_text())
        threads = args.threads if args.threads is not None else raw.get('threads',1)
        if type(threads) is not int or threads < 1:
            raise ValueError('threads must be a positive integer')
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
            os.environ[key] = str(threads)
        os.environ.setdefault('MPLCONFIGDIR',str(Path('local/cache/matplotlib').resolve()))
        from dataclasses import asdict, replace
        import json
        from .pilot import load_config, run, smoke_config
        root = Path(__file__).resolve().parents[2]
        if args.command in ('angles','check-angle-config'):
            from .angle_study import load_angle_config, run_angles
            config = load_angle_config(config_path)
        elif args.command == 'train':
            from .training import load_training_config, train
            config = load_training_config(config_path)
        else:
            config = load_config(config_path)
        overrides = {key:getattr(args,key) for key in ['threads','batch','seed','dtype','device'] if getattr(args,key) is not None}
        config = replace(config,**overrides).validate()
        if args.command in ('angles','check-angle-config'):
            if args.command == 'check-angle-config':
                if args.checkpoint:
                    raise ValueError('--checkpoint requires an inference command')
                print(json.dumps(asdict(config),indent=2))
                return
            path = run_angles(config,args.output,root,args.checkpoint)
            print(f'angles complete: {path}')
            return
        if args.command == 'train':
            if args.checkpoint:
                raise ValueError('--checkpoint is an inference input, not a training option')
            path = train(config,args.output,root)
            print(f'train complete: {path}')
            return
        if args.checkpoint and args.command != 'run':
            raise ValueError('--checkpoint requires run')
        if args.command == 'check-config':
            print(json.dumps(asdict(config),indent=2))
            return
        if args.command == 'smoke':
            config = smoke_config(config)
        root = Path(__file__).resolve().parents[2]
        path = run(config,args.output,root,smoke=args.command=='smoke',checkpoint=args.checkpoint)
        print(f'{args.command} complete: {path}')
    except (ValueError,TypeError,OSError) as exc:
        parser.exit(2,f'error: {exc}\n')


if __name__ == '__main__':
    main()
