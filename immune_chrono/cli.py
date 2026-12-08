"""JSON on stdout, nonzero status on failure. No network, cache, GPU or installation."""
import argparse
import json
import os


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('selftest', help='run deterministic FP64 synthetic gates without project data')
    verify = sub.add_parser('verify-seals', help='recursively verify every WP*_SHA256SUMS.txt in a real directory tree')
    verify.add_argument('--root', required=True); verify.add_argument('--expect', action='append', default=[], metavar='RELATIVE_MANIFEST',
        help='additionally fail if this known manifest is absent (repeatable)')
    args = parser.parse_args(argv)
    try:
        if args.action == 'selftest':
            # Set before importing the numerical runtime; ordinary library imports never change the caller's settings.
            for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
                os.environ[key] = '1'
            from .selftest import run
            result = run()
        else:
            from .seals import verify_seals
            result = verify_seals(args.root, args.expect)
    except (OSError, ValueError, ArithmeticError, AssertionError, ImportError) as e:
        print(json.dumps(dict(command=args.action, passed=False, error=type(e).__name__, detail=str(e)), ensure_ascii=False))
        return 1
    print(json.dumps(dict(command=args.action, **result), ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0
