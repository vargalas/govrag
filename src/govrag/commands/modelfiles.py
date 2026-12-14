"""``govrag modelfiles``: fetch the model files into the volume, and check them (D6.1-18).

The jobs that run these commands load no setting of the application (D6.1-09): their arguments
and the manifest are everything they read.
"""

from __future__ import annotations

import argparse

from govrag import modelfiles
from govrag.cli import CommandError


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "modelfiles", help="the package's model files: fetch them into the volume, and check them"
    )
    actions = parser.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    fetch = actions.add_parser(
        "fetch",
        help="copy the files from the seed folder or download them, check their hash, stamp them",
    )
    modelfiles.add_fetch_arguments(fetch)
    fetch.set_defaults(func=_fetch)
    verify = actions.add_parser(
        "verify", help="check that every file is there with its size and stamp (--full: its hash)"
    )
    modelfiles.add_verify_arguments(verify)
    verify.set_defaults(func=_verify)


def _load(path: str) -> list[modelfiles.ModelFile]:
    try:
        return modelfiles.load_manifest(path)
    except modelfiles.ManifestError as error:
        raise CommandError(str(error)) from None


def _fetch(args: argparse.Namespace) -> int:
    files = _load(args.manifest)
    return modelfiles.fetch(args.models_dir, files, seed_dir=args.seed_dir, no_seed=args.no_seed)


def _verify(args: argparse.Namespace) -> int:
    files = _load(args.manifest)
    return modelfiles.verify(args.models_dir, files, full=args.full)
