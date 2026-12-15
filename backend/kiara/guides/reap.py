"""Operator CLI for the pipeline-asset reaper: `python -m kiara.guides.reap [--execute]`.

Dry-run by default — the report names every orphaned pipeline asset and nothing moves.
`--execute` performs the removal. See `asset_store.reap_pipeline_orphans` for the safety
contract."""

import argparse
import json
import logging

from kiara.guides.asset_store import reap_pipeline_orphans


def main() -> None:
    parser = argparse.ArgumentParser(description="Reap orphaned pipeline store assets.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually remove the orphans (default: dry-run report only)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(reap_pipeline_orphans(dry_run=not args.execute), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
