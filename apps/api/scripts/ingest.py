from __future__ import annotations

import argparse
from pathlib import Path

from app.ingestion.service import ingest_folder, ingest_path


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest a file or folder into Postgres + Chroma")
    p.add_argument("path", help="Path to file or folder")
    args = p.parse_args()
    path = Path(args.path).expanduser().resolve()

    if path.is_dir():
        ingest_folder(path)
        return
    ingest_path(path)


if __name__ == "__main__":
    main()

