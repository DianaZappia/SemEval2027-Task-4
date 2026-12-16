import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    PREDICTION_FILE,
    SPLIT_LANGUAGES,
    blind_path,
    load_blind,
    read_json,
)


def validate(path, schema, blind):
    id_field, sentences = load_blind(blind)
    rows = read_json(path)
    identifiers = [row.get(id_field) for row in rows]
    if sorted(map(str, identifiers)) != sorted(identifier for identifier, _ in sentences):
        raise ValueError(f"{path}: sentences do not match {blind}")
    if any(set(row) != {id_field, "prediction"} for row in rows):
        raise ValueError(f"{path}: unexpected fields")
    if any(not row["prediction"].strip() for row in rows):
        raise ValueError(f"{path}: blank predictions")
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("json")),
            "validate",
            "--schema-file",
            str(schema),
            "--document-file",
            str(path),
        ],
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode:
        raise ValueError(f"{path}: rejected by the official schema\n{result.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    split = read_json(args.run_dir / "config.json")["split"]
    schema = args.data_dir / "tools" / "test.system.schema.json"
    included = []
    for language in LANGUAGES:
        path = args.run_dir / language / PREDICTION_FILE
        if path.exists():
            validate(path, schema, blind_path(args.data_dir, split, language))
            included.append((language, path))
    if not included:
        raise ValueError(f"{args.run_dir}: no predictions found")
    output = args.run_dir / "submission.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for language, path in included:
            archive.write(path, f"{language}/{PREDICTION_FILE}")
    missing = [x for x in SPLIT_LANGUAGES[split] if x not in dict(included)]
    print(f"Valid: {output} with {len(included)} languages")
    if missing:
        print(f"Missing languages count as 0: {', '.join(missing)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
