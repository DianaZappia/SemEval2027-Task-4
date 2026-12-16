import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT.parent / "parseme-data" / "par-parseme"
RESULTS_DIR = ROOT / "results"
PREDICTION_FILE = "test.system.json"

LANGUAGES = {
    "EL": "Modern Greek",
    "EN": "English",
    "FA": "Persian",
    "FR": "French",
    "HE": "Hebrew",
    "IT": "Italian",
    "JA": "Japanese",
    "KA": "Georgian",
    "LV": "Latvian",
    "PL": "Polish",
    "PT": "Brazilian Portuguese",
    "RO": "Romanian",
    "SL": "Slovene",
    "SV": "Swedish",
    "UK": "Ukrainian",
}
TRAIN_LANGUAGES = [code for code in LANGUAGES if code not in ("EN", "IT")]
SPLIT_LANGUAGES = {
    "train": TRAIN_LANGUAGES,
    "trial": ["EN", "FR"],
    "test": list(LANGUAGES),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def blind_path(data_dir, split, language):
    data_dir = Path(data_dir)
    if split == "trial":
        return data_dir / "trial" / language / "test.blind.json"
    return data_dir / language / f"{split}.blind.json"


def gold_path(data_dir, split, language):
    data_dir = Path(data_dir)
    if split == "trial":
        return data_dir / "trial" / language / "test.json"
    if split == "test":
        return data_dir / language / "test.json"
    return data_dir / language / "train.json"


def load_blind(path):
    rows = read_json(path)
    if not rows:
        raise ValueError(f"{path}: no sentences")
    id_field = "source_sent_id" if "source_sent_id" in rows[0] else "sent_id"
    text_field = "raw_text" if "raw_text" in rows[0] else "text"
    sentences = [(row[id_field], row[text_field]) for row in rows]
    if len({identifier for identifier, _ in sentences}) != len(sentences):
        raise ValueError(f"{path}: duplicate sentence identifiers")
    return id_field, sentences
