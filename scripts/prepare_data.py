"""
scripts/prepare_data.py
Builds processed SQuAD 2.0 tables from raw JSON files (downloading them if missing
on a fresh clone). Produces:
  - data/processed/questions_clean.csv
  - data/processed/passages_clean.csv
  - data/processed/questions_clean.jsonl
"""

import argparse
import json
import re
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SQUAD_URLS = {
    "train-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
    "dev-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
}


def download_raw_squad(raw_dir: Path = RAW_DIR) -> None:
    """Download official SQuAD 2.0 JSON files if not already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in SQUAD_URLS.items():
        dest = raw_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[EXISTS] {dest} ({dest.stat().st_size:,} bytes)")
        else:
            print(f"[DOWNLOAD] {filename} from {url} ...")
            urlretrieve(url, dest)
            print(f"[SAVED] {dest} ({dest.stat().st_size:,} bytes)")


def flatten_squad(obj: dict, source_split: str) -> pd.DataFrame:
    """Flatten nested SQuAD 2.0 JSON into one row per question."""
    rows = []
    for article_i, article in enumerate(obj["data"]):
        title = article["title"]
        for paragraph_i, paragraph in enumerate(article["paragraphs"]):
            pid = f"{source_split}_a{article_i}_p{paragraph_i}"
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answers = qa.get("answers", [])
                impossible = bool(qa["is_impossible"])
                first = answers[0] if answers else {}
                rows.append({
                    "source_split": source_split,
                    "article_title": title,
                    "paragraph_id": pid,
                    "question_id": qa["id"],
                    "context": context,
                    "question": qa["question"],
                    "is_impossible": impossible,
                    "is_answerable": not impossible,
                    "answers": answers,
                    "answer_text": first.get("text"),
                    "answer_start": first.get("answer_start"),
                })
    return pd.DataFrame(rows)


def has_valid_answer_annotation(row) -> bool:
    """Check whether at least one annotated answer matches context[start:start+len(text)]."""
    if not row.is_answerable:
        return True
    context = row.context
    for ans in row.answers:
        text = ans.get("text")
        start = ans.get("answer_start")
        if isinstance(text, str) and isinstance(start, int):
            if context[start : start + len(text)] == text:
                return True
    return False


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_processed_data(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    download_if_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw SQuAD 2.0 JSONs, clean, and save processed CSV/JSONL files."""
    if download_if_missing:
        download_raw_squad(raw_dir)
    else:
        for filename in SQUAD_URLS:
            if not (raw_dir / filename).exists():
                raise FileNotFoundError(
                    f"Missing raw SQuAD file: {raw_dir / filename}. "
                    "Run without --no-download to fetch it."
                )

    processed_dir.mkdir(parents=True, exist_ok=True)

    with (raw_dir / "train-v2.0.json").open("r", encoding="utf-8") as f:
        train_json = json.load(f)
    with (raw_dir / "dev-v2.0.json").open("r", encoding="utf-8") as f:
        dev_json = json.load(f)

    train_df = flatten_squad(train_json, "train")
    dev_df = flatten_squad(dev_json, "dev")
    all_df = pd.concat([train_df, dev_df], ignore_index=True)

    invalid = np.logical_or.reduce([
        all_df["question"].isna().to_numpy(),
        all_df["question"].fillna("").str.strip().eq("").to_numpy(),
        all_df["context"].isna().to_numpy(),
        all_df["context"].fillna("").str.strip().eq("").to_numpy(),
        all_df["question_id"].isna().to_numpy(),
    ])
    clean_df = all_df.loc[~invalid].drop_duplicates(subset=["question_id"], keep="first").copy()
    clean_df["answer_annotation_valid"] = clean_df.apply(has_valid_answer_annotation, axis=1)
    clean_df["question_normalized"] = clean_df["question"].map(normalize_text)
    clean_df["context_normalized"] = clean_df["context"].map(normalize_text)

    passages_df = (
        clean_df[["paragraph_id", "article_title", "source_split", "context"]]
        .drop_duplicates(subset=["paragraph_id"])
        .reset_index(drop=True)
    )
    passages_df["passage_length_chars"] = passages_df["context"].str.len()
    passages_df["context_normalized"] = passages_df["context"].map(normalize_text)

    export_questions = clean_df.copy()
    export_questions["answers"] = export_questions["answers"].apply(
        lambda x: json.dumps(x, ensure_ascii=False)
    )
    export_questions.to_csv(processed_dir / "questions_clean.csv", index=False, encoding="utf-8")
    passages_df.to_csv(processed_dir / "passages_clean.csv", index=False, encoding="utf-8")

    with (processed_dir / "questions_clean.jsonl").open("w", encoding="utf-8") as f:
        for row in clean_df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    print(
        f"Built processed tables in {processed_dir}: "
        f"{len(clean_df):,} questions, {len(passages_df):,} unique passages."
    )
    return clean_df, passages_df


def ensure_processed_data(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    """Build processed data only if questions_clean.csv or passages_clean.csv is missing."""
    q_path = processed_dir / "questions_clean.csv"
    p_path = processed_dir / "passages_clean.csv"
    if q_path.exists() and p_path.exists():
        print(f"[EXISTS] {q_path} and {p_path}")
        return
    build_processed_data(raw_dir=raw_dir, processed_dir=processed_dir, download_if_missing=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare processed SQuAD 2.0 CSV/JSONL files.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading raw JSONs if missing.",
    )
    args = parser.parse_args()
    build_processed_data(download_if_missing=not args.no_download)
