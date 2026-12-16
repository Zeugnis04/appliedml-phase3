"""Validation-only text diagnostic using the supplied Phase 3 training workbook.

This script uses the Python standard library. It excludes the workbook's action
label, clip names, and remarks from model inputs. It is not a submission model.
"""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "source" / "train_clip_text_annotations.xlsx"
AUDIT = ROOT / "dataset_audit.csv"
CLASSES = (
    "install_caster_wheel",
    "erect_scaffold_frames",
    "install_cross_braces",
    "install_platform_planks",
    "remove_platform_planks",
    "remove_cross_braces",
    "dismantle_scaffold_frames",
    "remove_caster_wheels",
)
TEXT_COLUMNS = ("Event Title", "Perception", "Comprehension", "Intention", "Prediction")
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    table = []
    for row in root.findall(".//x:sheetData/x:row", NS):
        fields = {}
        for cell in row.findall("x:c", NS):
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
            inline = cell.find("x:is", NS)
            value = cell.find("x:v", NS)
            fields[column] = (
                "".join(inline.itertext()) if inline is not None
                else value.text if value is not None and value.text is not None
                else ""
            )
        table.append(fields)
    headers = table[0]
    return [{headers.get(col, ""): value for col, value in row.items()}
            for row in table[1:]]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def split_ids(audit: list[dict[str, str]]) -> set[str]:
    rng = random.Random(42)
    validation = set()
    for action in CLASSES:
        ids = sorted(row["sample_id"] for row in audit
                     if row["split"] == "train" and row["action"] == action)
        rng.shuffle(ids)
        validation.update(ids[:max(1, round(len(ids) * 0.2))])
    return validation


def evaluate(records, train_ids: set[str], validation_ids: set[str], columns):
    fit = [record for record in records if record["id"] in train_ids]
    validation = [record for record in records if record["id"] in validation_ids]
    class_docs = Counter(record["label"] for record in fit)
    token_counts = {action: Counter() for action in CLASSES}
    total_tokens = Counter()
    vocabulary = set()
    for record in fit:
        tokens = tokenize(" ".join(record[col] for col in columns))
        token_counts[record["label"]].update(tokens)
        total_tokens[record["label"]] += len(tokens)
        vocabulary.update(tokens)
    confusion = {actual: Counter() for actual in CLASSES}
    predictions = []
    for record in validation:
        tokens = tokenize(" ".join(record[col] for col in columns))
        scores = {}
        for action in CLASSES:
            score = math.log(class_docs[action] / len(fit))
            denominator = total_tokens[action] + len(vocabulary)
            score += sum(math.log((token_counts[action][token] + 1) / denominator)
                         for token in tokens)
            scores[action] = score
        predicted = max(CLASSES, key=lambda action: scores[action])
        confusion[record["label"]][predicted] += 1
        predictions.append({"sample_id": record["id"], "true": record["label"],
                            "predicted": predicted})
    correct = sum(confusion[action][action] for action in CLASSES)
    f1 = []
    for action in CLASSES:
        tp = confusion[action][action]
        fp = sum(confusion[other][action] for other in CLASSES) - tp
        fn = sum(confusion[action].values()) - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"fit_clips": len(fit), "validation_clips": len(validation),
            "correct": correct, "accuracy": correct / len(validation),
            "macro_f1": sum(f1) / len(f1), "columns": columns,
            "predictions": predictions,
            "confusion_matrix": [[confusion[a][p] for p in CLASSES] for a in CLASSES]}


def main() -> None:
    with AUDIT.open(newline="") as handle:
        audit = list(csv.DictReader(handle))
    labels = {row["sample_id"]: row["action"] for row in audit if row["split"] == "train"}
    rows = read_xlsx_rows(WORKBOOK)
    records = []
    for row in rows:
        clip_id = row["Ego clip name"].removeprefix("ego_")
        if clip_id in labels:
            records.append({"id": clip_id, "label": labels[clip_id], **row})
    if len(records) != 208 or len({row["id"] for row in records}) != 208:
        raise ValueError("Training workbook does not match the 208 audited training clips")
    random_validation = split_ids(audit)
    all_ids = set(labels)
    result = {"random_validation_title_only": evaluate(
        records, all_ids - random_validation, random_validation, ("Event Title",)),
        "random_validation_all_narrative": evaluate(
            records, all_ids - random_validation, random_validation, TEXT_COLUMNS)}
    groups = {
        "group_a": {"aanya", "chenghao", "yeongbin"},
        "group_b": {"yuma", "shuang"},
        "group_c": {"zhiqing", "chenghao", "nikolaos"},
    }
    for name, participants in groups.items():
        validation = {record["id"] for record in records
                      if record["id"].split("_")[-2] in participants}
        result[name] = evaluate(records, all_ids - validation, validation, TEXT_COLUMNS)
    output = ROOT / "results" / "text_only_pilot.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    for name, metrics in result.items():
        print(f"{name}: {metrics['correct']}/{metrics['validation_clips']} correct, "
              f"accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
