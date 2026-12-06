import argparse
import csv
from pathlib import Path, PurePosixPath
import zipfile


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "SD-198.zip"
OUTPUT_DIR = ROOT / "ProjectML_Kulit"
IMAGE_DIR = OUTPUT_DIR / "images_sd198"
MANIFEST = OUTPUT_DIR / "sd198_4classes.csv"

KEEP_LABELS = {
    "jamur (tinea)": (
        "Tinea_Corporis",
        "Tinea_Cruris",
        "Tinea_Faciale",
        "Tinea_Manus",
        "Tinea_Pedis",
    ),
    "eksim": (
        "Acute_Eczema",
        "Dry_Skin_Eczema",
        "Dyshidrosiform_Eczema",
        "Eczema",
        "Infantile_Atopic_Dermatitis",
        "Nummular_Eczema",
    ),
    "psoriasis": (
        "Psoriasis",
        "Guttate_Psoriasis",
        "Inverse_Psoriasis",
        "Scalp_Psoriasis",
    ),
    "dermatitis seboroik": ("Seborrheic_Dermatitis",),
}


def main():
    parser = argparse.ArgumentParser(
        description="Extract selected SD-198 classes and create the project manifest."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Path to the downloaded SD-198 ZIP archive.",
    )
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(
            f"SD-198 archive not found: {args.archive}. Download it first; see README.md."
        )

    label_to_class = {
        label: class_name
        for class_name, labels in KEEP_LABELS.items()
        for label in labels
    }
    rows = []
    expected_prefix = PurePosixPath("sd-198/images")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if member.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if path.parts[:2] != expected_prefix.parts or len(path.parts) != 4:
                continue

            source_label, filename = path.parts[2], path.name
            class_name = label_to_class.get(source_label)
            if class_name is None:
                continue

            output_path = IMAGE_DIR / class_name / filename
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, output_path.open("wb") as target:
                target.write(source.read())
            rows.append(
                {
                    "path": output_path.relative_to(ROOT).as_posix(),
                    "kelas": class_name,
                    "label_asli": source_label,
                    "filename": filename,
                }
            )

    if not rows:
        raise ValueError(
            "No matching SD-198 images found. Check that the archive has an "
            "'sd-198/images/<class>/<image>' directory structure."
        )

    with MANIFEST.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("path", "kelas", "label_asli", "filename")
        )
        writer.writeheader()
        writer.writerows(rows)

    totals = {}
    for row in rows:
        totals[row["kelas"]] = totals.get(row["kelas"], 0) + 1
    print(f"Manifest saved: {MANIFEST}")
    print(f"Extracted {len(rows)} images")
    for class_name in KEEP_LABELS:
        print(f"{class_name}: {totals.get(class_name, 0)}")


if __name__ == "__main__":
    main()
