"""
SadakScan - Dataset Utilities Module
====================================
Provides automated discovery, verification, integrity checking, and configuration
for the Pothole Detection dataset (YOLO format).
"""

import os
import sys
import glob
from pathlib import Path
from typing import Dict, Any, List, Optional

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
try:
    import yaml
except ImportError:
    # Lightweight fallback for YAML parsing/dumping if PyYAML is not yet installed
    class _SimpleYaml:
        @staticmethod
        def safe_load(stream):
            if hasattr(stream, "read"):
                text = stream.read()
            else:
                text = str(stream)
            data = {}
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if v.startswith("[") and v.endswith("]"):
                        # parse simple list of strings
                        items = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
                        data[k] = items
                    elif v.isdigit():
                        data[k] = int(v)
                    else:
                        data[k] = v.strip("'\"")
            return data

        @staticmethod
        def dump(data, stream=None, **kwargs):
            lines = []
            for k, v in data.items():
                if isinstance(v, list):
                    items = ", ".join(f"'{x}'" for x in v)
                    lines.append(f"{k}: [{items}]")
                elif isinstance(v, (int, float)):
                    lines.append(f"{k}: {v}")
                else:
                    lines.append(f"{k}: {v}")
            content = "\n".join(lines) + "\n"
            if stream and hasattr(stream, "write"):
                stream.write(content)
                return None
            return content

    yaml = _SimpleYaml()
from PIL import Image


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root(search_dir: str = ".") -> Optional[Path]:
    """
    Recursively scans the workspace to locate the dataset folder containing
    either data.yaml or folders with train/valid/test images and labels.
    """
    search_path = Path(search_dir).resolve()

    # First, look for data.yaml files
    yaml_candidates = list(search_path.rglob("data.yaml"))
    for y_file in yaml_candidates:
        parent_dir = y_file.parent
        # Verify it has train or images subfolder
        if (parent_dir / "train").exists() or (parent_dir / "images").exists():
            return parent_dir

    # Fallback: search for directory containing train/images and train/labels
    for p in search_path.rglob("train"):
        if p.is_dir() and ((p / "images").exists() or (p / "labels").exists()):
            return p.parent

    return None


def inspect_dataset(search_dir: str = ".") -> Dict[str, Any]:
    """
    Comprehensive scanner and integrity validator for the dataset.
    Returns a detailed dictionary describing splits, image counts, label counts,
    class mappings, integrity status, and sample paths.
    """
    root = find_dataset_root(search_dir)
    results: Dict[str, Any] = {
        "found": False,
        "dataset_root": None,
        "yaml_path": None,
        "classes": [],
        "nc": 0,
        "splits": {},
        "total_images": 0,
        "total_labels": 0,
        "is_valid": False,
        "integrity_issues": [],
        "sample_images": [],
    }

    if not root or not root.exists():
        results["integrity_issues"].append("No valid dataset directory found in workspace.")
        return results

    results["found"] = True
    results["dataset_root"] = str(root)

    # Check for data.yaml
    yaml_path = root / "data.yaml"
    if yaml_path.exists():
        results["yaml_path"] = str(yaml_path)
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data_config = yaml.safe_load(f)
            if isinstance(data_config, dict):
                results["classes"] = data_config.get("names", ["pothole"])
                results["nc"] = data_config.get("nc", len(results["classes"]))
        except Exception as e:
            results["integrity_issues"].append(f"Failed to parse data.yaml: {e}")

    if not results["classes"]:
        results["classes"] = ["pothole"]
        results["nc"] = 1

    # Check common splits: train, valid (or val), test
    split_names = [("train", "train"), ("valid", "valid"), ("val", "valid"), ("test", "test")]
    seen_canonical = set()

    for folder_name, canonical in split_names:
        if canonical in seen_canonical:
            continue

        split_dir = root / folder_name
        if not split_dir.exists() or not split_dir.is_dir():
            continue

        seen_canonical.add(canonical)

        # Locate images and labels
        img_dir = split_dir / "images" if (split_dir / "images").exists() else split_dir
        lbl_dir = split_dir / "labels" if (split_dir / "labels").exists() else split_dir

        image_files = [f for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTS]
        label_files = [f for f in lbl_dir.iterdir() if f.is_file() and f.suffix.lower() == ".txt"]

        img_stems = {f.stem: f for f in image_files}
        lbl_stems = {f.stem: f for f in label_files}

        # Check matched vs unlabelled
        matched = set(img_stems.keys()).intersection(set(lbl_stems.keys()))
        unlabelled_images = set(img_stems.keys()) - set(lbl_stems.keys())
        orphaned_labels = set(lbl_stems.keys()) - set(img_stems.keys())

        # Inspect classes and box counts from a sample of label files
        class_instance_counts: Dict[int, int] = {}
        corrupt_labels = 0
        for l_file in label_files[:300]:  # Sample up to 300 for quick scan
            try:
                with open(l_file, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cid = int(parts[0])
                            class_instance_counts[cid] = class_instance_counts.get(cid, 0) + 1
            except Exception:
                corrupt_labels += 1

        results["splits"][canonical] = {
            "image_dir": str(img_dir),
            "label_dir": str(lbl_dir),
            "image_count": len(image_files),
            "label_count": len(label_files),
            "matched_count": len(matched),
            "unlabelled_count": len(unlabelled_images),
            "orphaned_labels_count": len(orphaned_labels),
            "class_instance_sample": class_instance_counts,
        }

        results["total_images"] += len(image_files)
        results["total_labels"] += len(label_files)

        # Collect sample images for UI quick testing
        for img in image_files[:5]:
            results["sample_images"].append(str(img))

    # Test readability of a few images
    corrupt_images = 0
    for img_path in results["sample_images"]:
        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            corrupt_images += 1

    if corrupt_images > 0:
        results["integrity_issues"].append(f"Detected {corrupt_images} unreadable image(s).")

    # Determine validation status
    has_train = "train" in results["splits"] and results["splits"]["train"]["image_count"] > 0
    has_val = "valid" in results["splits"] and results["splits"]["valid"]["image_count"] > 0
    results["is_valid"] = has_train and has_val

    if not has_train:
        results["integrity_issues"].append("Missing training split ('train/images').")
    if not has_val:
        results["integrity_issues"].append("Missing validation split ('valid/images').")

    return results


def format_dataset_summary(info: Dict[str, Any]) -> str:
    """Formats the dataset inspection results into a human-readable markdown report."""
    if not info.get("found"):
        return "❌ **Dataset Not Found:** Could not locate a valid YOLO dataset in the workspace."

    lines = [
        "### 📊 SadakScan Dataset Inspection Summary",
        f"- **Dataset Root:** `{info.get('dataset_root')}`",
        f"- **Configuration File:** `{info.get('yaml_path') or 'Auto-generated'}`",
        f"- **Detected Classes:** {info.get('classes')} (Total: {info.get('nc')})",
        f"- **Total Images:** {info.get('total_images'):,}",
        f"- **Total Annotations:** {info.get('total_labels'):,}",
        f"- **Dataset Status:** {'✅ Valid for Training & Evaluation' if info.get('is_valid') else '⚠️ Incomplete / Issues Found'}",
        "",
        "| Split | Images | Labels | Matched Pairs | Unlabelled Images |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for split_name, s_info in info.get("splits", {}).items():
        lines.append(
            f"| **{split_name.upper()}** | {s_info['image_count']:,} | {s_info['label_count']:,} | "
            f"{s_info['matched_count']:,} | {s_info['unlabelled_count']:,} |"
        )

    if info.get("integrity_issues"):
        lines.append("\n**⚠️ Integrity Issues / Warnings:**")
        for issue in info["integrity_issues"]:
            lines.append(f"- {issue}")

    return "\n".join(lines)


def get_yolo_data_yaml(target_yaml_path: str = "dataset.yaml", search_dir: str = ".") -> str:
    """
    Creates or ensures a valid dataset YAML configuration with absolute paths
    so Ultralytics YOLO can train seamlessly without path resolution errors.
    """
    info = inspect_dataset(search_dir)
    if not info["found"] or not info["is_valid"]:
        raise ValueError("Cannot generate YAML: Dataset is not valid or not found.")

    splits = info["splits"]
    train_images = Path(splits["train"]["image_dir"]).resolve().as_posix()
    val_images = Path(splits["valid"]["image_dir"]).resolve().as_posix()

    yaml_dict = {
        "path": Path(info["dataset_root"]).resolve().as_posix(),
        "train": train_images,
        "val": val_images,
        "nc": info["nc"],
        "names": info["classes"],
    }

    if "test" in splits:
        yaml_dict["test"] = Path(splits["test"]["image_dir"]).resolve().as_posix()

    target_path = Path(target_yaml_path).resolve()
    with open(target_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_dict, f, default_flow_style=False)

    return str(target_path)


if __name__ == "__main__":
    report = inspect_dataset(".")
    print(format_dataset_summary(report))
