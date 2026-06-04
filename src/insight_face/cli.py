from __future__ import annotations

import argparse
import csv
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class MatchResult:
    source_path: Path
    copied_path: Path
    best_score: float
    matched_faces: int
    face_boxes: str
    copy_status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find photos containing a target person from a local directory."
    )
    parser.add_argument("--photos-dir", required=True, type=Path, help="Directory to scan.")
    parser.add_argument(
        "--refs-dir",
        required=True,
        type=Path,
        help="Directory containing reference photos of the target person.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Cosine similarity threshold for a match. Default: 0.45",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
        help="ONNX Runtime providers. Default: CPUExecutionProvider",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(640, 640),
        help="Detection input size. Default: 640 640",
    )
    return parser.parse_args()


def validate_inputs(photos_dir: Path, refs_dir: Path) -> None:
    if not photos_dir.is_dir():
        raise SystemExit(f"--photos-dir does not exist or is not a directory: {photos_dir}")
    if not refs_dir.is_dir():
        raise SystemExit(f"--refs-dir does not exist or is not a directory: {refs_dir}")


def collect_images(directory: Path, exclude_dirs: set[Path] | None = None) -> list[Path]:
    exclude_dirs = {path.resolve() for path in (exclude_dirs or set())}
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not any(parent.resolve() in exclude_dirs for parent in path.parents)
    )


def load_image(image_path: Path) -> np.ndarray | None:
    try:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            array = np.array(rgb)
    except (UnidentifiedImageError, OSError):
        return None
    return array[:, :, ::-1]


def build_app(det_size: tuple[int, int], providers: list[str]) -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    ctx_id = -1 if providers == ["CPUExecutionProvider"] else 0
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise ValueError("Encountered zero-norm embedding.")
    return embedding / norm


def build_reference_embedding(app: FaceAnalysis, refs_dir: Path) -> np.ndarray:
    reference_images = collect_images(refs_dir, exclude_dirs={refs_dir / "matches"})
    if not reference_images:
        raise SystemExit(f"No reference images found in: {refs_dir}")

    embeddings: list[np.ndarray] = []
    for image_path in reference_images:
        image = load_image(image_path)
        if image is None:
            print(f"Skipping unreadable reference image: {image_path}", file=sys.stderr)
            continue
        faces = app.get(image)
        if not faces:
            print(f"No face found in reference image: {image_path}", file=sys.stderr)
            continue

        # Reference images should contain the target prominently. Use the largest face.
        face = max(faces, key=lambda item: face_area(item.bbox))
        embeddings.append(normalize_embedding(face.embedding))

    if not embeddings:
        raise SystemExit("No usable faces found in the reference directory.")

    mean_embedding = np.mean(np.stack(embeddings), axis=0)
    return normalize_embedding(mean_embedding)


def face_area(bbox: np.ndarray) -> float:
    left, top, right, bottom = bbox
    return max(float(right - left), 0.0) * max(float(bottom - top), 0.0)


def similarity(target_embedding: np.ndarray, candidate_embedding: np.ndarray) -> float:
    candidate = normalize_embedding(candidate_embedding)
    return float(np.dot(target_embedding, candidate))


def format_boxes(boxes: list[np.ndarray]) -> str:
    serialized = []
    for bbox in boxes:
        coords = [int(round(value)) for value in bbox.tolist()]
        serialized.append(",".join(map(str, coords)))
    return ";".join(serialized)


def copy_photo(source_path: Path, destination_root: Path, photos_dir: Path) -> tuple[Path, str]:
    relative_path = source_path.relative_to(photos_dir)
    destination_path = destination_root / relative_path
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if destination_path.exists():
        return destination_path, "skipped_existing"
    shutil.copy2(source_path, destination_path)
    return destination_path, "copied"


def scan_photos(
    app: FaceAnalysis,
    photos_dir: Path,
    refs_dir: Path,
    target_embedding: np.ndarray,
    threshold: float,
    matched_photos_dir: Path,
) -> tuple[list[MatchResult], int]:
    photos = collect_images(photos_dir, exclude_dirs={refs_dir})
    results: list[MatchResult] = []
    unreadable_count = 0

    for photo_path in photos:
        image = load_image(photo_path)
        if image is None:
            unreadable_count += 1
            print(f"Skipping unreadable photo: {photo_path}", file=sys.stderr)
            continue

        faces = app.get(image)
        if not faces:
            continue

        matched_boxes: list[np.ndarray] = []
        best_score = -1.0
        for face in faces:
            score = similarity(target_embedding, face.embedding)
            if score > best_score:
                best_score = score
            if score >= threshold:
                matched_boxes.append(face.bbox)

        if not matched_boxes:
            continue

        copied_path, copy_status = copy_photo(photo_path, matched_photos_dir, photos_dir)
        results.append(
            MatchResult(
                source_path=photo_path,
                copied_path=copied_path,
                best_score=best_score,
                matched_faces=len(matched_boxes),
                face_boxes=format_boxes(matched_boxes),
                copy_status=copy_status,
            )
        )

    return results, unreadable_count


def write_results_csv(csv_path: Path, results: list[MatchResult]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source_path",
                "copied_path",
                "best_score",
                "matched_faces",
                "face_boxes",
                "copy_status",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    str(result.source_path),
                    str(result.copied_path),
                    f"{result.best_score:.6f}",
                    result.matched_faces,
                    result.face_boxes,
                    result.copy_status,
                ]
            )


def create_run_directory(refs_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_dir = refs_dir / "matches"
    for index in range(1000):
        suffix = "" if index == 0 else f"-{index}"
        run_dir = base_dir / f"{timestamp}{suffix}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue
    raise SystemExit("Could not create a unique output directory under refs_dir/matches.")


def main() -> None:
    args = parse_args()
    validate_inputs(args.photos_dir, args.refs_dir)

    app = build_app(tuple(args.det_size), args.providers)
    target_embedding = build_reference_embedding(app, args.refs_dir)

    run_dir = create_run_directory(args.refs_dir)
    matched_photos_dir = run_dir / "matched_photos"
    csv_path = run_dir / "results.csv"

    results, unreadable_count = scan_photos(
        app=app,
        photos_dir=args.photos_dir,
        refs_dir=args.refs_dir,
        target_embedding=target_embedding,
        threshold=args.threshold,
        matched_photos_dir=matched_photos_dir,
    )
    write_results_csv(csv_path, results)

    print(f"Run directory: {run_dir}")
    print(f"Matched photos: {len(results)}")
    print(f"Unreadable photos skipped: {unreadable_count}")
    print(f"CSV written to: {csv_path}")


if __name__ == "__main__":
    main()
