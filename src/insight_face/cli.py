from __future__ import annotations

import argparse
import csv
import faulthandler
import logging
import shutil
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LOGGER = logging.getLogger("insight_face")
FAULT_LOG_HANDLE = None


@dataclass
class MatchResult:
    source_path: Path
    copied_path: Path
    best_score: float
    matched_faces: int
    face_boxes: str
    copy_status: str


def configure_logging() -> Path:
    global FAULT_LOG_HANDLE

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logs_dir = Path.cwd() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"insight-face-{timestamp}.log"

    FAULT_LOG_HANDLE = log_path.open("a", encoding="utf-8", buffering=1)

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

    file_handler = logging.StreamHandler(FAULT_LOG_HANDLE)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)

    logging.captureWarnings(True)
    warning_logger = logging.getLogger("py.warnings")
    warning_logger.handlers.clear()
    warning_logger.setLevel(logging.WARNING)
    warning_logger.propagate = False
    warning_handler = logging.StreamHandler(FAULT_LOG_HANDLE)
    warning_handler.setFormatter(formatter)
    warning_logger.addHandler(warning_handler)

    warnings.simplefilter("default")
    faulthandler.enable(file=FAULT_LOG_HANDLE, all_threads=True)
    LOGGER.info("Logging to %s", log_path)
    return log_path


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
        default=None,
        help=(
            "ONNX Runtime providers. Defaults to automatic selection, preferring "
            "CoreMLExecutionProvider on macOS when available."
        ),
    )
    parser.add_argument(
        "--det-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(480, 480),
        help="Detection input size. Default: 480 480",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=1600,
        help=(
            "Resize images before detection so the longest edge is at most this size. "
            "Use 0 to disable resizing. Default: 1600"
        ),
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


def load_image(image_path: Path, max_image_size: int) -> np.ndarray | None:
    try:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            rgb = resize_image_if_needed(rgb, max_image_size)
            array = np.array(rgb)
    except (UnidentifiedImageError, OSError):
        return None
    return array[:, :, ::-1]


def resize_image_if_needed(image: Image.Image, max_image_size: int) -> Image.Image:
    if max_image_size <= 0:
        return image

    width, height = image.size
    longest_edge = max(width, height)
    if longest_edge <= max_image_size:
        return image

    scale = max_image_size / longest_edge
    resized = image.resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        Image.Resampling.LANCZOS,
    )
    LOGGER.debug(
        "Resized image from %sx%s to %sx%s",
        width,
        height,
        resized.size[0],
        resized.size[1],
    )
    return resized


def resolve_providers(requested_providers: list[str] | None) -> list[str]:
    if requested_providers:
        LOGGER.info("Using user-specified ONNX Runtime providers: %s", requested_providers)
        return requested_providers

    available_providers = ort.get_available_providers()
    LOGGER.info("Available ONNX Runtime providers: %s", available_providers)
    preferred_order = [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [provider for provider in preferred_order if provider in available_providers]
    if not selected:
        raise SystemExit(
            f"No supported ONNX Runtime providers available. Found: {available_providers}"
        )

    LOGGER.info(
        "Auto-selected ONNX Runtime providers: %s (available=%s)",
        selected,
        available_providers,
    )
    return selected


def build_app(det_size: tuple[int, int], providers: list[str]) -> FaceAnalysis:
    LOGGER.info("Initializing InsightFace with providers=%s det_size=%s", providers, det_size)
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    ctx_id = -1 if providers == ["CPUExecutionProvider"] else 0
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    log_model_providers(app)
    return app


def log_model_providers(app: FaceAnalysis) -> None:
    models = getattr(app, "models", {})
    if not models:
        LOGGER.warning("InsightFace did not expose model provider details.")
        return

    for model_name, model in models.items():
        session = getattr(model, "session", None)
        if session is None:
            LOGGER.info("Model '%s' does not expose an ONNX Runtime session.", model_name)
            continue

        try:
            active_providers = session.get_providers()
        except Exception:
            LOGGER.exception("Could not read providers for model '%s'", model_name)
            continue

        LOGGER.info("Model '%s' active providers: %s", model_name, active_providers)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise ValueError("Encountered zero-norm embedding.")
    return embedding / norm


def build_reference_embedding(
    app: FaceAnalysis, refs_dir: Path, max_image_size: int
) -> np.ndarray:
    reference_images = collect_images(refs_dir, exclude_dirs={refs_dir / "matches"})
    LOGGER.info("Found %d reference images in %s", len(reference_images), refs_dir)
    if not reference_images:
        raise SystemExit(f"No reference images found in: {refs_dir}")

    embeddings: list[np.ndarray] = []
    for image_path in reference_images:
        image = load_image(image_path, max_image_size)
        if image is None:
            LOGGER.warning("Skipping unreadable reference image: %s", image_path)
            continue
        faces = app.get(image)
        if not faces:
            LOGGER.warning("No face found in reference image: %s", image_path)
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
    max_image_size: int,
) -> tuple[list[MatchResult], int]:
    photos = collect_images(photos_dir, exclude_dirs={refs_dir})
    LOGGER.info("Found %d candidate photos in %s", len(photos), photos_dir)
    results: list[MatchResult] = []
    unreadable_count = 0

    for index, photo_path in enumerate(photos, start=1):
        if index == 1 or index % 25 == 0:
            LOGGER.info("Processing photo %d/%d: %s", index, len(photos), photo_path)
        image = load_image(photo_path, max_image_size)
        if image is None:
            unreadable_count += 1
            LOGGER.warning("Skipping unreadable photo: %s", photo_path)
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
        LOGGER.info(
            "Matched photo: source=%s score=%.4f faces=%d copy_status=%s",
            photo_path,
            best_score,
            len(matched_boxes),
            copy_status,
        )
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
    log_path = configure_logging()
    args = parse_args()
    providers = resolve_providers(args.providers)
    LOGGER.info(
        "Starting run with photos_dir=%s refs_dir=%s threshold=%s providers=%s det_size=%s max_image_size=%s cwd=%s",
        args.photos_dir,
        args.refs_dir,
        args.threshold,
        providers,
        tuple(args.det_size),
        args.max_image_size,
        Path.cwd(),
    )
    validate_inputs(args.photos_dir, args.refs_dir)

    app = build_app(tuple(args.det_size), providers)
    target_embedding = build_reference_embedding(app, args.refs_dir, args.max_image_size)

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
        max_image_size=args.max_image_size,
    )
    write_results_csv(csv_path, results)

    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info("Matched photos: %d", len(results))
    LOGGER.info("Unreadable photos skipped: %d", unreadable_count)
    LOGGER.info("CSV written to: %s", csv_path)
    LOGGER.info("Run complete. Log file: %s", log_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception("Unhandled exception during execution")
        raise
    finally:
        if FAULT_LOG_HANDLE is not None:
            faulthandler.disable()
            FAULT_LOG_HANDLE.flush()
            FAULT_LOG_HANDLE.close()
        logging.shutdown()
