# insight-face

Local command-line tool for finding photos that contain a target person.

## Requirements

- `uv`
- Python `3.12`

## Usage

Install dependencies:

```bash
uv sync
```

Run:

```bash
uv run insight-face \
  --photos-dir /path/to/photos \
  --refs-dir /path/to/reference_person
```

Optional arguments:

```bash
uv run insight-face \
  --photos-dir /path/to/photos \
  --refs-dir /path/to/reference_person \
  --threshold 0.45 \
  --providers CPUExecutionProvider \
  --max-image-size 1600 \
  --det-size 480 480
```

## Output

Each run creates a timestamped directory under `refs_dir/matches/`:

- `results.csv`
- `matched_photos/`

The original photos are never modified.

Runtime logs are written to `./logs/` under the directory where you launch the command.

## Performance Notes

- Images are resized before detection so the longest edge is at most `1600` pixels by default.
- The default detection size is `480x480` for better throughput on large photo sets.
- Provider selection is automatic by default and prefers `CoreMLExecutionProvider` on macOS when available, otherwise it falls back to `CPUExecutionProvider`.
