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
  --providers CPUExecutionProvider
```

## Output

Each run creates a timestamped directory under `refs_dir/matches/`:

- `results.csv`
- `matched_photos/`

The original photos are never modified.

Runtime logs are written to `./logs/` under the directory where you launch the command.
