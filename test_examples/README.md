# LiveAV-Bench tape folders

Put downloaded tape folders in this directory for manual runs:

```bash
liveav_bench download --source=<archive> --tapes_dir=test_examples
```

Each tape is one folder named after its tape id:

```text
test_examples/
  <tape_id>/
    expectations.json  # tape duration and expectations
    input.mp4          # video
    input.wav          # user audio
```

See `FORMATS.md` at the repository root for the exact fields.

The tape folders are not part of this repository. `.gitignore` here keeps
everything except this README out of Git.
