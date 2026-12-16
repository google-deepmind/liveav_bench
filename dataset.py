# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Loading LiveAV-Bench tapes and writing manifests and JSON files."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
import os
import tempfile
from typing import Any

from liveav_bench import schemas
from liveav_bench import validation

_CHUNK_BYTES = 1 << 20


def read_json(path: str) -> Any:
  """Returns the parsed JSON content of the file at `path`."""
  with open(path, "rt", encoding="utf-8") as f:
    return json.load(f)


def write_json_atomic(path: str, payload: Any) -> None:
  """Writes `payload` as JSON to `path` via a temporary file and a rename."""
  parent = os.path.dirname(os.path.abspath(path))
  os.makedirs(parent, exist_ok=True)
  fd, tmp_path = tempfile.mkstemp(
      prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent
  )
  try:
    with os.fdopen(fd, "wt", encoding="utf-8") as f:
      json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
      f.write("\n")
    os.replace(tmp_path, path)
  except BaseException:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
    raise


def file_sha256(path: str) -> str:
  """Returns the SHA-256 hex digest of the file at `path`."""
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(_CHUNK_BYTES), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _load_valid_tape(tape_dir: str) -> schemas.Tape:
  return schemas.Tape.from_dict(
      read_json(os.path.join(tape_dir, schemas.EXPECTATIONS_FILENAME)),
      tape_dir=tape_dir,
  )


def load_tape_from_dir(
    tape_dir: str, *, check_media: bool = True
) -> schemas.Tape:
  """Validates and loads one `<tapes_dir>/<tape_id>/` folder (FORMATS.md)."""
  tape_id = os.path.basename(os.path.normpath(tape_dir))
  validation.raise_if_invalid(
      {tape_id: validation.tape_dir_errors(tape_dir, check_media=check_media)},
      "tape folder",
  )
  return _load_valid_tape(tape_dir)


def load_tapes(
    tapes_dir: str,
    tape_ids: Iterable[str] | None = None,
    *,
    check_media: bool = True,
) -> list[schemas.Tape]:
  """Validates and loads tape folders under `tapes_dir`, sorted by tape id."""
  wanted = None if tape_ids is None else sorted(set(tape_ids))
  problems = validation.validate_tapes_dir(
      tapes_dir, wanted, check_media=check_media
  )
  validation.raise_if_invalid(problems, f"tape folders in {tapes_dir}")
  if wanted is None:
    wanted = validation.list_subdirs(tapes_dir)
  return [
      _load_valid_tape(os.path.join(tapes_dir, tape_id)) for tape_id in wanted
  ]


def manifest_entry(tape_dir: str) -> dict[str, Any]:
  """Returns the `manifest.json` entry (with per-file SHA-256s) for a tape."""
  tape = load_tape_from_dir(tape_dir)
  files = {}
  for name in sorted(os.listdir(tape_dir)):
    if name.startswith("."):
      continue
    path = os.path.join(tape_dir, name)
    if not os.path.isfile(path):
      continue
    files[name] = {
        "bytes": os.path.getsize(path),
        "sha256": file_sha256(path),
    }
  return {
      "tape_id": tape.tape_id,
      "duration_s": tape.duration_s,
      "n_expectations": len(tape.expectations),
      "files": files,
  }


def write_manifest(tapes_dir: str, entries: Sequence[Mapping[str, Any]]) -> str:
  """Writes `<tapes_dir>/manifest.json` with `entries` sorted by tape id."""
  path = os.path.join(tapes_dir, schemas.MANIFEST_FILENAME)
  write_json_atomic(
      path,
      {
          "format_version": schemas.FORMAT_VERSION,
          "tapes": sorted(entries, key=lambda e: e["tape_id"]),
      },
  )
  return path
