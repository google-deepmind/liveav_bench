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

"""Downloads LiveAV-Bench tape folders from an archive (`liveav_bench download`).

`download_tapes(source, tapes_dir)` fetches a `.zip` or `.tar.gz` archive from
an http(s) URL or a local path, optionally checks its SHA-256, unpacks it
safely, moves the tape folders (and `manifest.json`) into `tapes_dir`, and
checks them against FORMATS.md. Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
import dataclasses
import http.client
import lzma
import os
import shutil
import sys
import tarfile
import tempfile
from typing import Any, IO, cast
import urllib.parse
import urllib.request
import zipfile
import zlib

from liveav_bench import dataset
from liveav_bench import schemas
from liveav_bench import validation

# Where the official LiveAV-Bench tape archive will be published. `--source` is
# required until this is set.
OFFICIAL_TAPES_SOURCE: str | None = None
OFFICIAL_TAPES_SHA256: str | None = None

_CHUNK_BYTES = 1 << 20
_DOWNLOAD_TIMEOUT_S = 60.0
_ARCHIVE_FILENAME = "archive"


def _redact_url(source: str) -> str:
  """Strips userinfo, query parameters, and fragments from HTTP(S) URLs."""
  if not _is_url(source):
    return source
  try:
    parsed = urllib.parse.urlsplit(source)
  except ValueError:
    return source
  scheme = source.split("://", 1)[0] if "://" in source else parsed.scheme
  host = parsed.hostname or ""
  if ":" in host and not host.startswith("["):
    host = f"[{host}]"
  netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
  return urllib.parse.urlunsplit((scheme, netloc, parsed.path, "", ""))


class Error(ValueError):
  """Raised when a tape archive cannot be fetched, verified, or unpacked."""


@dataclasses.dataclass(frozen=True)
class DownloadResult:
  """Downloaded tape ids and any FORMATS.md problems (`{}` when all valid)."""

  tapes_dir: str
  tape_ids: list[str]
  problems: dict[str, list[str]]


def _is_url(source: str) -> bool:
  return source.lower().startswith(("http://", "https://"))


def _fetch(source: str, staging_dir: str) -> str:
  """Returns a local path to the archive, downloading it if `source` is a URL."""
  if not _is_url(source):
    if not os.path.isfile(source):
      raise Error(f"Tape archive {source!r} is not a file.")
    return source
  path = os.path.join(staging_dir, _ARCHIVE_FILENAME)
  display_source = _redact_url(source)
  print(f"Downloading {display_source} ...", file=sys.stderr, flush=True)
  try:
    with (
        urllib.request.urlopen(source, timeout=_DOWNLOAD_TIMEOUT_S) as response,
        open(path, "wb") as f,
    ):
      shutil.copyfileobj(response, f, _CHUNK_BYTES)
      remaining = response.length
  except (OSError, http.client.HTTPException, ValueError) as e:
    raise Error(f"Could not download {display_source}: {e}") from e
  if remaining:
    raise Error(
        f"Incomplete download from {display_source}: {remaining} bytes"
        " remaining."
    )
  return path


def _check_sha256(path: str, expected: str) -> None:
  """Raises `Error` unless the file at `path` has SHA-256 `expected`."""
  actual = dataset.file_sha256(path)
  if actual != expected.strip().lower():
    raise Error(
        f"SHA-256 mismatch: expected {expected}, got {actual}. The archive may"
        " be corrupt or a different version."
    )


def _safe_member_path(root: str, name: str) -> str:
  """Returns where `name` unpacks under `root`, rejecting traversal paths."""
  parts = name.replace("\\", "/").split("/")
  if "\x00" in name or not parts[0] or ":" in name or ".." in parts:
    raise Error(f"Unsafe path in tape archive: {name!r}.")
  return os.path.join(root, *parts)


def _write_member(path: str, source: IO[bytes]) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "wb") as f:
    shutil.copyfileobj(source, f, _CHUNK_BYTES)


def _zip_is_symlink(info: zipfile.ZipInfo) -> bool:
  # Unix file mode lives in the high 16 bits; 0o120000 is a symlink.
  return (info.external_attr >> 16) & 0o170000 == 0o120000


def _extract_zip(archive: zipfile.ZipFile, root: str) -> None:
  """Extracts regular files and folders only; links are rejected."""
  for info in archive.infolist():
    if _zip_is_symlink(info):
      raise Error(f"Symlink in tape archive: {info.filename!r}.")
    path = _safe_member_path(root, info.filename)
    if info.is_dir():
      os.makedirs(path, exist_ok=True)
      continue
    with archive.open(info) as member:
      _write_member(path, member)


def _extract_tar(archive: tarfile.TarFile, root: str) -> None:
  """Extracts regular files and folders only; links and devices are rejected."""
  for member in archive:
    path = _safe_member_path(root, member.name)
    if member.isdir():
      os.makedirs(path, exist_ok=True)
    elif member.isfile():
      with cast(IO[bytes], archive.extractfile(member)) as extracted:
        _write_member(path, extracted)
    else:
      raise Error(
          f"Tape archive entry {member.name!r} is not a regular file or folder"
          " (links are not allowed)."
      )


def _extract(archive_path: str, root: str) -> None:
  """Unpacks a .zip or .tar(.gz) archive into `root` after safety checks."""
  try:
    if zipfile.is_zipfile(archive_path):
      with zipfile.ZipFile(archive_path) as archive:
        _extract_zip(archive, root)
    elif tarfile.is_tarfile(archive_path):
      with tarfile.open(archive_path) as archive:
        _extract_tar(archive, root)
    else:
      raise Error(
          f"{archive_path!r} is not a .zip or .tar.gz archive of tape folders."
      )
  except (
      zipfile.BadZipFile,
      tarfile.TarError,
      EOFError,
      lzma.LZMAError,
      zlib.error,
      OSError,
      RuntimeError,
  ) as e:
    raise Error(f"Could not unpack {archive_path!r}: {e}") from e


def _tape_root(extracted: str) -> str:
  """Unwraps a single top-level wrapper folder (if not itself a tape folder)."""
  entries = [
      name
      for name in os.listdir(extracted)
      if not name.startswith(".") and name != "__MACOSX"
  ]
  if len(entries) == 1:
    only = os.path.join(extracted, entries[0])
    if os.path.isdir(only) and not os.path.exists(
        os.path.join(only, schemas.EXPECTATIONS_FILENAME)
    ):
      return only
  return extracted


def _move_tape_folders(tape_root: str, tapes_dir: str) -> list[str]:
  """Moves every folder in `tape_root` into `tapes_dir`; never overwrites."""
  tape_ids = validation.list_subdirs(tape_root)
  if not tape_ids:
    raise Error("The tape archive has no tape folders.")
  existing = [
      tape_id
      for tape_id in tape_ids
      if os.path.lexists(os.path.join(tapes_dir, tape_id))
  ]
  if existing:
    raise Error(
        f"{len(existing)} tape folders already exist in {tapes_dir} (e.g."
        f" {existing[0]!r}); delete them or pick another tapes directory."
    )
  for tape_id in tape_ids:
    os.replace(
        os.path.join(tape_root, tape_id), os.path.join(tapes_dir, tape_id)
    )
  return tape_ids


def _manifest_entries(root: str) -> list[Mapping[str, Any]]:
  """Returns validated `manifest.json` tape entries in `root`, or `[]`."""
  path = os.path.join(root, schemas.MANIFEST_FILENAME)
  if not os.path.lexists(path):
    return []
  problems = validation.validate_tapes_dir(root, ())
  if problems:
    detail = "; ".join(problems[schemas.MANIFEST_FILENAME])
    raise Error(f"Invalid {schemas.MANIFEST_FILENAME} in {root}: {detail}")
  return dataset.read_json(path)["tapes"]


@contextlib.contextmanager
def _staging_dir(tapes_dir: str) -> Iterator[str]:
  """Yields a temporary folder inside `tapes_dir`, so moves are renames."""
  try:
    os.makedirs(tapes_dir, exist_ok=True)
    path = tempfile.mkdtemp(prefix=".liveav_bench_download_", dir=tapes_dir)
  except OSError as e:
    raise Error(f"Could not create tapes directory {tapes_dir!r}: {e}") from e
  try:
    yield path
  finally:
    shutil.rmtree(path, ignore_errors=True)


def download_tapes(
    source: str | None,
    tapes_dir: str,
    *,
    sha256: str | None = None,
) -> DownloadResult:
  """Fetches a `.zip` or `.tar.gz` tape archive and unpacks it to `tapes_dir`."""
  if source is None:
    source = OFFICIAL_TAPES_SOURCE
    if sha256 is None:
      sha256 = OFFICIAL_TAPES_SHA256
  if source is None:
    raise Error(
        "No tape source given. The official LiveAV-Bench tape archive location"
        " is not published yet; pass --source=<URL or path to a"
        " .zip/.tar.gz>."
    )
  with _staging_dir(tapes_dir) as staging:
    archive_path = _fetch(source, staging)
    if sha256 is not None:
      _check_sha256(archive_path, sha256)
    extracted = os.path.join(staging, "extracted")
    os.makedirs(extracted)
    _extract(archive_path, extracted)
    tape_root = _tape_root(extracted)
    if os.path.lexists(os.path.join(tape_root, schemas.MANIFEST_FILENAME)):
      merged = _manifest_entries(tapes_dir) + _manifest_entries(tape_root)
    else:
      merged = None
    tape_ids = _move_tape_folders(tape_root, tapes_dir)
    if merged is not None:
      by_id = {entry["tape_id"]: entry for entry in merged}
      dataset.write_manifest(tapes_dir, list(by_id.values()))
  return DownloadResult(
      tapes_dir=tapes_dir,
      tape_ids=tape_ids,
      problems=validation.validate_tapes_dir(tapes_dir, tape_ids),
  )
