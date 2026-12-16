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

"""Tests for downloading and unpacking tape archives."""

from collections.abc import Iterator
import contextlib
import hashlib
import http.server
import io
import os
import tarfile
import threading
from unittest import mock
import zipfile

from absl.testing import absltest
from absl.testing import parameterized

from liveav_bench import dataset
from liveav_bench import download
from liveav_bench import schemas
from liveav_bench import test_utils


def _tar(path: str, root: str, arcname_prefix: str = "") -> str:
  """Packs every entry of `root` into a .tar.gz at `path`."""
  with tarfile.open(path, "w:gz") as archive:
    for name in sorted(os.listdir(root)):
      archive.add(os.path.join(root, name), arcname=arcname_prefix + name)
  return path


def _zip(path: str, root: str) -> str:
  """Packs every directory and file of `root` into a .zip at `path`."""
  with zipfile.ZipFile(path, "w") as archive:
    for dirpath, dirnames, filenames in os.walk(root):
      for dirname in sorted(dirnames):
        rel_dir = os.path.relpath(os.path.join(dirpath, dirname), root)
        archive.mkdir(rel_dir)
      for filename in sorted(filenames):
        full_path = os.path.join(dirpath, filename)
        archive.write(full_path, os.path.relpath(full_path, root))
  return path


@contextlib.contextmanager
def _local_http_server(
    archive_bytes: bytes = b"",
) -> Iterator[str]:
  """Runs a loopback HTTP server exposing valid and faulty archive endpoints."""

  class Handler(http.server.BaseHTTPRequestHandler):

    def do_GET(self):  # pylint: disable=invalid-name
      if self.path == "/tapes.tar.gz":
        self.send_response(200)
        self.send_header("Content-Length", str(len(archive_bytes)))
        self.end_headers()
        self.wfile.write(archive_bytes)
      elif self.path == "/truncated.tar.gz":
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b"short")
      elif self.path == "/bad_status":
        self.wfile.write(b"NOT_HTTP\r\n\r\n")
      else:
        self.send_error(404)

    def log_message(self, fmt: str, *args: object) -> None:
      del fmt, args

  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  try:
    host, port = server.server_address[:2]
    yield f"{host}:{port}"
  finally:
    server.shutdown()
    server.server_close()
    thread.join()


class DownloadTapesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.root = self.create_tempdir().full_path
    self.tapes_dir = os.path.join(self.root, "tapes")

  def _write_tapes(self, *tape_ids: str, folder: str = "source") -> str:
    source_dir = os.path.join(self.root, folder)
    for tape_id in tape_ids:
      test_utils.write_tape(source_dir, tape_id)
    return source_dir

  def test_unpacks_tapes_from_a_wrapper_folder(self):
    source_dir = self._write_tapes("a", "b")
    archive = _tar(
        os.path.join(self.root, "tapes.tar.gz"), source_dir, "liveav_bench/"
    )

    result = download.download_tapes(archive, self.tapes_dir)

    self.assertEqual(
        result,
        download.DownloadResult(
            tapes_dir=self.tapes_dir, tape_ids=["a", "b"], problems={}
        ),
    )
    self.assertEqual(sorted(os.listdir(self.tapes_dir)), ["a", "b"])

  def test_a_single_top_level_tape_is_not_a_wrapper(self):
    source_dir = self._write_tapes("a")
    archive = _tar(os.path.join(self.root, "one.tar.gz"), source_dir)

    result = download.download_tapes(archive, self.tapes_dir)

    self.assertEqual(result.tape_ids, ["a"])
    self.assertEmpty(result.problems)

  def test_zip_archives(self):
    source_dir = self._write_tapes("a", "b")
    archive = _zip(os.path.join(self.root, "tapes.zip"), source_dir)

    result = download.download_tapes(archive, self.tapes_dir)

    self.assertEqual(result.tape_ids, ["a", "b"])
    self.assertEmpty(result.problems)

  def test_rejects_mismatched_or_empty_sha256_before_unpacking(self):
    source_dir = self._write_tapes("a")
    archive = _tar(os.path.join(self.root, "tapes.tar.gz"), source_dir)

    with self.assertRaisesRegex(download.Error, "SHA-256 mismatch"):
      download.download_tapes(archive, self.tapes_dir, sha256="0" * 64)
    with self.assertRaisesRegex(download.Error, "SHA-256 mismatch"):
      download.download_tapes(archive, self.tapes_dir, sha256="")
    self.assertEmpty(os.listdir(self.tapes_dir))

  def test_accepts_uppercase_padded_sha256(self):
    source_dir = self._write_tapes("a")
    archive = _tar(os.path.join(self.root, "tapes.tar.gz"), source_dir)
    with open(archive, "rb") as f:
      expected_sha = f"  {hashlib.sha256(f.read()).hexdigest().upper()}\n"

    result = download.download_tapes(
        archive, self.tapes_dir, sha256=expected_sha
    )

    self.assertEqual(
        result,
        download.DownloadResult(
            tapes_dir=self.tapes_dir, tape_ids=["a"], problems={}
        ),
    )

  def test_downloads_archive_from_http_url(self):
    source_dir = self._write_tapes("a")
    archive = _tar(os.path.join(self.root, "tapes.tar.gz"), source_dir)
    with open(archive, "rb") as f:
      archive_bytes = f.read()
    stderr = io.StringIO()

    with _local_http_server(archive_bytes) as addr, contextlib.redirect_stderr(
        stderr
    ):
      result = download.download_tapes(
          f"HTTP://{addr}/tapes.tar.gz", self.tapes_dir
      )

    self.assertEqual(result.tape_ids, ["a"])
    self.assertEmpty(result.problems)
    self.assertIn("Downloading HTTP://", stderr.getvalue())

  def test_rejects_failed_or_truncated_http_downloads(self):
    with _local_http_server() as addr:
      with self.assertRaisesRegex(download.Error, "Could not download"):
        download.download_tapes(f"http://{addr}/missing", self.tapes_dir)
      with self.assertRaisesRegex(download.Error, "Could not download"):
        download.download_tapes(f"http://{addr}/bad_status", self.tapes_dir)
      with self.assertRaisesRegex(
          download.Error, "Incomplete download .* 95 bytes remaining"
      ):
        download.download_tapes(
            f"http://{addr}/truncated.tar.gz", self.tapes_dir
        )
    with self.assertRaisesRegex(download.Error, "Could not download"):
      download.download_tapes("HTTPS://[::1", self.tapes_dir)
    self.assertEmpty(os.listdir(self.tapes_dir))

  def test_uses_official_source_and_sha256_only_when_source_is_none(self):
    with self.assertRaisesRegex(download.Error, "No tape source given"):
      download.download_tapes(None, self.tapes_dir)

    source_dir = self._write_tapes("a")
    archive = _tar(os.path.join(self.root, "official.tar.gz"), source_dir)
    with open(archive, "rb") as f:
      archive_sha = hashlib.sha256(f.read()).hexdigest()

    with mock.patch.multiple(
        download,
        OFFICIAL_TAPES_SOURCE=archive,
        OFFICIAL_TAPES_SHA256="0" * 64,
    ):
      with self.assertRaisesRegex(download.Error, "SHA-256 mismatch"):
        download.download_tapes(None, self.tapes_dir)
      with self.assertRaisesRegex(download.Error, "is not a file"):
        download.download_tapes("", self.tapes_dir)
    with mock.patch.multiple(
        download,
        OFFICIAL_TAPES_SOURCE=archive,
        OFFICIAL_TAPES_SHA256=archive_sha,
    ):
      result = download.download_tapes(None, self.tapes_dir)

    self.assertEqual(result.tape_ids, ["a"])

  def test_never_overwrites_existing_tapes(self):
    source_dir = self._write_tapes("a", "b")
    archive = _tar(os.path.join(self.root, "tapes.tar.gz"), source_dir)
    download.download_tapes(archive, self.tapes_dir)

    with self.assertRaisesRegex(
        download.Error, "2 tape folders already exist .* 'a'"
    ):
      download.download_tapes(archive, self.tapes_dir)

  def test_merges_each_archive_manifest_into_the_tapes_dir(self):
    batch_b = self._write_tapes("b", folder="batch_b")
    dataset.write_manifest(
        batch_b, [dataset.manifest_entry(os.path.join(batch_b, "b"))]
    )
    batch_a = self._write_tapes("a", folder="batch_a")
    dataset.write_manifest(
        batch_a, [dataset.manifest_entry(os.path.join(batch_a, "a"))]
    )

    download.download_tapes(
        _tar(os.path.join(self.root, "b.tar.gz"), batch_b), self.tapes_dir
    )
    result = download.download_tapes(
        _tar(os.path.join(self.root, "a.tar.gz"), batch_a), self.tapes_dir
    )

    self.assertEmpty(result.problems)
    manifest = dataset.read_json(
        os.path.join(self.tapes_dir, schemas.MANIFEST_FILENAME)
    )
    self.assertEqual([e["tape_id"] for e in manifest["tapes"]], ["a", "b"])

  def test_rejects_invalid_archive_manifest_before_moving_tapes(self):
    batch = self._write_tapes("a", folder="bad_manifest")
    test_utils.write_json(
        os.path.join(batch, schemas.MANIFEST_FILENAME),
        {"format_version": 1, "tapes": [{"tape_id": "missing_folder"}]},
    )
    archive = _tar(os.path.join(self.root, "bad_manifest.tar.gz"), batch)

    with self.assertRaisesRegex(
        download.Error,
        "Invalid manifest.json .* 'missing_folder' has no folder",
    ):
      download.download_tapes(archive, self.tapes_dir)
    self.assertEmpty(os.listdir(self.tapes_dir))

  def test_reports_invalid_tapes_without_failing(self):
    source_dir = self._write_tapes("a")
    test_utils.write_tape(
        source_dir, "c", raw_expectations=test_utils.expectations("x")
    )
    archive = _tar(os.path.join(self.root, "mixed.tar.gz"), source_dir)

    result = download.download_tapes(archive, self.tapes_dir)

    self.assertEqual(result.tape_ids, ["a", "c"])
    self.assertEqual(list(result.problems), ["c"])
    self.assertIn("tape_id", result.problems["c"][0])
    self.assertEqual(sorted(os.listdir(self.tapes_dir)), ["a", "c"])

  @parameterized.named_parameters(
      ("parent_dotdot", "../evil.txt"),
      ("backslash_dotdot", "a\\..\\evil.txt"),
      ("leading_slash", "/evil.txt"),
      ("leading_backslash", "\\evil.txt"),
      ("empty_name", ""),
      ("drive_letter", "C:/evil.txt"),
      ("nested_drive_letter", "wrapper/C:/evil.txt"),
      ("ntfs_stream", "a/expectations.json:stream"),
      ("nul_byte", "a\x00/expectations.json"),
  )
  def test_rejects_unsafe_member_paths_in_tar(self, unsafe_name: str):
    archive = os.path.join(self.root, "evil.tar.gz")
    with tarfile.open(archive, "w:gz") as f:
      info = tarfile.TarInfo(
          "placeholder" if "\x00" in unsafe_name else unsafe_name
      )
      if "\x00" in unsafe_name:
        info.pax_headers = {"path": unsafe_name}
      info.size = 1
      f.addfile(info, io.BytesIO(b"x"))

    with self.assertRaisesRegex(download.Error, "Unsafe path"):
      download.download_tapes(archive, self.tapes_dir)
    self.assertFalse(os.path.exists(os.path.join(self.root, "evil.txt")))

  @parameterized.named_parameters(
      ("parent_dotdot", "../evil.txt"),
      ("backslash_dotdot", "a\\..\\evil.txt"),
      ("leading_slash", "/evil.txt"),
      ("leading_backslash", "\\evil.txt"),
      ("empty_name", ""),
      ("drive_letter", "C:/evil.txt"),
      ("nested_drive_letter", "wrapper/C:/evil.txt"),
      ("ntfs_stream", "a/expectations.json:stream"),
  )
  def test_rejects_unsafe_member_paths_in_zip(self, unsafe_name: str):
    archive = os.path.join(self.root, "evil.zip")
    with zipfile.ZipFile(archive, "w") as f:
      f.writestr(unsafe_name, b"x")

    with self.assertRaisesRegex(download.Error, "Unsafe path"):
      download.download_tapes(archive, self.tapes_dir)
    self.assertFalse(os.path.exists(os.path.join(self.root, "evil.txt")))

  def test_rejects_links(self):
    tar_path = os.path.join(self.root, "link.tar.gz")
    with tarfile.open(tar_path, "w:gz") as f:
      info = tarfile.TarInfo("a/expectations.json")
      info.type = tarfile.SYMTYPE
      info.linkname = "/etc/passwd"
      f.addfile(info)
    zip_path = os.path.join(self.root, "link.zip")
    with zipfile.ZipFile(zip_path, "w") as f:
      info = zipfile.ZipInfo("a/expectations.json")
      info.external_attr = 0o120777 << 16  # A symlink.
      f.writestr(info, "/etc/passwd")

    with self.assertRaisesRegex(download.Error, "links are not allowed"):
      download.download_tapes(tar_path, self.tapes_dir)
    with self.assertRaisesRegex(download.Error, "Symlink in tape archive"):
      download.download_tapes(zip_path, self.tapes_dir)

  def test_rejects_missing_corrupt_or_non_tape_inputs(self):
    missing_path = os.path.join(self.root, "does_not_exist.tar.gz")
    plain_file = self.create_tempfile("not_an_archive.txt", content="hello")
    no_tapes_archive = os.path.join(self.root, "no_tapes.tar.gz")
    with tarfile.open(no_tapes_archive, "w:gz") as f:
      info = tarfile.TarInfo("README.txt")
      info.size = 4096
      f.addfile(info, io.BytesIO(b"a" * 4096))
    corrupt_tar = os.path.join(self.root, "corrupt.tar.gz")
    with open(no_tapes_archive, "rb") as src, open(corrupt_tar, "wb") as dst:
      dst.write(src.read()[:24])
    corrupt_zip = os.path.join(self.root, "corrupt.zip")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
      zf.writestr("a/file.bin", b"hello world " * 100)
    zip_bytes = bytearray(zip_buf.getvalue())
    zip_bytes[40] ^= 0xFF
    with open(corrupt_zip, "wb") as dst:
      dst.write(zip_bytes)

    with self.assertRaisesRegex(download.Error, "is not a file"):
      download.download_tapes(missing_path, self.tapes_dir)
    with self.assertRaisesRegex(
        download.Error, "is not a .zip or .tar.gz archive"
    ):
      download.download_tapes(plain_file.full_path, self.tapes_dir)
    with self.assertRaisesRegex(download.Error, "no tape folders"):
      download.download_tapes(no_tapes_archive, self.tapes_dir)
    with self.assertRaisesRegex(download.Error, "Could not unpack"):
      download.download_tapes(corrupt_tar, self.tapes_dir)
    with self.assertRaisesRegex(download.Error, "Could not unpack"):
      download.download_tapes(corrupt_zip, self.tapes_dir)
    with self.assertRaisesRegex(
        download.Error, "Could not create tapes directory"
    ):
      download.download_tapes(no_tapes_archive, plain_file.full_path)


if __name__ == "__main__":
  absltest.main()
