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

"""Tests for loading tapes and writing manifests."""

import hashlib
import os

from absl.testing import absltest

from liveav_bench import dataset
from liveav_bench import test_utils
from liveav_bench import validation


class LoadTapesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tapes_dir = self.create_tempdir().full_path

  def test_loads_tape_with_paths_and_expectations(self):
    tape_dir = test_utils.write_tape(self.tapes_dir)

    tape = dataset.load_tape_from_dir(tape_dir)

    self.assertEqual(tape.tape_id, test_utils.TAPE_ID)
    self.assertLen(tape.expectations, 3)
    self.assertEqual(tape.audio_path, os.path.join(tape_dir, "input.wav"))
    self.assertEqual(tape.video_path, os.path.join(tape_dir, "input.mp4"))

  def test_load_tape_from_dir_rejects_invalid_tape(self):
    tape_dir = test_utils.write_tape(
        self.tapes_dir, "b", raw_expectations=test_utils.expectations("x")
    )

    with self.assertRaisesRegex(
        validation.FormatError, "1 invalid tape folder .*\nb:"
    ):
      dataset.load_tape_from_dir(tape_dir + os.sep)

  def test_loads_without_media_when_check_media_is_false(self):
    tape_dir = test_utils.write_tape(self.tapes_dir, "a")
    os.remove(os.path.join(tape_dir, "input.mp4"))
    os.remove(os.path.join(tape_dir, "input.wav"))

    with self.assertRaises(validation.FormatError):
      dataset.load_tape_from_dir(tape_dir)
    with self.assertRaises(validation.FormatError):
      dataset.load_tapes(self.tapes_dir)
    self.assertEqual(
        dataset.load_tape_from_dir(tape_dir, check_media=False).tape_id, "a"
    )
    self.assertEqual(
        [
            t.tape_id
            for t in dataset.load_tapes(self.tapes_dir, check_media=False)
        ],
        ["a"],
    )

  def test_selects_and_sorts_tapes(self):
    for tape_id in ("b", "a", "c"):
      test_utils.write_tape(self.tapes_dir, tape_id)

    all_ids = [t.tape_id for t in dataset.load_tapes(self.tapes_dir)]
    some_ids = [
        t.tape_id
        for t in dataset.load_tapes(self.tapes_dir, iter(["c", "a", "c"]))
    ]

    self.assertEqual(all_ids, ["a", "b", "c"])
    self.assertEqual(some_ids, ["a", "c"])
    self.assertEmpty(dataset.load_tapes(self.tapes_dir, []))

  def test_refuses_to_load_if_any_selected_tape_is_bad(self):
    test_utils.write_tape(self.tapes_dir, "a")
    test_utils.write_tape(
        self.tapes_dir, "b", raw_expectations=test_utils.expectations("x")
    )

    with self.assertRaisesRegex(validation.FormatError, "1 invalid .*\nb:"):
      dataset.load_tapes(self.tapes_dir)
    self.assertEqual(
        [t.tape_id for t in dataset.load_tapes(self.tapes_dir, ["a"])], ["a"]
    )


class ManifestTest(absltest.TestCase):

  def test_file_sha256_matches_literal_and_multi_chunk_digests(self):
    root = self.create_tempdir().full_path
    abc_path = self.create_tempfile("abc.txt", content="abc").full_path
    multi_chunk_payload = b"x" * (1 << 20) + b"tail"
    multi_chunk_path = os.path.join(root, "multi.bin")
    with open(multi_chunk_path, "wb") as f:
      f.write(multi_chunk_payload)

    self.assertEqual(
        dataset.file_sha256(abc_path),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    self.assertEqual(
        dataset.file_sha256(multi_chunk_path),
        hashlib.sha256(multi_chunk_payload).hexdigest(),
    )

  def test_write_json_atomic_formats_utf8_and_cleans_up_failed_writes(self):
    root = self.create_tempdir().full_path
    json_path = os.path.join(root, "nested", "dir", "data.json")

    dataset.write_json_atomic(json_path, {"label": "café"})
    with self.assertRaises(TypeError):
      dataset.write_json_atomic(json_path, {"bad": object()})

    with open(json_path, "rt", encoding="utf-8") as f:
      self.assertEqual(f.read(), '{\n  "label": "café"\n}\n')
    self.assertEqual(dataset.read_json(json_path), {"label": "café"})
    self.assertEqual(os.listdir(os.path.dirname(json_path)), ["data.json"])

  def test_manifest_entry_validates_tape_and_records_file_digests(self):
    tapes_dir = self.create_tempdir().full_path
    tape_dir = test_utils.write_tape(tapes_dir)
    bad_dir = test_utils.write_tape(
        tapes_dir, "bad", raw_expectations=test_utils.expectations("other")
    )

    entry = dataset.manifest_entry(tape_dir)

    self.assertEqual(entry["tape_id"], test_utils.TAPE_ID)
    self.assertEqual(entry["duration_s"], test_utils.DURATION_S)
    self.assertEqual(entry["n_expectations"], 3)
    self.assertEqual(
        list(entry["files"]),
        ["expectations.json", "input.mp4", "input.wav"],
    )
    self.assertEqual(
        entry["files"]["input.mp4"],
        {
            "bytes": 24,
            "sha256": (
                "3bee83cd93579b8504f6102a3ea57af43d230bdfefd60acc239c198aebb2136d"
            ),
        },
    )
    with self.assertRaises(validation.FormatError):
      dataset.manifest_entry(bad_dir)

  def test_write_manifest_sorts_entries_and_sets_format_version(self):
    tapes_dir = self.create_tempdir().full_path
    dir_b = test_utils.write_tape(tapes_dir, "b")
    dir_a = test_utils.write_tape(tapes_dir, "a")

    manifest_path = dataset.write_manifest(
        tapes_dir,
        [dataset.manifest_entry(dir_b), dataset.manifest_entry(dir_a)],
    )

    self.assertEqual(manifest_path, os.path.join(tapes_dir, "manifest.json"))
    self.assertEqual(sorted(os.listdir(tapes_dir)), ["a", "b", "manifest.json"])
    manifest = dataset.read_json(manifest_path)
    self.assertEqual(manifest["format_version"], 1)
    self.assertEqual([e["tape_id"] for e in manifest["tapes"]], ["a", "b"])
    self.assertEmpty(validation.validate_tapes_dir(tapes_dir))


if __name__ == "__main__":
  absltest.main()
