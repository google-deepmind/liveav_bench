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

"""pytest setup: lets absltest helpers run without `absltest.main()`.

absltest's `create_tempdir()` reads the `--test_tmpdir` flag, which is only
parsed by `absltest.main()`. Under pytest, use the flag defaults instead.
"""

from absl import flags

flags.FLAGS.mark_as_parsed()
