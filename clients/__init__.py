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

"""Clients that stream a tape to a live (full-duplex) model API."""

from __future__ import annotations

# Registered CLI `--client` names in display order. Modules are imported lazily
# by callers so the base package stays pure Python stdlib.
CLIENT_NAMES: tuple[str, ...] = (
    "gemini_live",
    "gemini_interactions",
    "openai_realtime",
    "qwen_omni",
    "mock",
)

# Maps each optional live client name to its submodule name under `clients`.
CLIENT_MODULES: dict[str, str] = {
    "gemini_live": "gemini_live",
    "gemini_interactions": "gemini_interactions",
    "openai_realtime": "openai_realtime",
    "qwen_omni": "qwen_omni",
    "mock": "mock",
}
