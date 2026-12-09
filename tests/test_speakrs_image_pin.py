"""The CUDA images must copy the speakrs build that `mise run speakrs-image` publishes.

When speakrs/diarize gains a flag (v4: `--embeddings`), the publish tag in
.mise.toml is bumped. If Dockerfile.cuda kept pinning the older image, the
container would ship a binary that rejects the flag, and every request with
`speaker_embeddings=true` on the speakrs backend would fail with a 422.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _dockerfile_speakrs_image() -> str:
    text = (ROOT / "Dockerfile.cuda").read_text(encoding="utf-8")
    match = re.search(r"^ARG SPEAKRS_IMAGE=(\S+)$", text, re.MULTILINE)
    assert match, "Dockerfile.cuda has no ARG SPEAKRS_IMAGE"
    return match.group(1).split("@", 1)[0]


def _mise_publish_tag() -> str:
    text = (ROOT / ".mise.toml").read_text(encoding="utf-8")
    match = re.search(r"^tag=(\S+)$", text, re.MULTILINE)
    assert match, ".mise.toml speakrs-image task has no tag="
    return match.group(1)


def test_dockerfile_pins_the_speakrs_image_that_mise_publishes() -> None:
    assert _dockerfile_speakrs_image() == _mise_publish_tag()


def test_published_speakrs_binary_source_supports_embeddings_flag() -> None:
    source = (ROOT / "speakrs" / "diarize" / "src" / "main.rs").read_text(
        encoding="utf-8"
    )
    assert "--embeddings" in source
