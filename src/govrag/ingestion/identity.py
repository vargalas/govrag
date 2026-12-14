"""The identity of an index: everything its vectors depend on (D4-11, D4-28).

A run writes only into the index of its own identity, and search reads only the index of the
configured one, so an index never mixes two models, two back ends, two providers or endpoints, two
sizes, two pipelines or two chunking rules (spec section 3: "one index never mixes the two kinds or
two providers").

``served_by`` is what serves the model: the endpoint's host and port, as ``host:port`` in lower
case, with the scheme's own port when the address names none, and an IPv6 host in brackets
(D4-28). Never a user name, a password or a path.

An address that names no host, or no port for a scheme other than http and https, is refused with
a ``ConfigError`` that names the variable, never its value.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from govrag.config import ConfigError, Settings

# The version of what turns the snapshot into embedding inputs: the parsing of a page, the
# chunking rule and the embedding text. Raise it whenever any of them changes, so that the changed
# output goes into a new index. Test 36 of tests/ingestion/test_corpus_plan.py pins the output of
# this version on SMALL_CORPUS and fails when it changes.
PIPELINE_VERSION = 1

_DEFAULT_PORTS = {"http": 80, "https": 443}
_ADDRESS_RULE = (
    "GOVRAG_EMBED_BASE_URL must name a host, and a port unless its scheme is http or https: "
    "the identity of an index holds the endpoint's host and port"
)


@dataclass(frozen=True)
class IndexIdentity:
    """The eight values that name an index; the fields are in the column order of
    ``vector_indexes`` (migration 0001)."""

    embed_model: str
    embed_backend: str
    served_by: str
    embed_dim: int
    pipeline_version: int
    chunk_max_words: int
    chunk_heading_break_words: int
    chunk_min_words: int

    def describe(self) -> str:
        """One line for messages: the model, what serves it, the size, the pipeline, the rule."""
        return (
            f"{self.embed_model} via {self.embed_backend}/{self.served_by}, "
            f"{self.embed_dim} numbers, pipeline {self.pipeline_version}, chunking "
            f"{self.chunk_max_words}/{self.chunk_heading_break_words}/{self.chunk_min_words}"
        )

    def as_row(self) -> tuple[str, str, str, int, int, int, int, int]:
        """The eight values in the column order of ``vector_indexes``."""
        return (
            self.embed_model,
            self.embed_backend,
            self.served_by,
            self.embed_dim,
            self.pipeline_version,
            self.chunk_max_words,
            self.chunk_heading_break_words,
            self.chunk_min_words,
        )


def identity_from(settings: Settings) -> IndexIdentity:
    """The identity of the index that ``settings`` write to and search."""
    return IndexIdentity(
        embed_model=settings.embed_model,
        embed_backend=settings.embed_backend,
        served_by=_served_by(settings),
        embed_dim=settings.embed_dim,
        pipeline_version=PIPELINE_VERSION,
        chunk_max_words=settings.chunk_max_words,
        chunk_heading_break_words=settings.chunk_heading_break_words,
        chunk_min_words=settings.chunk_min_words,
    )


def _served_by(settings: Settings) -> str:
    try:
        parts = urlsplit(settings.embed_base_url)
        host = parts.hostname  # lower case, without a user name or a password
        port = parts.port
    except ValueError:  # a port that is not a number from 0 to 65535, or a broken IPv6 host
        raise ConfigError(_ADDRESS_RULE) from None
    if port is None:
        port = _DEFAULT_PORTS.get(parts.scheme)
    if not host or port is None:
        raise ConfigError(_ADDRESS_RULE)
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
