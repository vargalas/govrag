"""An environment for a child process that holds real secrets (ruling 106).

Its ``repr`` names the variables and shows no value, so a failing assertion that has it in a
call, or compares it, cannot print a secret, whatever the verbosity. It is deliberately not a
``collections.abc.Mapping``: pytest compares mappings item by item and would show the values.
It has what ``subprocess`` and ``dict()`` use (``keys``, ``items``, item access). Merge it with
``|``, which keeps the type on either side; ``{**env}`` gives a plain dict and must not be used.
"""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView, Mapping


def _values_of(other: object) -> dict[str, str] | None:
    if isinstance(other, SecretEnv):
        return dict(other._values)
    if isinstance(other, Mapping):
        return dict(other)
    return None


class SecretEnv:
    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, str] | None = None, /) -> None:
        self._values: dict[str, str] = dict(values or {})

    def __getitem__(self, name: str) -> str:
        return self._values[name]

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def keys(self) -> KeysView[str]:
        return self._values.keys()

    def items(self) -> ItemsView[str, str]:
        return self._values.items()

    def get(self, name: str, default: str | None = None) -> str | None:
        return self._values.get(name, default)

    def __repr__(self) -> str:
        return f"SecretEnv(names={sorted(self._values)!r})"

    __str__ = __repr__

    def __or__(self, other: object) -> SecretEnv:
        values = _values_of(other)
        if values is None:
            return NotImplemented
        return SecretEnv({**self._values, **values})

    def __ror__(self, other: object) -> SecretEnv:
        values = _values_of(other)
        if values is None:
            return NotImplemented
        return SecretEnv({**values, **self._values})
