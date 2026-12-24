"""Process-wide registry of executable builders."""

from __future__ import annotations

from qbed.core.builder import Builder

_BUILDERS: dict[str, Builder] = {}


def register_builder(builder: Builder) -> None:
    """Register one builder; duplicate method identifiers are rejected."""
    if builder.method_id in _BUILDERS:
        raise ValueError(f"A builder is already registered for {builder.method_id!r}.")
    _BUILDERS[builder.method_id] = builder


def get_builder(method_id: str) -> Builder:
    try:
        return _BUILDERS[method_id]
    except KeyError as error:
        known = ", ".join(sorted(_BUILDERS)) or "none"
        raise KeyError(f"Unknown builder {method_id!r}. Registered: {known}.") from error


def registered_builders() -> tuple[Builder, ...]:
    return tuple(_BUILDERS[key] for key in sorted(_BUILDERS))


__all__ = ["get_builder", "register_builder", "registered_builders"]
