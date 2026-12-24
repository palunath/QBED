"""Shared builder and block-encoding abstractions."""

from qbed.core.block_encoding import BlockEncoding
from qbed.core.builder import Applicability, Builder
from qbed.core.registry import get_builder, register_builder, registered_builders

__all__ = [
    "Applicability",
    "BlockEncoding",
    "Builder",
    "get_builder",
    "register_builder",
    "registered_builders",
]
