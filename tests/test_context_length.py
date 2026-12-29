from types import SimpleNamespace

import pytest

from fastchat.utils import get_context_length


@pytest.mark.parametrize("type_key", ["rope_type", "type"])
def test_llama3_context_length_is_already_scaled(type_key):
    config = SimpleNamespace(
        max_position_embeddings=131072,
        rope_scaling={
            type_key: "llama3",
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
        },
    )
    assert get_context_length(config) == 131072


def test_linear_rope_still_extends_context_length():
    config = SimpleNamespace(
        max_position_embeddings=4096,
        rope_scaling={"type": "linear", "factor": 2.0},
    )
    assert get_context_length(config) == 8192
