import torch

import sglang.srt.mem_cache.history_kv_reference as reference_module
from sglang.srt.mem_cache.history_kv_reference import (
    REFERENCE_SDPA_MAX_MASK_BYTES,
    ReferenceLayerKV,
    reference_sdpa,
    reference_sdpa_query_chunk,
)


def test_reference_sdpa_chunk_uses_per_kv_head_group_count():
    # Qwen3-4B has four query heads for each KV head.  The old calculation
    # incorrectly used all 32 query heads and returned about one eighth of
    # the safe chunk size for this long-context request.
    chunk = reference_sdpa_query_chunk(
        q_len=4096,
        grouped_query_heads=4,
        total_key_len=35_526,
    )
    assert chunk == REFERENCE_SDPA_MAX_MASK_BYTES // (4 * 35_526)
    assert 100 < chunk < 4096
    assert chunk * 4 * 35_526 <= REFERENCE_SDPA_MAX_MASK_BYTES
    assert (chunk + 1) * 4 * 35_526 > REFERENCE_SDPA_MAX_MASK_BYTES


def test_reference_sdpa_chunk_caps_at_query_length():
    assert reference_sdpa_query_chunk(7, 4, 100) == 7


def test_reference_sdpa_chunk_rejects_invalid_dimensions():
    for dimensions in ((0, 4, 100), (7, 0, 100), (7, 4, 0)):
        try:
            reference_sdpa_query_chunk(*dimensions)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid dimensions: {dimensions}")


def test_reference_sdpa_chunk_size_does_not_change_outputs():
    torch.manual_seed(0)
    query = torch.randn(5, 4, 8)
    history = ReferenceLayerKV(
        key=torch.randn(2, 3, 8),
        value=torch.randn(2, 3, 8),
        positions=torch.tensor([[-3, -2, -1], [-3, -2, -1]]),
    )
    normal_key = torch.randn(7, 2, 8)
    normal_value = torch.randn(7, 2, 8)
    normal_positions = torch.arange(7)
    query_positions = torch.arange(2, 7)
    original = reference_module.reference_sdpa_query_chunk
    try:
        reference_module.reference_sdpa_query_chunk = lambda *args, **kwargs: 1
        one_at_a_time = reference_sdpa(
            query, history, normal_key, normal_value, normal_positions,
            query_positions, scale=8 ** -0.5,
        )
        reference_module.reference_sdpa_query_chunk = (
            lambda q_len, *args, **kwargs: q_len
        )
        all_queries = reference_sdpa(
            query, history, normal_key, normal_value, normal_positions,
            query_positions, scale=8 ** -0.5,
        )
    finally:
        reference_module.reference_sdpa_query_chunk = original
    torch.testing.assert_close(one_at_a_time, all_queries)
