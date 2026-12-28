# SPDX-License-Identifier: Apache-2.0
"""KV cache layout in the vLLM MP connector's cache identity.

A stored object is a byte copy of each layer's blocks. The same model served
with an MTP drafter has one more full-attention layer, so its objects are a
layer longer; without a layout tag it reads the shorter objects of a run
without the drafter, and the copy runs past their end. No GPU needed.
"""

# Standard
from types import SimpleNamespace

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="builds real vLLM KV cache groups")

# Third Party
from vllm.v1 import kv_cache_interface as kci  # noqa: E402

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
    _kv_layout_tag,
)

_TAG_KEY = "lmcache.tag.kv_layout"


# vLLM after the KVCacheGroup interface has no FullAttentionSpec: full
# attention is a plain AttentionSpec under FullAttentionManager.
_FULL_ATTENTION_SPEC = getattr(kci, "FullAttentionSpec", None) or kci.AttentionSpec


def _attention_spec(block_size: int = 16, num_kv_heads: int = 2):
    return _FULL_ATTENTION_SPEC(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _config(num_layers: int, **spec_kwargs) -> SimpleNamespace:
    """A one-group config the way the scheduler-side connector receives it."""
    if not hasattr(kci, "KVCacheGroup"):
        return SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=[f"layer.{i}" for i in range(num_layers)],
                    kv_cache_spec=_attention_spec(**spec_kwargs),
                )
            ]
        )
    # Third Party
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    group = kci.KVCacheGroup.from_layers(
        {
            f"layer.{i}": FullAttentionManager.layer_config(
                _attention_spec(**spec_kwargs)
            )
            for i in range(num_layers)
        }
    )
    return SimpleNamespace(kv_cache_groups=[group])


_needs_manager_configs = pytest.mark.skipif(
    not hasattr(kci, "KVCacheGroup"),
    reason="needs vLLM's per-group manager configs and pipeline stages",
)


def _window_config(window: int = 128, **params) -> SimpleNamespace:
    """A one-group sliding-window config; `params` are SlidingWindowManager's."""
    # Third Party
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    spec = kci.MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
    )
    group = kci.KVCacheGroup.from_layers(
        {
            f"layer.{i}": SlidingWindowManager.layer_config(
                spec, sliding_window=window, **params
            )
            for i in range(20)
        }
    )
    return SimpleNamespace(kv_cache_groups=[group])


def _split(config: SimpleNamespace, *stage_sizes: int) -> SimpleNamespace:
    """`config` spread over pipeline stages of `stage_sizes` consecutive layers."""
    stages, start = [], 0
    for size in stage_sizes:
        layers = frozenset(f"layer.{i}" for i in range(start, start + size))
        stages.append(kci.KVCacheStage(bytes_per_block=1, layers=layers))
        start += size
    return SimpleNamespace(**vars(config), pipeline_stages=tuple(stages))


def _apply(tag: str, configs: dict[str, object] | None) -> dict[str, object] | None:
    connector = SimpleNamespace(_kv_layout_tag=tag)
    tracker = SimpleNamespace(request_id="req", request_configs=configs)
    LMCacheMPConnector._apply_kv_layout_tag(connector, tracker)  # type: ignore[arg-type]
    return tracker.request_configs


def test_a_drafter_layer_changes_the_tag():
    """10 full-attention layers, then the same model with an MTP layer."""
    assert _kv_layout_tag(_config(10)) != _kv_layout_tag(_config(11))


def test_page_geometry_changes_the_tag():
    base = _kv_layout_tag(_config(10))
    assert _kv_layout_tag(_config(10, block_size=32)) != base
    assert _kv_layout_tag(_config(10, num_kv_heads=4)) != base


def test_the_same_layout_gives_the_same_tag():
    tag = _kv_layout_tag(_config(10))
    assert tag == _kv_layout_tag(_config(10))
    assert len(tag) == 16


@_needs_manager_configs
def test_the_pipeline_split_changes_the_tag():
    """A worker stores its own stage's layers under a kv rank that does not
    depend on the split: 20/20, 21/19 and one stage hold different layers."""
    config = _config(40)
    tags = {_kv_layout_tag(_split(config, *sizes)) for sizes in [(20, 20), (21, 19)]}
    tags.add(_kv_layout_tag(_split(config, 40)))
    assert len(tags) == 3


@_needs_manager_configs
def test_how_a_window_is_kept_changes_the_tag():
    """Equal pages, different rows: a prefix-cached window, a replayed one, one
    rebuilt by another group's replay, and a wider window."""
    configs = [
        _window_config(),
        _window_config(bounded_replay=True),
        _window_config(rebuilt_by_replay=True),
        _window_config(256),
    ]
    tags = {_kv_layout_tag(c, store_replay_windows=True) for c in configs}
    assert len(tags) == len(configs)


@_needs_manager_configs
def test_storing_replay_windows_changes_the_tag_of_replaying_models_only():
    """The switch turns the replay groups into object groups of their own,
    which renumbers the object groups after them; other models keep theirs."""
    replaying = _window_config(bounded_replay=True)
    assert _kv_layout_tag(replaying, store_replay_windows=True) != _kv_layout_tag(
        replaying
    )
    plain = _window_config()
    assert _kv_layout_tag(plain, store_replay_windows=True) == _kv_layout_tag(plain)


def test_no_config_sends_no_tag():
    assert _kv_layout_tag(None) == ""
    assert _apply("", {"x": 1}) == {"x": 1}


def test_the_tag_reaches_the_request_configuration():
    assert _apply("abc", None) == {_TAG_KEY: "abc"}


def test_a_caller_tag_is_overridden():
    assert _apply("abc", {_TAG_KEY: "other"}) == {_TAG_KEY: "abc"}
