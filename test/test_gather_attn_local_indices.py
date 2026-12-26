"""Explicit local index sets for gather_attn on the reference implementation."""

import pytest
import torch

from attn_gym.sparse.gather_attn import AuxRequest, Impl, gather_attn
from attn_gym.testing.gather_attn import gather_attn_oracle


def _inputs(*, packed, separate_values=False, local_tokens=None):
    batch = 1 if packed else 2
    tokens, sparse_tokens = (12, 7) if packed else (9, 5)
    local_tokens = tokens if local_tokens is None else local_tokens
    generator = torch.Generator().manual_seed(17)

    def randn(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    inputs = {
        "query": randn(batch, 4, tokens, 8),
        "local_kv": randn(batch, 2, local_tokens, 8),
        "sparse_kv": randn(batch, 2, sparse_tokens, 8),
        "kv_indices": torch.randint(-2, sparse_tokens + 2, (batch, tokens, 3), generator=generator, dtype=torch.int32),
        "local_indices": torch.randint(
            -2, local_tokens + 2, (batch, tokens, 2), generator=generator, dtype=torch.int32
        ),
        "attention_sink": randn(4),
    }
    inputs["local_indices"][:, 1, 1] = inputs["local_indices"][:, 1, 0]
    if separate_values:
        inputs["local_v"] = randn(batch, 2, local_tokens, 8)
        inputs["sparse_v"] = randn(batch, 2, sparse_tokens, 8)
    offsets = {}
    if packed:
        offsets = {
            "cu_seqlens": torch.tensor([0, 5, tokens], dtype=torch.int32),
            "cu_seqlens_k": torch.tensor([0, 3, sparse_tokens], dtype=torch.int32),
        }
    return inputs, offsets


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("separate_values", [False, True])
@pytest.mark.parametrize("local_tokens", [None, 15])
def test_local_indices_match_oracle(packed, separate_values, local_tokens):
    if packed and local_tokens is not None:
        pytest.skip("the packed local pool uses query document offsets")
    inputs, offsets = _inputs(packed=packed, separate_values=separate_values, local_tokens=local_tokens)
    leaves = {name: tensor for name, tensor in inputs.items() if tensor.is_floating_point()}
    for tensor in leaves.values():
        tensor.requires_grad_()
    actual, aux = gather_attn(
        **inputs,
        sliding_window_size=0,
        impl=Impl.REFERENCE,
        return_aux=AuxRequest(lse=True),
        **offsets,
    )
    expected, expected_lse = gather_attn_oracle(**inputs, sliding_window_size=0, scale=8**-0.5, **offsets)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(aux.lse, expected_lse)
    grad_output = torch.randn_like(expected)
    actual_grads = torch.autograd.grad(actual, tuple(leaves.values()), grad_output)
    expected_grads = torch.autograd.grad(expected, tuple(leaves.values()), grad_output)
    for name, actual_grad, expected_grad in zip(leaves, actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, msg=f"gradient of {name}")


def test_local_indices_match_window_and_replace_it():
    generator = torch.Generator().manual_seed(23)
    batch, heads, tokens, head_dim, window = 2, 4, 13, 16, 4
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
    query, local_kv, sparse_kv = (
        rand(batch, heads, tokens, head_dim),
        rand(batch, 1, tokens, head_dim),
        rand(batch, 1, 5, head_dim),
    )
    kv_indices = torch.randint(0, 5, (batch, tokens, 3), generator=generator, dtype=torch.int32)
    sink = rand(heads)
    positions = torch.arange(tokens)[:, None] - window + 1 + torch.arange(window)[None]
    local_indices = torch.where(positions >= 0, positions, -1)[None].expand(batch, -1, -1).to(torch.int32)
    options = {"scale": 0.2, "impl": Impl.REFERENCE, "return_aux": AuxRequest(lse=True)}
    expected, expected_aux = gather_attn(
        query, local_kv, sparse_kv, kv_indices, sink, sliding_window_size=window, **options
    )
    for window_size in (window, 0):
        actual, actual_aux = gather_attn(
            query,
            local_kv,
            sparse_kv,
            kv_indices,
            sink,
            sliding_window_size=window_size,
            local_indices=local_indices,
            **options,
        )
        assert torch.equal(actual, expected)
        assert torch.equal(actual_aux.lse, expected_aux.lse)


def test_local_indices_paired_inputs_with_separate_values():
    generator = torch.Generator().manual_seed(29)
    batch, heads, tokens, latent_dim, rope_dim = 1, 4, 9, 8, 4
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
    query = (rand(batch, heads, tokens, latent_dim), rand(batch, heads, tokens, rope_dim))
    local_kv = (rand(batch, 1, tokens, latent_dim), rand(batch, 1, tokens, rope_dim))
    sparse_kv = (rand(batch, 1, 5, latent_dim), rand(batch, 1, 5, rope_dim))
    local_v, sparse_v = rand(batch, 1, tokens, latent_dim), rand(batch, 1, 5, latent_dim)
    kv_indices = torch.randint(0, 5, (batch, tokens, 3), generator=generator, dtype=torch.int32)
    local_indices = torch.randint(-1, tokens + 1, (batch, tokens, 2), generator=generator, dtype=torch.int32)
    sink = rand(heads)
    options = {"scale": 0.125, "impl": Impl.REFERENCE, "local_indices": local_indices}
    paired = gather_attn(query, local_kv, sparse_kv, kv_indices, sink, local_v=local_v, sparse_v=sparse_v, **options)
    bare = gather_attn(
        torch.cat(query, dim=-1),
        torch.cat(local_kv, dim=-1),
        torch.cat(sparse_kv, dim=-1),
        kv_indices,
        sink,
        local_v=local_v,
        sparse_v=sparse_v,
        **options,
    )
    torch.testing.assert_close(paired, bare)


def test_local_indices_validation_and_fullgraph():
    inputs, offsets = _inputs(packed=True)
    with pytest.raises(TypeError, match="local_indices must be a torch.Tensor"):
        gather_attn(**{**inputs, "local_indices": []}, impl=Impl.REFERENCE)
    with pytest.raises(ValueError, match="local_indices must have shape"):
        gather_attn(**{**inputs, "local_indices": inputs["local_indices"][0]}, impl=Impl.REFERENCE)
    with pytest.raises(TypeError, match="local_indices must be an integer tensor"):
        gather_attn(**{**inputs, "local_indices": inputs["local_indices"].float()}, impl=Impl.REFERENCE)
    with pytest.raises(ValueError, match="local_indices requires local_kv"):
        gather_attn(**{**inputs, "local_kv": None}, impl=Impl.REFERENCE)
    with pytest.raises(NotImplementedError, match="local_indices only with impl='reference'"):
        gather_attn(**inputs, **offsets, impl=Impl.FUSED)

    expected, expected_aux = gather_attn(**inputs, **offsets, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True))
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=True)
    actual, actual_aux = compiled(**inputs, **offsets, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_aux.lse, expected_aux.lse)
