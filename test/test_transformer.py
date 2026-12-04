import numpy as np
import pytest

from nanotorch.nn import (
    Embedding,
    LayerNorm,
    MultiHeadAttention,
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
    TransformerEncoderModel,
    causal_mask,
    gelu,
)
from nanotorch.tensor import Tensor


# ------------------------------
# Tensor primitives used by the transformer
# ------------------------------
def test_transpose_reverses_axes_by_default():
    x = Tensor(np.arange(24.0).reshape(2, 3, 4))
    y = x.T

    assert y.shape == (4, 3, 2)
    assert np.array_equal(y.data, x.data.T)


def test_transpose_backward_matches_numpy():
    x = Tensor(np.arange(24.0).reshape(2, 3, 4))
    y = x.transpose(0, 2, 1)

    y.backward(np.ones_like(y.data))

    assert np.array_equal(x.grad, np.ones_like(x.data))


def test_softmax_is_stable_and_sums_to_one():
    x = Tensor(np.array([[1000.0, 1001.0, 1002.0], [-1.0, 0.0, 1.0]]))
    probs = x.softmax(axis=-1)

    assert np.allclose(probs.data.sum(axis=-1), 1.0)
    assert np.all(np.isfinite(probs.data))


def test_batched_matmul_backward_matches_numeric_gradient():
    rng = np.random.default_rng(0)
    x_data = rng.normal(size=(2, 3, 4))
    y_data = rng.normal(size=(2, 4, 5))

    x = Tensor(x_data.copy())
    y = Tensor(y_data.copy())
    out = x @ y
    out.backward(np.ones_like(out.data))

    eps = 1e-6
    numeric = np.zeros_like(x_data)
    for index in np.ndindex(*x_data.shape):
        original = x_data[index]

        x_data[index] = original + eps
        plus = np.sum(x_data @ y_data)

        x_data[index] = original - eps
        minus = np.sum(x_data @ y_data)

        x_data[index] = original
        numeric[index] = (plus - minus) / (2 * eps)

    assert np.allclose(x.grad, numeric, atol=1e-5)


# ------------------------------
# Building blocks
# ------------------------------
def test_layer_norm_normalizes_last_dimension():
    x = Tensor(np.random.default_rng(1).normal(size=(2, 5, 4)) * 3 + 7)
    norm = LayerNorm(4)
    out = norm(x)

    assert out.shape == x.shape
    assert np.allclose(out.data.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(out.data.var(axis=-1), 1.0, atol=1e-4)

    out.sum().backward()
    assert x.grad.shape == x.shape
    assert norm.weight.grad.shape == (4,)
    assert norm.bias.grad.shape == (4,)


def test_embedding_accumulates_gradient_for_repeated_indices():
    embedding = Embedding(4, 3)
    embedding.weight = Tensor(np.zeros((4, 3)))

    out = embedding(np.array([[0, 0], [2, 1]]))
    assert out.shape == (2, 2, 3)

    out.sum().backward()
    assert np.allclose(embedding.weight.grad[:, 0], [2.0, 1.0, 1.0, 0.0])


def test_gelu_matches_reference_approximation():
    x = Tensor(np.array([-1.0, 0.0, 0.5, 1.0]))
    out = gelu(x)

    reference = 0.5 * x.data * (
        1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x.data + 0.044715 * x.data**3))
    )
    assert np.allclose(out.data, reference)

    out.sum().backward()
    assert x.grad.shape == x.shape
    assert np.all(np.isfinite(x.grad))


def test_multi_head_attention_shapes_and_parameter_count():
    attn = MultiHeadAttention(d_model=8, num_heads=2)
    x = Tensor(np.random.default_rng(2).normal(size=(3, 5, 8)))

    out = attn(x)
    assert out.shape == (3, 5, 8)

    # 4 linear layers, each with weight + bias.
    assert len(attn.parameters()) == 8

    out.sum().backward()
    assert x.grad.shape == x.shape
    assert all(param.grad is not None for param in attn.parameters())


def test_causal_mask_prevents_attending_to_future_tokens():
    rng = np.random.default_rng(3)
    attn = MultiHeadAttention(d_model=4, num_heads=1)
    x_data = rng.normal(size=(1, 4, 4))
    changed_data = x_data.copy()
    changed_data[:, -1] += 10.0

    out = attn(Tensor(x_data.copy()), mask=causal_mask(4))
    changed_out = attn(Tensor(changed_data), mask=causal_mask(4))

    # Positions 0..2 cannot see the final token, so they are unchanged.
    assert np.allclose(out.data[:, :3], changed_out.data[:, :3])
    assert not np.allclose(out.data[:, 3], changed_out.data[:, 3])


def test_multi_head_attention_requires_divisible_d_model():
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=7, num_heads=2)


def test_encoder_layer_supports_pre_and_post_norm():
    x = Tensor(np.random.default_rng(4).normal(size=(2, 4, 8)))

    pre = TransformerEncoderLayer(8, 2, dim_feedforward=16, norm_first=True)
    post = TransformerEncoderLayer(8, 2, dim_feedforward=16, norm_first=False)

    assert pre(x).shape == (2, 4, 8)
    assert post(x).shape == (2, 4, 8)


def test_encoder_stack_has_independent_parameters():
    layer = TransformerEncoderLayer(8, 2, dim_feedforward=16)
    encoder = TransformerEncoder(layer, num_layers=3)
    params = encoder.parameters()

    assert len(params) == 3 * len(layer.parameters())
    assert len({id(param) for param in params}) == len(params)


# ------------------------------
# Full model
# ------------------------------
def test_transformer_forward_backward_shapes():
    model = Transformer(
        src_vocab_size=20,
        tgt_vocab_size=20,
        d_model=8,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=16,
        max_len=10,
    )
    src = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    tgt = np.array([[1, 2, 3], [4, 5, 6]])

    logits = model(src, tgt, tgt_mask=causal_mask(3))
    assert logits.shape == (2, 3, 20)

    logits.sum().backward()
    assert all(param.grad is not None for param in model.parameters())


def test_decoder_cross_attention_accepts_memory():
    decoder_layer = TransformerDecoderLayer(8, 2, dim_feedforward=16)
    decoder = TransformerDecoder(decoder_layer, num_layers=2)

    memory = Tensor(np.random.default_rng(5).normal(size=(2, 6, 8)))
    tgt = Tensor(np.random.default_rng(6).normal(size=(2, 4, 8)))

    out = decoder(tgt, memory, tgt_mask=causal_mask(4))
    assert out.shape == (2, 4, 8)

    out.sum().backward()
    assert tgt.grad.shape == tgt.shape
    assert memory.grad.shape == memory.shape


def test_transformer_parameter_list_has_no_duplicates_or_constant_buffers():
    model = Transformer(
        src_vocab_size=10,
        tgt_vocab_size=10,
        d_model=4,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=8,
        max_len=5,
    )
    params = model.parameters()

    assert len(params) == len({id(param) for param in params})
    assert all(param.requires_grad for param in params)


def test_encoder_only_model_forward_backward():
    model = TransformerEncoderModel(
        vocab_size=15,
        d_model=8,
        num_heads=2,
        num_layers=2,
        dim_feedforward=16,
        max_len=10,
    )
    tokens = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])

    hidden = model(tokens, mask=causal_mask(4))
    assert hidden.shape == (2, 4, 8)

    hidden.sum().backward()
    assert all(param.grad is not None for param in model.parameters())
