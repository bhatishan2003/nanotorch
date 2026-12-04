from .tensor import Tensor, Conv2DTensor, HuberTensor
import copy
import math
import numpy as np
from abc import ABC, abstractmethod

class BaseLayer(ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self):
        """Collect direct Tensor parameters and parameters of child layers"""
        params = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor):
                params.append(value)
            elif isinstance(value, BaseLayer):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Tensor):
                        params.append(item)
                    elif isinstance(item, BaseLayer):
                        params.extend(item.parameters())
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, Tensor):
                        params.append(item)
                    elif isinstance(item, BaseLayer):
                        params.extend(item.parameters())
        return params
    
    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()


class LinearLayer(BaseLayer):
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        # He/Kaiming init: zero-centered and scaled by fan-in, matches the
        # ReLU activations most models here stack this layer with. The
        # previous np.random.rand(...) was uniform on [0, 1) with no
        # scaling -- all-positive, unscaled weights bias every unit's
        # pre-activation toward the same sign and magnitude regardless of
        # input, which made deeper stacks (e.g. CNN's two LinearLayers)
        # collapse to predicting the same output for every input.
        self.weight = Tensor(np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size))
        self.bias = Tensor(np.zeros((1, output_size)))
    
    def forward(self, x):
        # Bias broadcasting works for both (batch, features) and
        # (batch, seq_len, features) inputs.
        return (x @ self.weight) + self.bias


class MSELoss:
    def __init__(self):
        pass
    
    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)
    
    def forward(self, y_true, y_pred):
        return ((y_true - y_pred)**2).mean()


class MAELoss:
    """
    Mean Absolute Error (MAE)
    Can be used as loss or metric
    """
    def __init__(self):
        pass

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        return (y_true - y_pred).abs().mean()

class L1Loss:
    def __init__(self):
        pass
    
    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)
    
    def forward(self, y_true, y_pred):
        return (y_true - y_pred).abs().mean()

class CrossEntropyLoss:
    """
    Cross-entropy loss for multi-class classification.
    y_true: one-hot encoded targets, same shape as y_pred
    y_pred: raw logits (softmax applied internally)
    """
    def __init__(self):
        pass

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        log_probs = y_pred.log_softmax(axis=-1)
        return -((y_true * log_probs).sum(axis=1).mean())


class HuberLoss:
    """
    Smooth L1 / Huber loss: quadratic near zero, linear for large
    residuals -- less sensitive to outliers than MSE while staying
    differentiable at zero (unlike MAE).
    """
    def __init__(self, delta=1.0):
        self.delta = delta

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        return HuberTensor(y_true - y_pred, delta=self.delta).mean()


class EarlyStopping:
    """
    Early stopping based on training loss
    """
    def __init__(self, patience=10, min_delta=0.0):
        """
        patience: epochs to wait after last improvement
        min_delta: minimum loss decrease to be considered improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.counter = 0
        self.should_stop = False

    def step(self, current_loss):
        """
        Call once per epoch with training loss
        """
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True


class RNNLayer(BaseLayer):
    """
    Vanilla RNN (many-to-one)
    Matches: nn.RNN(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        # x_t → h_t
        self.weight_x = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        # h_{t-1} → h_t
        self.weight_h = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_x = Tensor(np.zeros((hidden_size)))
        self.bias_h = Tensor(np.zeros((hidden_size)))
    
    def forward(self, x, hidden_state):
        out_1, out_2 = x @ self.weight_x, hidden_state @ self.weight_h
        for i in range(x.shape[0]):
            out_1[i] = out_1[i] + self.bias_x
            out_2[i] = out_2[i] + self.bias_h
        return (out_1 + out_2).tanh()


class LSTMLayer(BaseLayer):
    """
    Vanilla LSTM (many-to-one)
    Matches: nn.LSTM(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Input gate
        self.weight_xi = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hi = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_i = Tensor(np.zeros((hidden_size)))

        # Forget gate
        self.weight_xf = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hf = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_f = Tensor(np.zeros((hidden_size)))

        # Candidate cell state
        self.weight_xg = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hg = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_g = Tensor(np.zeros((hidden_size)))

        # Output gate
        self.weight_xo = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_ho = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_o = Tensor(np.zeros((hidden_size)))

    def _gate(self, x, hidden_state, weight_x, weight_h, bias):
        out_1, out_2 = x @ weight_x, hidden_state @ weight_h
        for i in range(x.shape[0]):
            out_1[i] = out_1[i] + bias
        return out_1 + out_2

    def forward(self, x, hidden_state, cell_state):
        i_t = self._gate(x, hidden_state, self.weight_xi, self.weight_hi, self.bias_i).sigmoid()
        f_t = self._gate(x, hidden_state, self.weight_xf, self.weight_hf, self.bias_f).sigmoid()
        g_t = self._gate(x, hidden_state, self.weight_xg, self.weight_hg, self.bias_g).tanh()
        o_t = self._gate(x, hidden_state, self.weight_xo, self.weight_ho, self.bias_o).sigmoid()

        cell_state = (f_t * cell_state) + (i_t * g_t)
        hidden_state = o_t * cell_state.tanh()

        return hidden_state, cell_state


class GRULayer(BaseLayer):
    """
    Vanilla GRU (many-to-one)
    Matches: nn.GRU(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Reset gate
        self.weight_xr = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hr = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_r = Tensor(np.zeros((hidden_size)))

        # Update gate
        self.weight_xz = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hz = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_z = Tensor(np.zeros((hidden_size)))

        # Candidate hidden state
        self.weight_xn = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hn = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_n = Tensor(np.zeros((hidden_size)))

    def _gate(self, x, hidden_state, weight_x, weight_h, bias):
        out_1, out_2 = x @ weight_x, hidden_state @ weight_h
        for i in range(x.shape[0]):
            out_1[i] = out_1[i] + bias
        return out_1 + out_2

    def forward(self, x, hidden_state):
        r_t = self._gate(x, hidden_state, self.weight_xr, self.weight_hr, self.bias_r).sigmoid()
        z_t = self._gate(x, hidden_state, self.weight_xz, self.weight_hz, self.bias_z).sigmoid()

        x_n = x @ self.weight_xn
        for i in range(x.shape[0]):
            x_n[i] = x_n[i] + self.bias_n
        h_n = hidden_state @ self.weight_hn

        n_t = (x_n + r_t * h_n).tanh()

        # (1 - z_t) * n_t + z_t * hidden_state, rewritten without a scalar
        # constant since Tensor has no scalar add/sub -- algebraically
        # identical: n_t + z_t * (hidden_state - n_t).
        return n_t + z_t * (hidden_state - n_t)


class Conv2DLayer(BaseLayer):
    """
    2D Convolution Layer (with stride)
    Input:  (B, C_in, H, W)
    Output: (B, C_out, H_out, W_out)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        kh, kw = kernel_size

        self.weight = Tensor(
            np.random.randn(out_channels, in_channels, kh, kw) * 0.01
        )
        self.bias = Tensor(np.zeros(out_channels))

    def forward(self, x):
        return Conv2DTensor(x, self.weight, self.bias, stride=self.stride)

class BaseModel(ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        pass
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self):
        """Collect parameters from direct child layers"""
        params = []
        for value in self.__dict__.values():
            if isinstance(value, BaseLayer):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, BaseLayer):
                        params.extend(item.parameters())
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, BaseLayer):
                        params.extend(item.parameters())
        return params


# ---------------------------------------------------------------------------
# Transformer building blocks
# ---------------------------------------------------------------------------


def gelu(x):
    """
    Gaussian Error Linear Unit using the tanh approximation.

    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))

    Composed from existing Tensor ops, so gradients come for free.
    """
    inner = (x + 0.044715 * (x ** 3)) * math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + inner.tanh())


def causal_mask(size):
    """Boolean lower-triangular mask; ``True`` means "may attend"."""
    return np.tril(np.ones((size, size), dtype=bool))


class LayerNorm(BaseLayer):
    """
    Layer normalization over the trailing ``normalized_shape`` dimensions.

    Input:  (..., *normalized_shape)
    Output: same shape
    """

    def __init__(self, normalized_shape, eps=1e-5):
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = Tensor(np.ones(self.normalized_shape))
        self.bias = Tensor(np.zeros(self.normalized_shape))

    def forward(self, x):
        ndim = x.data.ndim
        axes = tuple(range(ndim - len(self.normalized_shape), ndim))
        mean = x.mean(axis=axes, keepdims=True)
        variance = ((x - mean) ** 2).mean(axis=axes, keepdims=True)
        normalized = (x - mean) / ((variance + self.eps) ** 0.5)
        return normalized * self.weight + self.bias


class Embedding(BaseLayer):
    """
    Token embedding table.

    ``indices`` may be a numpy array / list of integers or an integer Tensor.
    Output shape is ``indices.shape + (embedding_dim,)``.
    """

    def __init__(self, num_embeddings, embedding_dim):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Tensor(np.random.randn(num_embeddings, embedding_dim) * 0.02)

    def forward(self, indices):
        indices = indices.data if isinstance(indices, Tensor) else np.asarray(indices)
        indices = np.asarray(indices, dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= self.num_embeddings):
            raise IndexError("embedding index out of range")
        return self.weight[indices]


class PositionalEncoding(BaseLayer):
    """
    Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    Adds a (1, seq_len, d_model) signal to an input of shape
    (batch, seq_len, d_model) or (seq_len, d_model).
    """

    def __init__(self, d_model, max_len=5000):
        position = np.arange(max_len)[:, None]
        div_term = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term[: d_model // 2])
        # Stored as numpy so it is not picked up by parameters().
        self._pe = pe[None, :, :]

    def forward(self, x):
        seq_len = x.shape[-2]
        if seq_len > self._pe.shape[1]:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self._pe.shape[1]}"
            )
        return x + Tensor(self._pe[:, :seq_len, :], requires_grad=False)


class MultiHeadAttention(BaseLayer):
    """
    Scaled dot-product multi-head attention.

    Inputs:
        query: (batch, tgt_len, d_model)
        key:   (batch, src_len, d_model), defaults to ``query``
        value: (batch, src_len, d_model), defaults to ``key``
        mask:  boolean array broadcastable to (batch, heads, tgt_len, src_len);
               ``True`` positions are allowed to attend.

    Output: (batch, tgt_len, d_model)
    """

    def __init__(self, d_model, num_heads):
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = LinearLayer(d_model, d_model)
        self.key = LinearLayer(d_model, d_model)
        self.value = LinearLayer(d_model, d_model)
        self.out = LinearLayer(d_model, d_model)

    def _split_heads(self, x):
        batch, seq_len, _ = x.shape
        x = x.reshape(batch, seq_len, self.num_heads, self.head_dim)
        return x.transpose(0, 2, 1, 3)  # (batch, heads, seq_len, head_dim)

    def _merge_heads(self, x):
        batch, heads, seq_len, head_dim = x.shape
        x = x.transpose(0, 2, 1, 3)  # (batch, seq_len, heads, head_dim)
        return x.reshape(batch, seq_len, heads * head_dim)

    def forward(self, query, key=None, value=None, mask=None):
        key = query if key is None else key
        value = key if value is None else value

        q = self._split_heads(self.query(query))
        k = self._split_heads(self.key(key))
        v = self._split_heads(self.value(value))

        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(self.head_dim))

        if mask is not None:
            mask = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
            scores = scores.where(mask.astype(bool), Tensor(-1e9, requires_grad=False))

        attention = scores.softmax(axis=-1)
        context = self._merge_heads(attention @ v)
        return self.out(context)


class FeedForward(BaseLayer):
    """Position-wise feed-forward network: Linear -> activation -> Linear."""

    def __init__(self, d_model, dim_feedforward=None, activation="gelu"):
        self.dim_feedforward = dim_feedforward or 4 * d_model
        self.activation = activation
        self.linear1 = LinearLayer(d_model, self.dim_feedforward)
        self.linear2 = LinearLayer(self.dim_feedforward, d_model)

    def forward(self, x):
        hidden = self.linear1(x)
        if self.activation == "gelu":
            hidden = gelu(hidden)
        elif self.activation == "relu":
            hidden = hidden.relu()
        elif self.activation != "identity":
            raise ValueError(f"unknown activation: {self.activation}")
        return self.linear2(hidden)


class TransformerEncoderLayer(BaseLayer):
    """
    Single transformer encoder layer.

    ``norm_first=True`` uses pre-norm (the more common, easier-to-train
    variant); ``False`` uses the original post-norm formulation.
    """

    def __init__(self, d_model, num_heads, dim_feedforward=None, norm_first=True):
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, dim_feedforward)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm_first = norm_first

    def forward(self, x, mask=None):
        if self.norm_first:
            x = x + self.self_attn(self.norm1(x), mask=mask)
            x = x + self.feed_forward(self.norm2(x))
        else:
            x = self.norm1(x + self.self_attn(x, mask=mask))
            x = self.norm2(x + self.feed_forward(x))
        return x


class TransformerDecoderLayer(BaseLayer):
    """
    Single transformer decoder layer with masked self-attention and
    encoder-decoder (cross) attention.
    """

    def __init__(self, d_model, num_heads, dim_feedforward=None, norm_first=True):
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, dim_feedforward)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.norm_first = norm_first

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        if self.norm_first:
            x = x + self.self_attn(self.norm1(x), mask=tgt_mask)
            x = x + self.cross_attn(
                self.norm2(x), key=memory, value=memory, mask=memory_mask
            )
            x = x + self.feed_forward(self.norm3(x))
        else:
            x = self.norm1(x + self.self_attn(x, mask=tgt_mask))
            x = self.norm2(
                x + self.cross_attn(x, key=memory, value=memory, mask=memory_mask)
            )
            x = self.norm3(x + self.feed_forward(x))
        return x


class TransformerEncoder(BaseLayer):
    """Stack of ``num_layers`` independently-initialized encoder layers."""

    def __init__(self, encoder_layer, num_layers):
        self.layers = [copy.deepcopy(encoder_layer) for _ in range(num_layers)]

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class TransformerDecoder(BaseLayer):
    """Stack of ``num_layers`` independently-initialized decoder layers."""

    def __init__(self, decoder_layer, num_layers):
        self.layers = [copy.deepcopy(decoder_layer) for _ in range(num_layers)]

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        return x


class Transformer(BaseLayer):
    """
    Full encoder-decoder transformer.

    Token ids of shape (batch, seq_len) go in; logits of shape
    (batch, tgt_len, tgt_vocab_size) come out. Use ``causal_mask(tgt_len)``
    as ``tgt_mask`` for autoregressive decoding.
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=64,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=None,
        max_len=5000,
        norm_first=True,
    ):
        self.d_model = d_model
        self.src_embedding = Embedding(src_vocab_size, d_model)
        self.tgt_embedding = Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward, norm_first=norm_first
        )
        decoder_layer = TransformerDecoderLayer(
            d_model, num_heads, dim_feedforward, norm_first=norm_first
        )
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers)
        self.output_projection = LinearLayer(d_model, tgt_vocab_size)

    def forward(
        self,
        src,
        tgt,
        src_mask=None,
        tgt_mask=None,
        memory_mask=None,
    ):
        src = self.positional_encoding(self.src_embedding(src))
        memory = self.encoder(src, mask=src_mask)

        tgt = self.positional_encoding(self.tgt_embedding(tgt))
        output = self.decoder(
            tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask
        )
        return self.output_projection(output)


class TransformerEncoderModel(BaseLayer):
    """
    Encoder-only transformer (BERT-style): token ids in, contextual hidden
    states of shape (batch, seq_len, d_model) out.
    """

    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        dim_feedforward=None,
        max_len=5000,
        norm_first=True,
    ):
        self.embedding = Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward, norm_first=norm_first
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers)
        self.norm = LayerNorm(d_model)

    def forward(self, tokens, mask=None):
        x = self.positional_encoding(self.embedding(tokens))
        return self.norm(self.encoder(x, mask=mask))
