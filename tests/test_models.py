"""Unit tests for the language models and attention components."""

import pytest
import torch

from head import Head, MultiHeadAttention
from model import (
    BigramLanguageModel,
    Block,
    GPTLanguageModel,
    MultiHeadLanguageModel,
    SingleHeadLanguageModel,
)


@pytest.mark.parametrize(
    "model",
    [
        BigramLanguageModel(vocab_size=7),
        SingleHeadLanguageModel(vocab_size=7, n_embd=8, block_size=6),
        MultiHeadLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            block_size=6,
        ),
        GPTLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            n_layer=2,
            block_size=6,
        ),
    ],
)
def test_models_return_logits_loss_and_backpropagate(model):
    inputs = torch.randint(0, 7, (2, 6))
    targets = torch.randint(0, 7, (2, 6))

    logits, loss = model(inputs, targets)

    assert logits.shape == (2, 6, 7)
    assert loss is not None
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    "model",
    [
        BigramLanguageModel(vocab_size=7),
        SingleHeadLanguageModel(vocab_size=7, n_embd=8, block_size=6),
        MultiHeadLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            block_size=6,
        ),
        GPTLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            n_layer=2,
            block_size=6,
        ),
    ],
)
def test_models_generate_requested_number_of_tokens(model):
    initial_tokens = torch.zeros((1, 1), dtype=torch.long)

    generated = model.generate(initial_tokens, max_new_tokens=9)

    assert generated.shape == (1, 10)


@pytest.mark.parametrize(
    "model",
    [
        SingleHeadLanguageModel(vocab_size=7, n_embd=8, block_size=4),
        MultiHeadLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            block_size=4,
        ),
        GPTLanguageModel(
            vocab_size=7,
            n_embd=8,
            n_head=2,
            n_layer=1,
            block_size=4,
        ),
    ],
)
def test_attention_models_reject_inputs_longer_than_block_size(model):
    with pytest.raises(ValueError, match="exceeds block size"):
        model(torch.zeros((1, 5), dtype=torch.long))


def test_single_attention_head_preserves_expected_shape():
    head = Head(n_embd=8, head_size=4, block_size=6)

    assert head(torch.randn(2, 6, 8)).shape == (2, 6, 4)


def test_multihead_attention_preserves_embedding_width():
    attention = MultiHeadAttention(n_embd=12, n_head=3, block_size=6)

    assert attention(torch.randn(2, 6, 12)).shape == (2, 6, 12)


def test_attention_does_not_use_future_positions():
    torch.manual_seed(12)
    attention = MultiHeadAttention(n_embd=8, n_head=2, block_size=6)
    original = torch.randn(1, 6, 8)
    changed_future = original.clone()
    changed_future[:, 4:] = torch.randn(1, 2, 8)

    with torch.no_grad():
        original_output = attention(original)
        changed_output = attention(changed_future)

    assert torch.allclose(
        original_output[:, :4],
        changed_output[:, :4],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("n_embd", "n_head", "message"),
    [
        (8, 0, "positive"),
        (7, 2, "divisible"),
    ],
)
def test_multihead_attention_validates_head_configuration(
    n_embd,
    n_head,
    message,
):
    with pytest.raises(ValueError, match=message):
        MultiHeadAttention(n_embd=n_embd, n_head=n_head, block_size=4)


def test_block_preserves_shape():
    block = Block(n_embd=12, n_head=3, block_size=6)

    assert block(torch.randn(2, 6, 12)).shape == (2, 6, 12)


def test_gpt_does_not_use_future_positions():
    # A language model must predict position t from positions <= t only.
    # Changing later characters must not change earlier predictions.
    torch.manual_seed(3)
    model = GPTLanguageModel(
        vocab_size=7, n_embd=8, n_head=2, n_layer=2, block_size=6
    )
    original = torch.randint(0, 7, (1, 6))
    changed_future = original.clone()
    changed_future[:, 4:] = (original[:, 4:] + 1) % 7

    with torch.no_grad():
        original_logits, _ = model(original)
        changed_logits, _ = model(changed_future)

    assert torch.allclose(original_logits[:, :4], changed_logits[:, :4], atol=1e-6)


def test_gpt_rejects_zero_layers():
    with pytest.raises(ValueError, match="n_layer"):
        GPTLanguageModel(vocab_size=7, n_embd=8, n_head=2, n_layer=0, block_size=4)


def test_gpt_learns_a_repeating_pattern():
    # "abcd" repeated is fully predictable from the previous character, so a
    # working model and training step must drive the loss close to zero.
    # Before training, the loss is about ln(4) = 1.39 (a uniform guess).
    torch.manual_seed(0)
    data = torch.tensor([0, 1, 2, 3] * 4)
    inputs, targets = data[:-1].unsqueeze(0), data[1:].unsqueeze(0)
    model = GPTLanguageModel(
        vocab_size=4, n_embd=16, n_head=2, n_layer=2, block_size=15
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(100):
        _, loss = model(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.05
