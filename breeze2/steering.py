"""
breeze2 — steering.py
Nudge a voice description in the text encoder's embedding space.

The prompt is "[S0]<ins_bos>{description}<ins_eos>{text}", encoded in one pass.
A steering offset is added to the projected encoder vectors of the description
tokens only (strictly between <ins_bos> and <ins_eos>); the spoken text and the
CFG negative branch (which has no description) are untouched.

Directions are built from word contrasts:
    d = mean_vec(phrase_b) - mean_vec(phrase_a)
so offset = x * d moves the description by x "phrase gaps" towards phrase_b.

Large offsets swamp the description (|d| is ~0.9x the description vector), and
unrelated traits drift — e.g. a female voice turning male. Two guards:
  - lock_out(d, g, ...): remove d's component along trait directions g (Gram-Schmidt)
  - steer(..., preserve_norm=True): rescale each steered vector to its original length
"""

from contextlib import contextmanager

import torch

from .vendor.runtime import INSTRUCTION_BOS, INSTRUCTION_EOS, _to_branch, design_segments


def _instruction_token_ids(tokenizer) -> tuple[int, int]:
    ids = tokenizer.convert_tokens_to_ids([INSTRUCTION_BOS, INSTRUCTION_EOS])
    if any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise RuntimeError("tokenizer has no single-token <ins_bos>/<ins_eos>")
    return ids[0], ids[1]


def _instruction_span(row_ids: torch.Tensor, bos_id: int, eos_id: int) -> tuple[int, int] | None:
    bos = (row_ids == bos_id).nonzero()
    eos = (row_ids == eos_id).nonzero()
    if len(bos) == 0 or len(eos) == 0:
        return None
    return int(bos[0]) + 1, int(eos[0])  # exclusive end


@torch.inference_mode()
def instruction_mean(bundle: dict, phrase: str, probe_text: str) -> torch.Tensor:
    """Mean projected encoder vector over the description tokens of `phrase`."""
    model, tokenizer, device = bundle["model"], bundle["tokenizer"], bundle["device"]
    branch = _to_branch(tokenizer, model.config, device, design_segments(probe_text, phrase), None)
    embeds = model.convert_input_ids_to_embeds(branch.input_ids, branch.text_ids_mask, branch.text_ids_len)
    bos_id, eos_id = _instruction_token_ids(tokenizer)
    start, end = _instruction_span(branch.input_ids[0], bos_id, eos_id)
    return embeds[0, start:end].float().mean(dim=0)


def direction(bundle: dict, phrase_a: str, phrase_b: str, probe_text: str) -> torch.Tensor:
    """Vector pointing from phrase_a towards phrase_b."""
    return instruction_mean(bundle, phrase_b, probe_text) - instruction_mean(bundle, phrase_a, probe_text)


def lock_out(d: torch.Tensor, *locked: torch.Tensor) -> torch.Tensor:
    """d with its components along each `locked` direction removed."""
    basis: list[torch.Tensor] = []
    for v in locked:
        for b in basis:
            v = v - (v @ b) * b
        if v.norm() > 1e-8:
            basis.append(v / v.norm())
    for b in basis:
        d = d - (d @ b) * b
    return d


def gender_direction(bundle: dict, probe_text: str) -> torch.Tensor:
    """female -> male, averaged over two phrasings."""
    return (direction(bundle, "a woman", "a man", probe_text)
            + direction(bundle, "a female voice", "a male voice", probe_text)) / 2


@contextmanager
def steer(bundle: dict, offset: torch.Tensor | None, preserve_norm: bool = False):
    """Within this block, add `offset` to every description-token vector of every prompt.

    preserve_norm: rescale each steered token vector back to its original length, so
    large offsets rotate the description rather than inflate it.
    """
    model = bundle["model"]
    if offset is None:
        yield
        return
    bos_id, eos_id = _instruction_token_ids(bundle["tokenizer"])
    original = model.convert_input_ids_to_embeds

    def steered(input_ids, text_ids_mask, text_ids_len):
        embeds = original(input_ids, text_ids_mask, text_ids_len)
        for row in range(input_ids.shape[0]):
            span = _instruction_span(input_ids[row], bos_id, eos_id)
            if span is not None:
                start, end = span
                span_vecs = embeds[row, start:end]
                steered_vecs = span_vecs + offset.to(device=embeds.device, dtype=embeds.dtype)
                if preserve_norm:
                    scale = span_vecs.float().norm(dim=-1, keepdim=True) / \
                        steered_vecs.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    steered_vecs = (steered_vecs.float() * scale).to(embeds.dtype)
                embeds[row, start:end] = steered_vecs
        return embeds

    model.convert_input_ids_to_embeds = steered
    try:
        yield
    finally:
        del model.convert_input_ids_to_embeds  # drop the instance override; class method is back
