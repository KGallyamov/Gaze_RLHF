import torch


def get_attention_distribution(
    response: torch.Tensor, query: torch.Tensor, attention: torch.Tensor
) -> torch.Tensor:
    """
    Compute the ABC attention map for a given response and query.

    Args:
        response (torch.Tensor): The response tensor.
        query (torch.Tensor): The query tensor.
        attention (torch.Tensor): The attention tensor.

    Returns:
        torch.Tensor: The attention distribution.

    """
    attention = attention.squeeze().cpu().detach().numpy()
    attention_matrix = attention[
        len(query) : len(query) + len(response),
        len(query) : len(query) + len(response),
    ]
    attention_map = attention_matrix[-1, :]  # / attention_matrix[-1, :].sum()

    out = torch.zeros_like(response, dtype=float)
    if len(attention_map) == len(out):
        out += torch.tensor(attention_map, device=out.device)
    elif len(attention_map) < len(out):
        out[len(out) - len(attention_map) :] += torch.tensor(
            attention_map, device=out.device
        )
    else:
        out += torch.tensor(
            attention_map[len(attention_map) - len(out) :], device=out.device
        )

    return (out / out.sum()).detach()


def get_generator_attention_distribution(
    response: torch.Tensor,
    query: torch.Tensor,
    attention: torch.Tensor,
    last_only: bool = False,
) -> torch.Tensor:
    """
    Compute the ABC-D attention distribution for a generator given a response and query.

    Args:
        response (torch.Tensor): The response tensor.
        query (torch.Tensor): The query tensor.
        attention (torch.Tensor): The attention tensor.
        last_only (bool, optional): Whether to consider only the last tokens attention
        map, otherwise weighted average over generation. Defaults to False.

    Returns:
        torch.Tensor: The attention distribution.

    """
    out = torch.zeros_like(response, dtype=float)

    if last_only:
        attention_map = attention[-1][-1].squeeze().mean(0)[len(query) :]
        attention_map = torch.cat(
            (torch.zeros(1, device=attention_map.device), attention_map), 0
        )

    else:
        attention_matrix = torch.zeros((len(response), len(response)))

        for i, token_att in enumerate(attention[1:]):
            att_map = token_att[-1].squeeze().mean(0)[len(query) :]
            attention_matrix[i + 1, 1 : len(att_map) + 1] = att_map

        weight = torch.nan_to_num(1 / (attention_matrix != 0).sum(axis=0), posinf=0)
        attention_map = (attention_matrix * weight).sum(axis=0)

    if len(attention_map) == len(out):
        out += torch.tensor(attention_map, device=out.device)
    elif len(attention_map) < len(out):
        out[len(out) - len(attention_map) :] += torch.tensor(
            attention_map, device=out.device
        )
    else:
        out += torch.tensor(
            attention_map[len(attention_map) - len(out) :], device=out.device
        )

    return (out / out.sum()).detach()


def get_token_char_spans(tokenizer, token_ids: list) -> list:
    spans = []
    start = 0
    for index in range(1, len(token_ids) + 1):
        end = max(
            start, len(tokenizer.decode(token_ids[:index], skip_special_tokens=True))
        )
        spans.append((start, end))
        start = end
    return spans


def get_token_gaze_features(
    fixations_predictor,
    response: torch.Tensor,
    response_text: str,
    response_tokenizer,
) -> torch.Tensor:
    fixations, _, _, _, text_tokenized_fix, _ = (
        fixations_predictor._compute_mapped_fixations(sentences=[response_text])
    )
    char_features = torch.zeros(len(response_text), fixations.shape[-1], dtype=float)
    for token_index, values in enumerate(fixations[0].float().cpu().tolist()):
        word = text_tokenized_fix.token_to_word(0, token_index)
        span = None if word is None else text_tokenized_fix.word_to_chars(0, word)
        if span is not None and span.end > span.start:
            char_features[span.start : span.end] += torch.tensor(
                values, dtype=float
            ) / (span.end - span.start)
    return torch.stack(
        [
            char_features[start:end].sum(dim=0)
            for start, end in get_token_char_spans(response_tokenizer, response.tolist())
        ]
    )


def get_cross_tokenizer_attention_distribution(
    response: torch.Tensor,
    response_text: str,
    response_tokenizer,
    attention: torch.Tensor,
    attention_mask: torch.Tensor,
    rm_text: str,
    rm_offsets: torch.Tensor,
) -> torch.Tensor:
    prefix = attention.shape[-1] - attention_mask.shape[-1]
    mask = attention_mask.tolist()
    row = (
        attention[prefix + max(i for i, m in enumerate(mask) if m), prefix:]
        .float()
        .cpu()
        .tolist()
    )
    response_start = rm_text.rfind(response_text.strip())
    shift = len(response_text) - len(response_text.lstrip()) - response_start

    char_weights = torch.zeros(len(response_text), dtype=float)
    if response_start >= 0 and response_text.strip():
        for weight, (start, end), keep in zip(row, rm_offsets.tolist(), mask):
            start, end = max(start + shift, 0), min(end + shift, len(response_text))
            if keep and end > start:
                char_weights[start:end] += weight / (end - start)

    out = torch.tensor(
        [
            char_weights[start:end].sum().item()
            for start, end in get_token_char_spans(response_tokenizer, response.tolist())
        ],
        dtype=float,
    )
    if out.sum() <= 0:
        out[-1] = 1.0
    return out / out.sum()
