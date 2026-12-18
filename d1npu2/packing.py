"""Plan consecutive question sets for FastFlowLM's 256-row attention and 512-row GEMMs."""


def _plan(first, following):
    """Return exclusive question boundaries. Do not regroup on a tie with 12 per set."""
    n = len(first)
    # For each prefix, keep the best plan for each final submission occupancy.
    # One unit is 256 rows and a submission holds 16 units.
    best = [{} for _ in range(n + 1)]
    best[0][0] = (0, 0, 0, 0, None)
    fixed = []
    for start in range(n):
        length = first[start]
        for end in range(start + 1, min(start + 16, n) + 1):
            if end > start + 1:
                length += following[end - 1]
            if length > 4096:
                break
            units = (length + 255) // 256
            if start % 12 == 0 and end == min(n, start + 12):
                fixed.append((end, units))
            for used, (rounds, calls, sets, squares, _) in best[start].items():
                new_call = not used or used + units > 16
                before = 0 if new_call else used
                after = before + units
                extra = (after + 1) // 2 - (before + 1) // 2
                score = (rounds + extra, calls + new_call, sets + 1, squares + length**2)
                if after not in best[end] or score < best[end][after][:4]:
                    best[end][after] = (*score, (start, used))

    if not best[n]:
        raise ValueError("Input exceeds 4096 tokens even after splitting questions")
    used = min(best[n], key=lambda k: best[n][k][:4])
    if len(fixed) == (n + 11) // 12:
        blocks = current = 0
        for _, units in fixed:
            if current + units > 16:
                blocks += (current + 1) // 2
                current = 0
            current += units
        if blocks + (current + 1) // 2 <= best[n][used][0]:
            return [end for end, _ in fixed]

    ends = []
    while n:
        ends.append(n)
        n, used = best[n][used][-1]
    return ends[::-1]


def question_groups(encoder, state, items, image_tokens, adaptive):
    if not adaptive:
        for start in range(0, len(items), 12):
            yield dict(items[start:start + 12])
        return

    # Tokenize across the prefix boundary exactly as the checkpoint's pack_set does.
    prefix, header = encoder._prefix(state, image_tokens)
    _, layouts = encoder._layouts(dict(items))
    encode = encoder.tokenizer.encode
    first = [len(encode(prefix + suffix)) for suffix, _ in layouts]
    following = [len(encode(header + suffix)) for suffix, _ in layouts]
    start = 0
    for end in _plan(first, following):
        yield dict(items[start:end])
        start = end
