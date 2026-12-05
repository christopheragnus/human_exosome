def target_lengths(rows):
    """Group measured EXO9 lengths with at most ~10% quadratic padding overhead."""
    lengths = {
        k: len(r["sequence"].replace(":", ""))
        for k, r in rows.items()
        if r["stage"] in ("pairs", "groups")
    }
    result = {}
    bound = 0
    for k, n in sorted(lengths.items(), key=lambda item: -item[1]):
        if bound * bound > 1.10 * n * n or not bound:
            bound = n
        result[k] = bound
    return result
