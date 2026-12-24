"""Sequential localization over the training windows of the current map."""
import numpy as np


def particles(query, bank, cell_probability, cells, lengths, seed, count=4096):
    """Return one map index per observation, using only observations up to that step."""
    if len(query) != len(cell_probability) or sum(lengths) != len(bank):
        raise ValueError("Inconsistent sequence or map size")
    rng = np.random.default_rng(seed)
    end = np.repeat(np.cumsum(lengths), lengths)
    position = rng.integers(len(bank), size=count)
    prediction = np.empty(len(query), dtype=int)
    strata = np.arange(count)
    # Chunk the matrix product to bound memory. Columns correspond to map points.
    for start in range(0, len(query), 64):
        similarity = query[start:start+64] @ bank.T
        for t, scores in enumerate(similarity, start):
            if t:
                step = rng.choice([0, 1, 2], count, p=[.15, .70, .15])
                proposed = position + step
                restart = (proposed >= end[position]) | (rng.random(count) < .02)
                proposed[restart] = rng.integers(len(bank), size=restart.sum())
                position = proposed

            prior = cell_probability[t, cells[position]]
            log_weight = 1.5 * (3 * scores[position] + .25 * np.log(.01 + prior))
            weights = np.exp(log_weight - log_weight.max())
            weights /= weights.sum()
            mass = np.bincount(position, weights=weights, minlength=len(bank))
            prediction[t] = mass.argmax()

            cumulative = np.cumsum(weights)
            cumulative[-1] = 1.
            points = (strata + rng.random()) / count
            position = position[np.searchsorted(cumulative, points)]
    return prediction
