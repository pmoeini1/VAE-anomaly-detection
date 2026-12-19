import numpy as np

# each anomaly type: (min length in hours, max length in hours, function returning the new segment)
# sigma is the standard deviation of the clean training windows, so magnitudes scale with the series
ANOMALY_TYPES = {
    # short isolated jump up or down
    "spike": (1, 3, lambda s, t, L, rng, sigma: s[t:t+L] + rng.choice([-1, 1]) * rng.uniform(2, 4) * sigma),
    # meter reads zero
    "dropout": (2, 12, lambda s, t, L, rng, sigma: np.zeros(L)),
    # sustained step up or down
    "level_shift": (24, 72, lambda s, t, L, rng, sigma: s[t:t+L] + rng.choice([-1, 1]) * rng.uniform(1, 2) * sigma),
    # sensor stuck at its last value
    "flatline": (12, 48, lambda s, t, L, rng, sigma: np.full(L, s[t])),
    # normal-looking values at the wrong time of day: copy the series from 12 hours later
    "time_shift": (24, 48, lambda s, t, L, rng, sigma: s[t+12:t+12+L]),
    # extra noise on top of the normal shape
    "noise": (12, 48, lambda s, t, L, rng, sigma: s[t:t+L] + rng.normal(0, 0.5 * sigma, L)),
}


# inject n_events anomalies of one type at random, non-overlapping positions at least min_gap hours apart
# returns the modified series and a per-hour mask of injected points
def inject_anomalies(series, kind, n_events, min_gap, rng, sigma):
    min_len, max_len, make_segment = ANOMALY_TYPES[kind]
    out = series.astype(np.float64).copy()
    mask = np.zeros(len(series), dtype=bool)

    # leave room at the end for time_shift, which reads 12 hours ahead
    last_start = len(series) - max_len - 12
    events = []
    for _ in range(10_000):
        if len(events) == n_events:
            break
        t = int(rng.integers(0, last_start))
        L = int(rng.integers(min_len, max_len + 1))
        if all(t + L + min_gap <= s or s + l + min_gap <= t for s, l in events):
            events.append((t, L))
    if len(events) < n_events:
        raise ValueError(f"could only place {len(events)} of {n_events} {kind} events")

    for t, L in events:
        # segments are built from the original series, so events never feed into each other
        out[t:t+L] = np.clip(make_segment(series, t, L, rng, sigma), 0, None)
        mask[t:t+L] = True
    return out.astype(np.float32), mask
