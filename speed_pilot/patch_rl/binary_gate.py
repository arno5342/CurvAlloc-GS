"""Decision at densification end. No scene ID, GT, mesh metrics or future samples."""

from statistics import median


def gate(mean_level, plane, coverage, mls, end=25000, window=2000):
    # coverage records have no timestamp. Require one per scheduled plane step.
    ratios = []
    if not (len(plane) == len(coverage) == len(mls)):
        raise ValueError("misaligned logs")
    for step, cov, rec in zip(plane, coverage, mls):
        t = step["iteration"]
        if t != rec["iteration"]:
            raise ValueError("misaligned MLS")
        if not end - window < t <= end:
            continue
        n, m = step["gaussians"], cov["patches"]
        k, q = rec["mls_supported"], rec["mls_queries"]
        if not (0 <= k <= q <= n and 0 <= m <= n):
            raise ValueError("invalid support counts")
        if q and m:
            ratios.append((t, n * k / (q * m)))
    if [t for t, _ in ratios] != list(range(end - window + 5, end + 1, 5)):
        raise ValueError("incomplete support window")
    density = median(x for _, x in ratios)
    score = density / 4 * mean_level
    return dict(
        support_per_patch=density,
        mean_level=mean_level,
        score=score,
        adjacent_weight=7 if score >= 0.867 else 0,
        observations=len(ratios),
    )
