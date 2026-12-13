
#pragma once

// Keep a margin for FP32 division, products, log and exp near the threshold.
// Invalid data and numerically extreme intersections use the original path.
__device__ __forceinline__ float earlyAlphaLimit(float opacity)
{
    constexpr float cutoff = 1.0f / 255.0f;
    if (!(opacity >= 0.0f && opacity <= 1.0f))
        return -2.0f;
    if (opacity < cutoff)
        return -1.0f;
    return 2.0f * logf(255.0f * opacity) + 0.01f;
}


__device__ __forceinline__ bool rejectEarlyAlpha(float limit, float rho_screen, float3 p)
{
    // NaN comparisons fail closed; the z interval keeps its square normal.
    const float az = fabsf(p.z);
    return limit > 0.0f && rho_screen > limit &&
        az >= 1e-15f && az < 1e15f &&
        (p.x * p.x + p.y * p.y) > limit * (p.z * p.z);
}
