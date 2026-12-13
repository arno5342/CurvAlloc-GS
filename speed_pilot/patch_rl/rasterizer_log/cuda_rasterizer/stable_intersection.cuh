#pragma once

// Preserve the historical FP32 path whenever its result is finite. In the
// screen-filter branch a valid contribution can have local coordinates outside
// FP32 range even though the physical depth and its weighted derivative fit.
// Promote only those intermediate quotients, without clipping the gradient.
__device__ __forceinline__ float stableIntersectionDepth(float2 s, float3 p, float3 tw)
{
    const float depth = (s.x * tw.x + s.y * tw.y) + tw.z;
    if (isfinite(depth)) return depth;
    if (p.z == 0.f || !isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) return depth;
    const double inv = 1.0 / static_cast<double>(p.z);
    const double sx = static_cast<double>(p.x) * inv;
    const double sy = static_cast<double>(p.y) * inv;
    return static_cast<float>((sx * static_cast<double>(tw.x) + sy * static_cast<double>(tw.y)) + static_cast<double>(tw.z));
}

__device__ __forceinline__ float stableIntersectionProduct(float coordinate, float numerator, float denominator, float upstream)
{
    if (upstream == 0.f) return 0.f;
    const float value = coordinate * upstream;
    if (isfinite(value)) return value;
    if (denominator == 0.f || !isfinite(numerator) || !isfinite(denominator)) return value;
    return static_cast<float>((static_cast<double>(numerator) / static_cast<double>(denominator)) * static_cast<double>(upstream));
}
