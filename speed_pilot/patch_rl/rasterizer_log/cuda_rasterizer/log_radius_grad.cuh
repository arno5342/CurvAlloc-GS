#pragma once

// Store r * dL/dT for the two radius-dependent columns. This avoids
// materializing an unrepresentable Euclidean-radius intermediate before its
// cancellation with the small radius in the rotation/log-radius chain rule.
__device__ __forceinline__ float logRadiusIntersectionProduct(
    float coordinate, float numerator, float denominator, float upstream, float radius)
{
    if (upstream == 0.f || radius == 0.f) return 0.f;
    const float value = (coordinate * upstream) * radius;
    if (isfinite(value)) return value;
    return static_cast<float>((static_cast<double>(numerator) / static_cast<double>(denominator))
        * static_cast<double>(upstream) * static_cast<double>(radius));
}

__device__ __forceinline__ bool finite3(float3 v)
{ return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }

__device__ __forceinline__ double3 cross64(double3 a, double3 b)
{ return make_double3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }

__device__ __forceinline__ void conditionIntersectionGradients(
    float3 k, float3 l, float3 p, float2 s, float3 tw, float2 pixel, float2 radius,
    float dL_dG, float G, float dL_dz, float3& gu, float3& gv, float3& gw)
{
    if (finite3(gu) && finite3(gv) && finite3(gw)) {
        gu.x*=radius.x; gu.y*=radius.y;
        gv.x*=radius.x; gv.y*=radius.y;
        gw.x*=radius.x; gw.y*=radius.y;
        return;
    }
    const double sx=static_cast<double>(p.x)/static_cast<double>(p.z);
    const double sy=static_cast<double>(p.y)/static_cast<double>(p.z);
    const double dx=(static_cast<double>(dL_dG)*(-static_cast<double>(G))*sx
        +static_cast<double>(dL_dz)*tw.x)/static_cast<double>(p.z);
    const double dy=(static_cast<double>(dL_dG)*(-static_cast<double>(G))*sy
        +static_cast<double>(dL_dz)*tw.y)/static_cast<double>(p.z);
    const double3 dp=make_double3(dx,dy,-dx*sx-dy*sy);
    const double3 dk=cross64(make_double3(l.x,l.y,l.z),dp);
    const double3 dl=cross64(dp,make_double3(k.x,k.y,k.z));
    gu=make_float3(static_cast<float>(-dk.x*radius.x),static_cast<float>(-dk.y*radius.y),static_cast<float>(-dk.z));
    gv=make_float3(static_cast<float>(-dl.x*radius.x),static_cast<float>(-dl.y*radius.y),static_cast<float>(-dl.z));
    gw=make_float3(
        static_cast<float>((pixel.x*dk.x+pixel.y*dl.x+static_cast<double>(dL_dz)*sx)*radius.x),
        static_cast<float>((pixel.x*dk.y+pixel.y*dl.y+static_cast<double>(dL_dz)*sy)*radius.y),
        static_cast<float>(pixel.x*dk.z+pixel.y*dl.z+static_cast<double>(dL_dz)));
}
