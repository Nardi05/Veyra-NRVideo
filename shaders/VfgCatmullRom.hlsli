// SPDX-License-Identifier: GPL-3.0-only
// Ringing-clamped 5-tap Catmull-Rom warp sampler for VFG final merge passes.
// Uses Jimenez/Filmic 5 bilinear taps (center cross) with strict local min/max
// clamping to eliminate bilinear blur pulsation on generated 4K SDR/HDR10 frames
// without introducing ringing halos or out-of-gamut negative HDR values.

#ifndef VEYRA_VFG_CATMULL_ROM_HLSLI
#define VEYRA_VFG_CATMULL_ROM_HLSLI

float3 sampleWarpCatmullRom(Texture2D<float4> tex, SamplerState linearClamp,
                            float2 uv, float2 texSize, float2 invTexSize, float4 uvBounds)
{
    float2 samplePos = uv * texSize;
    float2 texPos1   = floor(samplePos - 0.5f) + 0.5f;
    float2 f         = samplePos - texPos1;

    float2 f2 = f * f;
    float2 f3 = f2 * f;
    float2 w0 = -0.5f * f + f2 - 0.5f * f3;
    float2 w1 =  1.0f - 2.5f * f2 + 1.5f * f3;
    float2 w2 =  0.5f * f + 2.0f * f2 - 1.5f * f3;
    float2 w3 = -0.5f * f2 + 0.5f * f3;

    float2 w12      = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-6f, 1e-6f));

    float2 uv0  = clamp((texPos1 - 1.0f) * invTexSize,      uvBounds.xy, uvBounds.zw);
    float2 uv3  = clamp((texPos1 + 2.0f) * invTexSize,      uvBounds.xy, uvBounds.zw);
    float2 uv12 = clamp((texPos1 + offset12) * invTexSize,  uvBounds.xy, uvBounds.zw);

    float3 c0 = tex.SampleLevel(linearClamp, float2(uv12.x, uv0.y),  0.0f).rgb;
    float3 c1 = tex.SampleLevel(linearClamp, float2(uv0.x,  uv12.y), 0.0f).rgb;
    float3 c2 = tex.SampleLevel(linearClamp, float2(uv12.x, uv12.y), 0.0f).rgb;
    float3 c3 = tex.SampleLevel(linearClamp, float2(uv3.x,  uv12.y), 0.0f).rgb;
    float3 c4 = tex.SampleLevel(linearClamp, float2(uv12.x, uv3.y),  0.0f).rgb;

    float wt0 = w12.x * w0.y;
    float wt1 = w0.x  * w12.y;
    float wt2 = w12.x * w12.y;
    float wt3 = w3.x  * w12.y;
    float wt4 = w12.x * w3.y;

    float3 res = (c0 * wt0 + c1 * wt1 + c2 * wt2 + c3 * wt3 + c4 * wt4) * rcp(wt0 + wt1 + wt2 + wt3 + wt4);
    float3 cMin = min(c2, min(min(c0, c1), min(c3, c4)));
    float3 cMax = max(c2, max(max(c0, c1), max(c3, c4)));
    return clamp(res, cMin, cMax);
}

#endif
