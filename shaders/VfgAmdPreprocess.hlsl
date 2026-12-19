// SPDX-License-Identifier: GPL-3.0-only
// AMD VFG DirectML preprocess pass (AMD-only 0x1002; never used on NVIDIA).
// Bilinearly resizes prevTex and currTex to (flowW, flowH) with edge-clamp
// padding to (padW, padH) and writes packed FP16 NCHW [2, 3, padH, padW].

cbuffer Params : register(b0)
{
    uint flowW;
    uint flowH;
    uint padW;
    uint padH;
    uint padL;
    uint padT;
};

Texture2D<float4> prevTex : register(t0);
Texture2D<float4> currTex : register(t1);
RWByteAddressBuffer imgsPad : register(u0);
SamplerState linearClamp : register(s0);

float3 sampleFiltered(Texture2D<float4> tex, int fx, int fy, bool downscale, float invW, float invH)
{
    if (!downscale) {
        float2 uv = float2((float(fx) + 0.5f) * invW, (float(fy) + 0.5f) * invH);
        return tex.SampleLevel(linearClamp, uv, 0.0f).rgb;
    }
    // 3x3 binomial [1,2,1;2,4,2;1,2,1]/16 prefilter (matching VfgAmdMedPreprocess)
    // suppresses high-frequency aliasing when downscaling 4K -> 540p/720p into FGXEMA32.
    float u[3] = { float(fx) * invW, (float(fx) + 0.5f) * invW, (float(fx) + 1.0f) * invW };
    float v[3] = { float(fy) * invH, (float(fy) + 0.5f) * invH, (float(fy) + 1.0f) * invH };
    const float w1[3] = { 1.0f, 2.0f, 1.0f };
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    [unroll] for (uint j = 0u; j < 3u; ++j) {
        [unroll] for (uint i = 0u; i < 3u; ++i) {
            acc += (w1[j] * w1[i]) * tex.SampleLevel(linearClamp, float2(u[i], v[j]), 0.0f).rgb;
        }
    }
    return acc * (1.0f / 16.0f);
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint px0 = dtid.x * 2u;
    uint py  = dtid.y;
    uint f   = dtid.z;
    if (px0 >= padW || py >= padH || f >= 2u) return;

    uint srcW = 0u, srcH = 0u;
    prevTex.GetDimensions(srcW, srcH);
    bool downscale = (flowW < srcW || flowH < srcH);

    int fx0 = clamp(int(px0)      - int(padL), 0, int(flowW) - 1);
    int fx1 = clamp(int(px0 + 1u) - int(padL), 0, int(flowW) - 1);
    int fy  = clamp(int(py)       - int(padT), 0, int(flowH) - 1);

    float invW = 1.0f / float(flowW);
    float invH = 1.0f / float(flowH);

    float3 rgb0 = (f == 0u) ? sampleFiltered(prevTex, fx0, fy, downscale, invW, invH)
                            : sampleFiltered(currTex, fx0, fy, downscale, invW, invH);
    float3 rgb1 = (f == 0u) ? sampleFiltered(prevTex, fx1, fy, downscale, invW, invH)
                            : sampleFiltered(currTex, fx1, fy, downscale, invW, invH);

    uint planeStride = padH * padW;
    uint frameBase   = f * 3u * planeStride;
    uint rowOff      = py * padW + px0;

    uint rPack = f32tof16(rgb0.r) | (f32tof16(rgb1.r) << 16u);
    uint gPack = f32tof16(rgb0.g) | (f32tof16(rgb1.g) << 16u);
    uint bPack = f32tof16(rgb0.b) | (f32tof16(rgb1.b) << 16u);

    imgsPad.Store((frameBase + 0u * planeStride + rowOff) * 2u, rPack);
    imgsPad.Store((frameBase + 1u * planeStride + rowOff) * 2u, gPack);
    imgsPad.Store((frameBase + 2u * planeStride + rowOff) * 2u, bPack);
}
