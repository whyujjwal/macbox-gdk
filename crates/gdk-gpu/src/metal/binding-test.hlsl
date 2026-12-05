// MacBox's host binding contract (crates/gdk-shader/src/emit/shader.rs, emit/host.rs
// root_signature_for): user data as root constants at b0 space0, root views in space 1,
// the title-memory page table t0 / written-pages bitmap u0 / view addresses t1 in space 2,
// static samplers in space 0, both heaps directly indexed.
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), " \
           "RootConstants(num32BitConstants=16, b0, space=0), " \
           "CBV(b3, space=1), SRV(t5, space=1), UAV(u2, space=1), " \
           "SRV(t0, space=2), UAV(u0, space=2), SRV(t1, space=2), " \
           "StaticSampler(s0, space=0, filter=FILTER_MIN_MAG_MIP_LINEAR)"
cbuffer UserData : register(b0, space0) { uint4 ud[4]; };
struct RootCb { uint v; };
ConstantBuffer<RootCb> root_cb : register(b3, space1);
ByteAddressBuffer root_srv : register(t5, space1);
RWByteAddressBuffer root_uav : register(u2, space1);
ByteAddressBuffer page_table : register(t0, space2);
RWByteAddressBuffer written : register(u0, space2);
ByteAddressBuffer view_addresses : register(t1, space2);
SamplerState immediate : register(s0, space0);

// BARE: no root signature in the container; the test adds one of its own.
#ifndef BARE
[RootSignature(RS)]
#endif
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    Texture2D<float4> tex = ResourceDescriptorHeap[ud[0].x];
    SamplerState heap_sampler = SamplerDescriptorHeap[ud[0].y];
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[ud[0].z];
    float4 c = tex.SampleLevel(heap_sampler, float2(0.5, 0.5), 0) + tex.SampleLevel(immediate, float2(0.25, 0.25), 0);
    uint v = asuint(c.x) + page_table.Load(i * 4) + root_cb.v + root_srv.Load(0) + view_addresses.Load(0) + ud[1].w;
    out_buf.Store(i * 4, v);
    uint x = i & 3;
    uint y = (x + 1 + 2 * ((i >> 2) & 1)) & 3;
    out_buf.Store((64 + i) * 4, asuint(tex.Load(int3(x, y, 0)).g));
    written.InterlockedOr(0, 1u);
    root_uav.Store(0, v);
}
