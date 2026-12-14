#include "kernel_operator.h"
#include "e8_wave5_vector_layout.h"
#include "e8_fullorbit_abi.h"
#if defined(__CCE_AICORE__)
#include "e8_vector_rotation.h"
#include "e8_projection.h"
#include "e8_rot_cube.h"
namespace e8_wave5_vector {
using namespace AscendC;

static_assert(KFC_C310_SSBUF == 1, "Direct SSBUF UB to L1 required");
__aicore__ inline void StatusSchedule(GM_ADDR diagnostics,unsigned role,unsigned rows,unsigned done,uint64_t started) {
    auto pointer = reinterpret_cast<__gm__ uint32_t*>(diagnostics) + role * 32;
    pointer[0] = 1;
    pointer[1] = rows;
    pointer[2] = rows * 32;
    pointer[3] = done;
    auto ticks = reinterpret_cast<__gm__ uint64_t*>(pointer + 4);
    ticks[0] = started;
    ticks[1] = GetSystemCycle();
    GlobalTensor<uint32_t> status;
    status.SetGlobalBuffer(pointer,32);
    DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(status);
}

__aicore__ inline void JoinSchedule() {
    SetFlag<HardEvent::V_S>(3);
    WaitFlag<HardEvent::V_S>(3);
    DataSyncBarrier<MemDsbT::UB>();
}
__aicore__ inline void CopyInMicro(LocalTensor<uint8_t> arena, GM_ADDR aux) {
    GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(aux)+512,13312);
    DataCopy(arena[e8::kAux],src,13312);
}
template<unsigned Slot,unsigned Batch> __aicore__ inline void PackSchedule(__ubuf__ uint8_t* mem) {
    using L=e8::Layout<Slot,Batch>;
    asc_vf_call<e8_fullorbit::CanonicalVF<L>>(mem,64*Batch);
    JoinSchedule();
    asc_vf_call<e8_fullorbit::PackVF<L>>(mem);
    JoinSchedule();
}
template<unsigned Slot> __aicore__ inline void SendMicro(LocalTensor<uint8_t> arena,unsigned lane) {
    using S=e8::SlotView<Slot>;
    LocalTensor<float> target(TPosition::A1,S::qL1+8192*lane,2048);
    DataCopy(target,arena[S::packed].template ReinterpretCast<float>(),DataCopyParams{1,256,0,0});
}
template<unsigned Slot> __aicore__ inline void ReceiveRotation(LocalTensor<uint8_t> arena,unsigned lane) {
    auto mem=reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr());
    CrossCoreWaitFlag(9);
    asc_vf_call<e8_vector::SnapshotVF>(reinterpret_cast<__ubuf__ float*>(mem),reinterpret_cast<__ubuf__ float*>(mem+e8::SlotView<Slot>::query));
    JoinSchedule();
    CrossCoreSetFlag<2,PIPE_V>(10);
    e8_vector::NormalizeOnlySchedule<Slot>(arena);
    WaitFlag<HardEvent::MTE3_V>(2+Slot);
    PackSchedule<Slot,0>(mem);
    PackSchedule<Slot,1>(mem);
    PackSchedule<Slot,2>(mem);
    PackSchedule<Slot,3>(mem);
    CrossCoreWaitFlag(4+Slot);
    SetFlag<HardEvent::V_MTE3>(2+Slot);
    WaitFlag<HardEvent::V_MTE3>(2+Slot);
    SendMicro<Slot>(arena,lane);
    SetFlag<HardEvent::MTE3_V>(2+Slot);
    CrossCoreSetFlag<2,PIPE_MTE3>(2+Slot);
}
template<unsigned Slot,unsigned Batch> __aicore__ inline void SelectSchedule(__ubuf__ uint8_t* mem) {
    asc_vf_call<e8_fullorbit::SelectVF<e8::Layout<Slot,Batch>>>(mem);
    JoinSchedule();
}
template<unsigned Slot,unsigned Batch> __aicore__ inline void EncodeSchedule(__ubuf__ uint8_t* mem) {
    using L=e8::Layout<Slot,Batch>;
    asc_vf_call<e8_fullorbit::RestoreVF<L>>(mem);
    JoinSchedule();
    asc_vf_call<e8_fullorbit::LookupVF<L>>(mem,64*Batch);
    JoinSchedule();
}
template<unsigned Slot> __aicore__ inline void CopyOutMicro(LocalTensor<uint8_t> arena,GM_ADDR labels,GM_ADDR sigma,unsigned strip,unsigned subblock) {
    GlobalTensor<uint16_t> labelTarget;
    GlobalTensor<float> sigmaTarget;
    labelTarget.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(labels) + (strip * 16 + subblock * 8) * 32,256);
    sigmaTarget.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma) + strip * 16 + subblock * 8,8);
    DataCopy(labelTarget,arena[e8::SlotView<Slot>::labels].template ReinterpretCast<uint16_t>(),256);
    DataCopy(sigmaTarget,arena[e8::SlotView<Slot>::sigma].template ReinterpretCast<float>(),8);

}
template<unsigned Slot> __aicore__ inline void ReceiveProjection(LocalTensor<uint8_t> arena,GM_ADDR labels,GM_ADDR sigma,unsigned strip,unsigned lane) {
    auto mem=reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr());
    CrossCoreWaitFlag(9);
    SelectSchedule<Slot,0>(mem);
    SelectSchedule<Slot,1>(mem);
    SelectSchedule<Slot,2>(mem);
    SelectSchedule<Slot,3>(mem);
    CrossCoreSetFlag<2,PIPE_V>(10);
    EncodeSchedule<Slot,0>(mem);
    EncodeSchedule<Slot,1>(mem);
    EncodeSchedule<Slot,2>(mem);
    EncodeSchedule<Slot,3>(mem);
    SetFlag<HardEvent::V_MTE3>(Slot);
    WaitFlag<HardEvent::V_MTE3>(Slot);
    CopyOutMicro<Slot>(arena,labels,sigma,strip,lane);
    SetFlag<HardEvent::MTE3_V>(Slot);
}
template<unsigned Slot> __aicore__ inline void Prime() {
    SetFlag<HardEvent::MTE3_V>(Slot);
    SetFlag<HardEvent::MTE3_V>(2+Slot);
}
template<unsigned Slot> __aicore__ inline void Drain() {
    CrossCoreWaitFlag(4+Slot);
    WaitFlag<HardEvent::MTE3_V>(Slot);
    WaitFlag<HardEvent::MTE3_V>(2+Slot);
}
__aicore__ inline void VectorSchedule(LocalTensor<uint8_t> arena,GM_ADDR aux,GM_ADDR labels,GM_ADDR sigma,unsigned strips,unsigned lane) {
    CopyInMicro(arena,aux);
    SetFlag<HardEvent::MTE2_V>(2);
    Prime<0>();
    if (strips>1) Prime<1>();
    CrossCoreSetFlag<2,PIPE_V>(8);
    WaitFlag<HardEvent::MTE2_V>(2);
    ReceiveRotation<0>(arena,lane);
    if (strips==1) {
        ReceiveProjection<0>(arena,labels,sigma,0,lane);
        Drain<0>();
    } else {
        ReceiveRotation<1>(arena,lane);
        unsigned j=0;
        for (;j+3<strips;j+=2) {
            ReceiveProjection<0>(arena,labels,sigma,j,lane);
            ReceiveRotation<0>(arena,lane);
            ReceiveProjection<1>(arena,labels,sigma,j+1,lane);
            ReceiveRotation<1>(arena,lane);
        }
        ReceiveProjection<0>(arena,labels,sigma,j,lane);
        if (strips&1) {
            ReceiveRotation<0>(arena,lane);
            ReceiveProjection<1>(arena,labels,sigma,j+1,lane);
            ReceiveProjection<0>(arena,labels,sigma,j+2,lane);
        } else ReceiveProjection<1>(arena,labels,sigma,j+1,lane);
        Drain<0>(); Drain<1>();
    }
    SetFlag<HardEvent::MTE3_S>(5); WaitFlag<HardEvent::MTE3_S>(5);
    SetFlag<HardEvent::V_S>(5); WaitFlag<HardEvent::V_S>(5);
}
}
#endif
#if !defined(__CCE_AICORE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
extern "C" __global__ __aicore__ void e8_wave5_full(GM_ADDR raw,GM_ADDR tables,GM_ADDR metadata,GM_ADDR reserved,GM_ADDR sigma,GM_ADDR labels,GM_ADDR diagnostics,unsigned strips,unsigned validRows,unsigned paddedRows,unsigned panelCount) {
    (void)metadata;

#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    unsigned ratio=1;
    if ASCEND_IS_AIV { ratio=2; }
    if (!e8::Active(AscendC::GetBlockIdx(),ratio,strips,validRows,paddedRows,panelCount)) return;
    AscendC::InitSocState();
    auto started = AscendC::GetSystemCycle();
    if ASCEND_IS_AIC {
        __cbuf__ bfloat16_t l1[181248/2] __attribute__((aligned(512)));
        __ca__ bfloat16_t left[49152/2] __attribute__((aligned(512)));
        __cb__ bfloat16_t right[65536/2] __attribute__((aligned(512)));
        __cc__ float accumulator[98304/4] __attribute__((aligned(1024)));
        e8_rot_cube::CubeSchedule({l1,left,right,accumulator},raw,tables,reserved,strips);
        e8_wave5_vector::StatusSchedule(diagnostics,0,0,1,started);
    }
    if ASCEND_IS_AIV {
        unsigned subblock = AscendC::GetSubBlockIdx();
        e8_wave5_vector::StatusSchedule(diagnostics,subblock + 1,0,0,started);
        AscendC::LocalMemAllocator<> allocator;
        auto arena = allocator.Alloc<uint8_t>(e8::kDynamicUbBytes);
        e8_wave5_vector::VectorSchedule(arena,reserved,labels,sigma,strips,subblock);
        e8_wave5_vector::StatusSchedule(diagnostics,subblock + 1,validRows / 2,1,started);
    }
#else
    (void)reserved; (void)raw; (void)tables; (void)sigma; (void)labels; (void)diagnostics; (void)strips; (void)validRows; (void)paddedRows; (void)panelCount;
#endif
}
#if !defined(__CCE_AICORE__)
#pragma clang diagnostic pop
#endif
