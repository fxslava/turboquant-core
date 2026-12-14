#include "kernel_operator.h"
#include "e8_wave5_vector_layout.h"
#include "e8_fullorbit_abi.h"
#if defined(__CCE_AICORE__)
#include "e8_vector_rotation.h"
#include "e8_score.h"
#include "e8_rot_cube.h"
namespace e8_wave5_vector {
using namespace AscendC;

template<unsigned Slot> struct Layout {
    static constexpr unsigned query=e8::kQuerySoA,aux=e8::kAux,prototypes=e8::kPrototypes;
    static constexpr unsigned canonical=34016,permutation=36096,coordinates=38176,channels=40256,count=64;
    static constexpr unsigned labels=e8::SlotView<Slot>::labels;
};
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
__aicore__ inline void CopyInMicro(LocalTensor<uint8_t> arena, GM_ADDR tables, GM_ADDR aux) {
    GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(aux)+512,13312);
    DataCopy(arena[e8::kAux],src,13312);
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tables)+e8_fullorbit_abi::kPrototypeOffset,2048);
    DataCopy(arena[e8::kPrototypes],src,DataCopyParams{8,8,0,1});
}
template<unsigned Slot,unsigned First> __aicore__ inline void EncodeSchedule(__ubuf__ uint8_t* mem) {
    asc_vf_call<e8_fullorbit::CanonicalVF<Layout<Slot>>>(mem,First);
    JoinSchedule();
    asc_vf_call<e8_fullorbit::MipsVF<Layout<Slot>>>(mem);
    JoinSchedule();
    asc_vf_call<e8_fullorbit::RestoreVF<Layout<Slot>>>(mem);
    JoinSchedule();
    asc_vf_call<e8_fullorbit::LookupVF<Layout<Slot>>>(mem,First);
    JoinSchedule();
}
template<unsigned Slot> __aicore__ inline void ConsumeSchedule(LocalTensor<uint8_t> arena) {
    auto mem=reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr());
    CrossCoreWaitFlag(9);
    asc_vf_call<e8_vector::SnapshotVF>(reinterpret_cast<__ubuf__ float*>(mem),reinterpret_cast<__ubuf__ float*>(mem+e8::SlotView<Slot>::query));
    JoinSchedule();
    CrossCoreSetFlag<2,PIPE_V>(10);
    e8_vector::NormalizeOnlySchedule<Slot>(arena);
    EncodeSchedule<Slot,0>(mem);
    EncodeSchedule<Slot,64>(mem);
    EncodeSchedule<Slot,128>(mem);
    EncodeSchedule<Slot,192>(mem);
    SetFlag<HardEvent::V_MTE3>(Slot);
}
template<unsigned Slot> __aicore__ inline void CopyOutMicro(LocalTensor<uint8_t> arena,GlobalTensor<uint16_t> labelTarget,GlobalTensor<float> sigmaTarget) {
    DataCopy(labelTarget,arena[e8::SlotView<Slot>::labels].template ReinterpretCast<uint16_t>(),256);
    DataCopy(sigmaTarget,arena[e8::SlotView<Slot>::sigma].template ReinterpretCast<float>(),8);
}
template<unsigned Slot> __aicore__ inline void PhaseSchedule(LocalTensor<uint8_t> arena,GM_ADDR labels,GM_ADDR sigma,GM_ADDR metadata,unsigned strip,unsigned subblock) {
    ConsumeSchedule<Slot>(arena);
    const unsigned firstRow = reinterpret_cast<__gm__ uint32_t*>(metadata)[2 * strip + subblock];
    const unsigned packetOffset = firstRow / 64 * 4352;
    const unsigned row = firstRow % 64;
    GlobalTensor<uint16_t> labelTarget;
    GlobalTensor<float> sigmaTarget;
    labelTarget.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(labels + packetOffset + row * 64),256);
    sigmaTarget.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma + packetOffset + 4096 + row * 4),8);
    WaitFlag<HardEvent::V_MTE3>(Slot);
    CopyOutMicro<Slot>(arena,labelTarget,sigmaTarget);
    SetFlag<HardEvent::MTE3_V>(Slot);
}
__aicore__ inline void VectorSchedule(LocalTensor<uint8_t> arena,GM_ADDR aux,GM_ADDR tables,GM_ADDR labels,GM_ADDR sigma,GM_ADDR metadata,unsigned strips,unsigned subblock) {
    CopyInMicro(arena,tables,aux);
    SetFlag<HardEvent::MTE2_V>(2);
    SetFlag<HardEvent::MTE3_V>(0);
    if (strips>1) SetFlag<HardEvent::MTE3_V>(1);
    CrossCoreSetFlag<2,PIPE_V>(8);
    WaitFlag<HardEvent::MTE2_V>(2);
    PhaseSchedule<0>(arena,labels,sigma,metadata,0,subblock);
    if (strips==1) {
        WaitFlag<HardEvent::MTE3_V>(0);
    } else {
        unsigned i=1;
        for (;i+2<strips;i+=2) {
            PhaseSchedule<1>(arena,labels,sigma,metadata,i,subblock);
            PhaseSchedule<0>(arena,labels,sigma,metadata,i+1,subblock);
        }
        if (strips&1) {
            PhaseSchedule<1>(arena,labels,sigma,metadata,i,subblock);
            PhaseSchedule<0>(arena,labels,sigma,metadata,i+1,subblock);
        } else {
            PhaseSchedule<1>(arena,labels,sigma,metadata,i,subblock);
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
    }
    SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
    SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
}
}
#endif
#if !defined(__CCE_AICORE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
extern "C" __global__ __aicore__ void e8_wave5_full(GM_ADDR raw,GM_ADDR tables,GM_ADDR metadata,GM_ADDR reserved,GM_ADDR sigma,GM_ADDR labels,GM_ADDR diagnostics,unsigned strips,unsigned validRows,unsigned paddedRows,unsigned panelCount) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    unsigned ratio=1;
    if ASCEND_IS_AIV { ratio=2; }
    if (!e8::Active(AscendC::GetBlockIdx(),ratio,strips,validRows,paddedRows,panelCount)) return;
    AscendC::InitSocState();
    auto started = AscendC::GetSystemCycle();
    if ASCEND_IS_AIC {
        __cbuf__ bfloat16_t l1[148480/2] __attribute__((aligned(512)));
        __ca__ bfloat16_t left[16384/2] __attribute__((aligned(512)));
        __cb__ bfloat16_t right[65536/2] __attribute__((aligned(512)));
        __cc__ float accumulator[32768/4] __attribute__((aligned(1024)));
        e8_rot_cube::CubeSchedule({l1,left,right,accumulator},raw,tables,strips);
        e8_wave5_vector::StatusSchedule(diagnostics,0,0,1,started);
    }
    if ASCEND_IS_AIV {
        unsigned subblock = AscendC::GetSubBlockIdx();
        e8_wave5_vector::StatusSchedule(diagnostics,subblock + 1,0,0,started);
        AscendC::LocalMemAllocator<> allocator;
        auto arena = allocator.Alloc<uint8_t>(e8::kDynamicUbBytes);
        e8_wave5_vector::VectorSchedule(arena,reserved,tables,labels,sigma,metadata,strips,subblock);
        e8_wave5_vector::StatusSchedule(diagnostics,subblock + 1,validRows / 2,1,started);
    }
#else
    (void)metadata; (void)reserved; (void)raw; (void)tables; (void)sigma; (void)labels; (void)diagnostics; (void)strips; (void)validRows; (void)paddedRows; (void)panelCount;
#endif
}
#if !defined(__CCE_AICORE__)
#pragma clang diagnostic pop
#endif
