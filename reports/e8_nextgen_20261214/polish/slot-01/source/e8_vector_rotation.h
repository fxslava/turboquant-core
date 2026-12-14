#pragma once
#include "kernel_operator.h"
#include "e8_wave5_vector_layout.h"
#include "e8_normalize.h"
namespace e8_vector {
using namespace AscendC;
namespace R=AscendC::Reg;
using F=R::RegTensor<float>;using U=R::RegTensor<uint32_t>;using I=R::RegTensor<int32_t>;
template<unsigned Slot> __aicore__ inline void NormalizeOnlySchedule(LocalTensor<uint8_t> arena) {
    auto mem = reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr());
    WaitFlag<HardEvent::MTE3_V>(Slot);
    asc_vf_call<e8_producer::NormalizeSchedule>(
        reinterpret_cast<__ubuf__ float*>(mem + e8::SlotView<Slot>::query),
        reinterpret_cast<__ubuf__ float*>(mem + e8::kNorm),
        reinterpret_cast<__ubuf__ float*>(mem + e8::kQuerySoA),
        reinterpret_cast<__ubuf__ float*>(mem + e8::SlotView<Slot>::sigma));
    SetFlag<HardEvent::V_S>(3);
    WaitFlag<HardEvent::V_S>(3);
    DataSyncBarrier<MemDsbT::UB>();
}
__simd_vf__ inline void SnapshotVF(__ubuf__ float* landing, __ubuf__ float* query) {
    auto mask=R::CreateMask<float,R::MaskPattern::ALL>();
    for (uint32_t i=0;i<32;++i) {
        F x;
        R::LoadAlign(x,landing+i*64);
        R::StoreAlign(query+i*64,x,mask);
    }
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}
}
