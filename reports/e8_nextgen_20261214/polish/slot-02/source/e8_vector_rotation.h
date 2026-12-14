#pragma once
#include "kernel_operator.h"
#include "e8_wave5_vector_layout.h"
#include "e8_normalize.h"
namespace e8_vector {
using namespace AscendC;
namespace R=AscendC::Reg;
using F=R::RegTensor<float>;using U=R::RegTensor<uint32_t>;using I=R::RegTensor<int32_t>;
__simd_vf__ inline void QuerySoAVF(__ubuf__ float* query,__ubuf__ float* soa) {
    auto all = R::CreateMask<float,R::MaskPattern::ALL>();
    U seven;
    R::Duplicate(seven,7u);
    for (uint32_t vector = 0; vector < 32; ++vector) {
        I signedIndex;
        R::Arange(signedIndex,static_cast<int32_t>(vector * 64));
        auto& index = reinterpret_cast<U&>(signedIndex);
        U axis,queryIndex,destination;
        R::And(axis,index,seven,all);
        R::ShiftRights(queryIndex,index,static_cast<int16_t>(3),all);
        R::Muls(axis,axis,264u,all);
        R::Add(destination,axis,queryIndex,all);
        F values;
        R::LoadAlign(values,query + vector * 64);
        R::Scatter(soa,values,destination,all);
    }
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SigmaPackVF(__ubuf__ float* norm,__ubuf__ float* sigma) {
    uint32_t count = 8;
    auto eight = R::UpdateMask<float>(count);
    I signedIndex;
    R::Arange(signedIndex,0);
    auto& index = reinterpret_cast<U&>(signedIndex);
    R::Muls(index,index,8u,eight);
    F values;
    R::Gather(values,norm,index,eight);
    R::StoreAlign(sigma,values,eight);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

template<unsigned Slot> __aicore__ inline void NormalizeOnlySchedule(LocalTensor<uint8_t> arena) {
    auto query=arena[e8::SlotView<Slot>::query].template ReinterpretCast<float>();
    auto queryPointer=reinterpret_cast<__ubuf__ float*>(query.GetPhyAddr());
    auto norm = reinterpret_cast<__ubuf__ float*>(arena[e8::kNorm].GetPhyAddr());
    auto reciprocal = reinterpret_cast<__ubuf__ float*>(arena[e8::kReciprocal].GetPhyAddr());
    asc_vf_call<e8_producer::NormalizeSumSchedule>(queryPointer,norm);
    SetFlag<HardEvent::V_S>(3);
    WaitFlag<HardEvent::V_S>(3);
    DataSyncBarrier<MemDsbT::UB>();
    asc_vf_call<e8_producer::NormalizeScaleSchedule>(norm,reinterpret_cast<__ubuf__ uint8_t*>(arena.GetPhyAddr()));
    SetFlag<HardEvent::V_S>(3);
    WaitFlag<HardEvent::V_S>(3);
    DataSyncBarrier<MemDsbT::UB>();
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,0,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,0,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,0,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,0,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,1,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,1,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,1,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,1,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,2,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,2,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,2,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,2,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,3,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,3,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,3,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,3,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,4,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,4,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,4,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,4,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,5,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,5,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,5,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,5,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,6,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,6,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,6,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,6,3);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,7,0);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,7,1);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,7,2);
    asc_vf_call<e8_producer::NormalizeDivideSchedule>(queryPointer,norm,reciprocal,7,3);
    SetFlag<HardEvent::V_S>(3);
    WaitFlag<HardEvent::V_S>(3);
    DataSyncBarrier<MemDsbT::UB>();
    WaitFlag<HardEvent::MTE3_V>(Slot);
    asc_vf_call<SigmaPackVF>(norm,reinterpret_cast<__ubuf__ float*>(arena[e8::SlotView<Slot>::sigma].GetPhyAddr()));
    asc_vf_call<QuerySoAVF>(queryPointer,reinterpret_cast<__ubuf__ float*>(arena[e8::kQuerySoA].GetPhyAddr()));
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
