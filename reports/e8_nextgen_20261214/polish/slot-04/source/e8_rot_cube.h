#pragma once
#include "kernel_operator.h"
#include "tensor_api/tensor.h"
namespace e8_rot_cube {
using namespace AscendC;
namespace te=asc::te;
struct Storage {__cbuf__ bfloat16_t* l1;__ca__ bfloat16_t* left;__cb__ bfloat16_t* right;__cc__ float* accumulator;};
template<unsigned Panel> __aicore__ inline void CopyPiMicro(Storage storage,GM_ADDR tables) {
    auto source=te::make_tensor(te::make_mem_ptr(reinterpret_cast<__gm__ bfloat16_t*>(tables)+Panel*16384),te::make_frame_layout<te::nd_ext_layout_ptn>(256,64));
    auto target=te::make_tensor(te::make_mem_ptr(storage.l1+Panel*16384),te::make_frame_layout<te::zn_layout_ptn,bfloat16_t>(256,64));
    te::copy(te::make_copy(te::copy_gm_to_l1{}),target,source);
}

struct DualDestination {
    using trait_type=te::l0c_to_ub_trait;
    static constexpr trait_type value={te::round_mode::default_round,false,false,te::dual_dst_mode::split_m};
};
template<unsigned Slot> __aicore__ inline void CopyInMicro(Storage storage,GM_ADDR raw,unsigned strip) {
    auto source=te::make_tensor(te::make_mem_ptr(reinterpret_cast<__gm__ bfloat16_t*>(raw)+strip*4096),te::make_frame_layout<te::nd_ext_layout_ptn>(16,256));
    auto target=te::make_tensor(te::make_mem_ptr(storage.l1+(131584+Slot*8224)/2),te::make_frame_layout<te::nz_layout_ptn,bfloat16_t>(16,256));
    te::copy(te::make_copy(te::copy_gm_to_l1{}),target,source);
}
template<unsigned Panel> __aicore__ inline void CopyBMicro(Storage storage) {
    auto source=te::make_tensor(te::make_mem_ptr(storage.l1+Panel*16384),te::make_frame_layout<te::zn_layout_ptn,bfloat16_t>(256,64));
    auto target=te::make_tensor(te::make_mem_ptr(storage.right+(Panel%2)*16384),te::make_frame_layout<te::zn_layout_ptn,bfloat16_t>(256,64));
    te::copy(te::make_copy(te::copy_l1_to_l0b{}),target,source);
}
template<unsigned Slot> __aicore__ inline void CopyAMicro(Storage storage) {
    auto source=te::make_tensor(te::make_mem_ptr(storage.l1+(131584+Slot*8224)/2),te::make_frame_layout<te::nz_layout_ptn,bfloat16_t>(16,256));
    auto target=te::make_tensor(te::make_mem_ptr(storage.left+Slot*4096),te::make_frame_layout<te::nz_layout_ptn,bfloat16_t>(16,256));
    te::copy(te::make_copy(te::copy_l1_to_l0a{}),target,source);
}
template<unsigned Slot,unsigned Panel> __aicore__ inline void ComputeMicro(Storage storage) {
    asc_mmad(storage.accumulator+Slot*4096+Panel*1024,storage.left+Slot*4096,storage.right+(Panel%2)*16384,16,256,64,asc_unit_flag_mode::DISABLE,true,false,true);

}
template<unsigned Slot> __aicore__ inline void CopyOutMicro(Storage storage) {
    auto source=te::make_tensor(te::make_mem_ptr(storage.accumulator+Slot*4096),te::make_frame_layout<te::nz_layout_ptn,16>(16,256));
    auto target=te::make_tensor(te::make_mem_ptr(reinterpret_cast<__ubuf__ float*>(0)),te::make_frame_layout<te::nd_ext_layout_ptn>(16,256));
    te::copy(te::make_copy(te::copy_l0c_to_ub{},DualDestination{}),target,source);
}
template<unsigned Slot> __aicore__ inline void InputSchedule(Storage storage,GM_ADDR raw,unsigned strip) {
    WaitFlag<HardEvent::MTE1_MTE2>(Slot);
    CopyInMicro<Slot>(storage,raw,strip);
    SetFlag<HardEvent::MTE2_MTE1>(Slot);
}
template<unsigned Panel> __aicore__ inline void LoadPanelSchedule(Storage storage) {
    constexpr unsigned event=2+Panel%2;
    WaitFlag<HardEvent::M_MTE1>(event);
    CopyBMicro<Panel>(storage);
    SetFlag<HardEvent::MTE1_M>(event);
}
template<unsigned Slot,unsigned Panel> __aicore__ inline void ComputePanelSchedule(Storage storage) {
    constexpr unsigned event=2+Panel%2;
    WaitFlag<HardEvent::MTE1_M>(event);
    ComputeMicro<Slot,Panel>(storage);
    SetFlag<HardEvent::M_MTE1>(event);
}
template<unsigned Slot> __aicore__ inline void RotateSchedule(Storage storage) {
    WaitFlag<HardEvent::M_MTE1>(Slot);
    WaitFlag<HardEvent::MTE2_MTE1>(Slot);
    CopyAMicro<Slot>(storage);
    SetFlag<HardEvent::MTE1_MTE2>(Slot);
    SetFlag<HardEvent::MTE1_M>(Slot);
    WaitFlag<HardEvent::FIX_M>(Slot);WaitFlag<HardEvent::MTE1_M>(Slot);
    LoadPanelSchedule<0>(storage);LoadPanelSchedule<1>(storage);
    ComputePanelSchedule<Slot,0>(storage);LoadPanelSchedule<2>(storage);
    ComputePanelSchedule<Slot,1>(storage);LoadPanelSchedule<3>(storage);
    ComputePanelSchedule<Slot,2>(storage);ComputePanelSchedule<Slot,3>(storage);
    SetFlag<HardEvent::M_MTE1>(Slot);SetFlag<HardEvent::M_FIX>(Slot);
}

template<unsigned Slot,bool First=false> __aicore__ inline void FixSchedule(Storage storage) {
    WaitFlag<HardEvent::M_FIX>(Slot);
    if constexpr(!First) CrossCoreWaitFlag<2,PIPE_FIX>(10);
    CopyOutMicro<Slot>(storage);
    SetFlag<HardEvent::FIX_M>(Slot);
    CrossCoreSetFlag<2,PIPE_FIX>(9);
}
template<unsigned Slot> __aicore__ inline void Prime() {
    SetFlag<HardEvent::MTE1_MTE2>(Slot);
    SetFlag<HardEvent::M_MTE1>(Slot);
    SetFlag<HardEvent::FIX_M>(Slot);
}
template<unsigned Slot> __aicore__ inline void Drain() {
    WaitFlag<HardEvent::MTE1_MTE2>(Slot);
    WaitFlag<HardEvent::M_MTE1>(Slot);
    WaitFlag<HardEvent::FIX_M>(Slot);
}
template<unsigned Slot> __aicore__ inline void Phase(Storage storage, GM_ADDR raw, unsigned strip) {
    RotateSchedule<Slot>(storage);
    InputSchedule<Slot>(storage,raw,strip+2);
    FixSchedule<Slot>(storage);
}
__aicore__ inline void CubeSchedule(Storage storage,GM_ADDR raw,GM_ADDR tables,unsigned strips) {
#ifdef EARLY_BOOT
    CrossCoreWaitFlag(8);
#endif
    CopyPiMicro<0>(storage,tables); CopyPiMicro<1>(storage,tables);
    CopyPiMicro<2>(storage,tables); CopyPiMicro<3>(storage,tables);
    Prime<0>();
    SetFlag<HardEvent::M_MTE1>(2); SetFlag<HardEvent::M_MTE1>(3);
    InputSchedule<0>(storage,raw,0);
    if (strips>1) { Prime<1>(); InputSchedule<1>(storage,raw,1); }
    RotateSchedule<0>(storage);
#ifndef EARLY_BOOT
    CrossCoreWaitFlag(8);
#endif
    FixSchedule<0,true>(storage);
    if (strips==1) {
        CrossCoreWaitFlag<2,PIPE_FIX>(10);
        Drain<0>();
    } else {
        if (strips>2) InputSchedule<0>(storage,raw,2);
        unsigned i=1;
        for (;i+3<strips;i+=2) {
            Phase<1>(storage,raw,i);
            Phase<0>(storage,raw,i+1);
        }
        if (strips&1) {
            RotateSchedule<1>(storage); FixSchedule<1>(storage);
            RotateSchedule<0>(storage); FixSchedule<0>(storage);
        } else {
            if (i+2<strips) {
                Phase<1>(storage,raw,i);
                RotateSchedule<0>(storage); FixSchedule<0>(storage);
            }
            RotateSchedule<1>(storage); FixSchedule<1>(storage);
        }
        CrossCoreWaitFlag<2,PIPE_FIX>(10);
        Drain<0>(); Drain<1>();
    }
    WaitFlag<HardEvent::M_MTE1>(2); WaitFlag<HardEvent::M_MTE1>(3);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
    SetFlag<HardEvent::M_S>(0); WaitFlag<HardEvent::M_S>(0);
    SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
    SetFlag<HardEvent::FIX_S>(0); WaitFlag<HardEvent::FIX_S>(0);
}
}
