#pragma once
#include <cstdint>
namespace e8 {

constexpr unsigned kDynamicUbBytes=99840;
constexpr unsigned kQuerySoA=32864;
constexpr unsigned kNorm=79552,kReciprocal=79840,kStatus=80128;
constexpr unsigned kAux=83552;
template<unsigned Slot> struct SlotView {
    static_assert(Slot<2);
    static constexpr unsigned query=16416+8224*Slot;
    static constexpr unsigned packed=41344+8224*Slot;
    static constexpr unsigned permutation=57792+8224*Slot;
    static constexpr unsigned top2=74240+2080*Slot;
    static constexpr unsigned labels=78400+576*Slot;
    static constexpr unsigned sigma=labels+512;
    static constexpr unsigned qL1=148096+16416*Slot;
};
template<unsigned Slot,unsigned Batch> struct Layout {
    static_assert(Batch<4);
    using S=SlotView<Slot>;
    static constexpr unsigned count=64,query=kQuerySoA,aux=kAux;
    static constexpr unsigned canonical=96896,coordinates=81472;
    static constexpr unsigned labels=S::labels,channels=80416+256*Batch;
    static constexpr unsigned packed=S::packed+2048*Batch;
    static constexpr unsigned permutation=S::permutation+2048*Batch;
    static constexpr unsigned top2=S::top2+512*Batch;
    static constexpr unsigned landing=4096*Batch;
};
static_assert(8224%256==32 && 2080%256==32 && 576%256==64 && 16416%256==32);
static_assert(SlotView<1>::query+8192+32==kQuerySoA);
static_assert(kQuerySoA+8*1056+32==SlotView<0>::packed);
static_assert(SlotView<1>::packed+8192+32==SlotView<0>::permutation);
static_assert(SlotView<1>::permutation+8192+32==SlotView<0>::top2);
static_assert(SlotView<1>::top2+2048+32==SlotView<0>::labels);
static_assert(SlotView<1>::sigma+32+32==kNorm);
static_assert(SlotView<1>::qL1+16384<=181248);
static_assert(kAux+13312+32==Layout<0,0>::canonical);
static_assert(Layout<0,0>::canonical+2048+256<=kDynamicUbBytes && kDynamicUbBytes<=221184);
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool Active(unsigned block,unsigned ratio,unsigned n,unsigned valid,unsigned padded,unsigned channels) {
    return n>0 && n<=8 && block<ratio && valid==n*16 && padded==valid && channels==64;
}
}
