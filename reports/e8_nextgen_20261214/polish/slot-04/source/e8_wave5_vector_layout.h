#pragma once
#include <cstdint>
namespace e8 {
constexpr unsigned kDynamicUbBytes=58368;
constexpr unsigned kQuerySoA=24672;
constexpr unsigned kNorm=33152,kReciprocal=33440,kStatus=33728;
constexpr unsigned kAux=41696,kPrototypes=55040;
template<unsigned Slot> struct SlotView {
    static_assert(Slot<2);
    static constexpr unsigned query=8224+8224*Slot;
    static constexpr unsigned labels=40544+576*Slot;
    static constexpr unsigned sigma=labels+512;
};
static_assert(8224%256==32 && 576%256!=0 && 576%32==0);
static_assert(SlotView<1>::query+8192+32==kQuerySoA);
static_assert(kQuerySoA+8*1056+32==kNorm);
static_assert(SlotView<1>::sigma+32+32==kAux);
static_assert(kAux+13312+32==kPrototypes);
static_assert(kPrototypes+8*288+256<=kDynamicUbBytes && kDynamicUbBytes<=221184);
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool Active(unsigned block,unsigned ratio,unsigned n,unsigned valid,unsigned padded,unsigned channels) {
    return n>0 && n<=8 && block<ratio && valid==n*16 && padded==valid && channels==64;
}
}
