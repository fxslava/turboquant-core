#pragma once
#include <cstdint>
namespace e8_fullorbit_abi {
constexpr uint32_t kRowsPerStrip=16, kDimension=256, kLabelsPerRow=32, kPrototypeCount=64;
constexpr uint32_t kLabelCount=56881, kOrbitCount=19, kLogicalChannelCount=38;
constexpr uint32_t kPiOffset=0, kPiBytes=131072;
constexpr uint32_t kPrototypeOffset=131072, kPrototypeBytes=2048;
constexpr uint32_t kBiasOffset=133120, kBiasBytes=256;
constexpr uint32_t kQ2PrototypeOffset=133376, kQ2PrototypeBytes=2048;
constexpr uint32_t kChannelMetadataOffset=135424, kChannelMetadataBytes=2048;
constexpr uint32_t kHalfPrototypeOffset=137472, kHalfPrototypeBytes=2048;
constexpr uint32_t kFactorialOffset=139520, kFactorialBytes=64;
constexpr uint32_t kShellGainOffset=139584, kShellGainBytes=32;
constexpr uint32_t kTableBytes=139648, kMetadataBytes=12288, kDiagnosticBytes=384;
constexpr uint32_t kRoleStride=128, kRoleStartOffset=16, kRoleDoneOffset=24;
enum MetadataField : uint32_t { OrbitOffset=0, PermutationCount=1, SignCount=2, OddClass=3, OrbitIndex=4, ShellIndex=5, TargetNegativeParity=6, Reserved=7 };
static_assert(kTableBytes%32==0 && kLabelCount<=65536);
}
