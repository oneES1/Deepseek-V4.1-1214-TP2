// Optional, fixed weight storage. One imported heap allocation per rank. No KV pages or allocator hooks.
#pragma once
#include <cuda.h>
#include <cstddef>

#include "core/common.h"
#include "kernels/vision/tower.h"

namespace PLUS_NS {
class AtticWeights {
 public:
  static constexpr int kBlocks = 31;
  static constexpr size_t kEmbed = size_t(kVocab) * kHidden * 2;
  static constexpr size_t kBlock = 2 * ((vis::kQkv + vis::kDim) * vis::kNormLd +
                                        vis::kGateUp * vis::kDim + vis::kDim * vis::kInter);
  static constexpr size_t kPayload = kEmbed + kBlocks * kBlock;
  static constexpr size_t kSlice = 2ul << 20;
  static constexpr size_t kLease = (kPayload + kSlice - 1) / kSlice * kSlice;
  static_assert(kBlocks < vis::kDepth && kLease == (2038ul << 20));

  AtticWeights() = default;
  AtticWeights(const AtticWeights&) = delete;
  AtticWeights& operator=(const AtticWeights&) = delete;
  ~AtticWeights() { reset(); }

  // fd belongs to the launcher. Never fall back after publishing a pointer.
  bool attach(int fd, cudaStream_t stream);
  bool active() const { return mapped_; }
  size_t used() const { return used_; }
  void* put(const void* src, size_t n, cudaMemcpyKind kind);
  void finish(int rank) const;

 private:
  void reset();
  CUmemGenericAllocationHandle handle_{};
  CUdeviceptr base_ = 0;
  bool imported_ = false, reserved_ = false, mapped_ = false;
  size_t used_ = 0, count_ = 0;
};
}  // namespace PLUS_NS
