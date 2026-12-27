#include "model/attic.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/log.h"

namespace PLUS_NS {
namespace {
bool ok(CUresult rc, const char* step) {
  if (rc == CUDA_SUCCESS) return true;
  const char* msg = nullptr;
  cuGetErrorString(rc, &msg);
  qlog::warn("attic", "%s: %s", step, msg ? msg : "CUDA error");
  return false;
}
}  // namespace

void AtticWeights::reset() {
  if (mapped_) ok(cuMemUnmap(base_, kLease), "unmap");
  if (reserved_) ok(cuMemAddressFree(base_, kLease), "free address");
  if (imported_) ok(cuMemRelease(handle_), "release");
  mapped_ = reserved_ = imported_ = false;
  base_ = used_ = count_ = 0;
}

bool AtticWeights::attach(int fd, cudaStream_t stream) {
  if (fd < 0 || imported_) return false;
  CUdevice dev;
  CUmemAccessDesc acc{};
  auto fallback = [&]() {
    reset();
    qlog::warn("attic", "using ordinary device allocations");
    return false;
  };
  if (!ok(cuCtxGetDevice(&dev), "current device")) return fallback();
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  imported_ = ok(cuMemImportFromShareableHandle(&handle_, reinterpret_cast<void*>(intptr_t(fd)),
                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "import");
  if (!imported_) return fallback();
  reserved_ = ok(cuMemAddressReserve(&base_, kLease, kSlice, 0, 0), "reserve");
  if (!reserved_) return fallback();
  mapped_ = ok(cuMemMap(base_, kLease, 0, handle_, 0), "map");
  // atticd returns the previous contents. Clear the entire lease, including its final 512 KiB.
  if (!mapped_ || !ok(cuMemSetAccess(base_, kLease, &acc, 1), "access") ||
      !ok(cuMemsetD8Async(base_, 0, kLease, stream), "clear") || !ok(cuStreamSynchronize(stream), "sync"))
    return fallback();
  return true;
}

void* AtticWeights::put(const void* src, size_t n, cudaMemcpyKind kind) {
  if (!active() || !src || !n || n % 256 || n > kPayload - used_ ||
      (count_ == 0 ? n != kEmbed || kind != cudaMemcpyHostToDevice : kind != cudaMemcpyDeviceToDevice))
    qlog::fail("attic", "unexpected weight at offset %zu, size %zu", used_, n);
  auto* dst = reinterpret_cast<uint8_t*>(base_ + used_);
  CUDA_CHECK(cudaMemcpy(dst, src, n, kind));
  // Once at load, compare EVERY byte with the original embedding or the engine's packed device matrix.
  // Use bounded host scratch, never a second embedding-sized device buffer.
  const size_t step = std::min(n, size_t(4) << 20);
  std::vector<uint8_t> got(step), ref(kind == cudaMemcpyDeviceToDevice ? step : 0);
  for (size_t i = 0; i < n; i += step) {
    size_t len = std::min(n - i, step);
    const auto* expected = static_cast<const uint8_t*>(src) + i;
    CUDA_CHECK(cudaMemcpy(got.data(), dst + i, len, cudaMemcpyDeviceToHost));
    if (!ref.empty()) {
      CUDA_CHECK(cudaMemcpy(ref.data(), expected, len, cudaMemcpyDeviceToHost));
      expected = ref.data();
    }
    if (std::memcmp(got.data(), expected, len))
      qlog::fail("attic", "weight readback mismatch in matrix %zu at chunk %zu", count_, i);
  }
  used_ += n;
  count_++;
  return dst;
}

void AtticWeights::finish(int rank) const {
  if (!active()) return;
  if (used_ != kPayload || count_ != 1 + 4 * kBlocks)
    qlog::fail("attic", "incomplete placement: %zu bytes, %zu matrices", used_, count_);
  qlog::ok("attic", "rank%d verified %zu bytes, %zu matrices: BF16 embedding + %d vision blocks, %zu MiB lease",
           rank, used_, count_, kBlocks, kLease >> 20);
}
}  // namespace PLUS_NS
