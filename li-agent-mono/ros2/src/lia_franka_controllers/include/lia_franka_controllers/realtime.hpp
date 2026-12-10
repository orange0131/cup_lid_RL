#ifndef LIA_FRANKA_CONTROLLERS__REALTIME_HPP_
#define LIA_FRANKA_CONTROLLERS__REALTIME_HPP_

#include <atomic>
#include <cstdint>
#include <type_traits>

#include <realtime_tools/realtime_buffer.hpp>

namespace lia_franka_controllers {

template <typename T>
class RealtimeMailbox {
  static_assert(std::is_trivially_copyable_v<T>);

 public:
  RealtimeMailbox() : buffer_(T{}) {}

  void write_from_non_realtime(const T& value) { buffer_.writeFromNonRT(value); }

  [[nodiscard]] T read_from_realtime() noexcept {
    return *buffer_.readFromRT();
  }

  void clear_from_non_realtime() { write_from_non_realtime(T{}); }

 private:
  realtime_tools::RealtimeBuffer<T> buffer_;
};

inline bool fresh(
    const std::int64_t now_steady_ns,
    const std::int64_t receipt_steady_ns,
    const std::int64_t timeout_ns) noexcept {
  return receipt_steady_ns > 0 && timeout_ns > 0 && now_steady_ns >= receipt_steady_ns &&
         now_steady_ns - receipt_steady_ns <= timeout_ns;
}

enum class DiagnosticCode : std::uint8_t {
  kNominal,
  kStaleCommand,
  kRejectedCommand,
  kInvalidState,
  kInvalidPeriod,
  kSemanticFailure,
};

class RealtimeDiagnostics {
 public:
  void record(const DiagnosticCode code) noexcept {
    code_.store(code, std::memory_order_relaxed);
    count_.fetch_add(1, std::memory_order_relaxed);
  }
  [[nodiscard]] DiagnosticCode code() const noexcept {
    return code_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t count() const noexcept {
    return count_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<DiagnosticCode> code_{DiagnosticCode::kNominal};
  std::atomic<std::uint64_t> count_{0};
};

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__REALTIME_HPP_
