#ifndef LIA_FRANKA_CONTROLLERS__TYPES_HPP_
#define LIA_FRANKA_CONTROLLERS__TYPES_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <Eigen/Core>

namespace lia_franka_controllers {

inline constexpr std::size_t kJointCount = 7;
inline constexpr std::size_t kCartesianDimension = 6;

using JointVector = Eigen::Matrix<double, 7, 1>;
using CartesianVector = Eigen::Matrix<double, 6, 1>;
using Jacobian = Eigen::Matrix<double, 6, 7>;

struct JointCommand {
  std::array<double, kJointCount> position{};
  std::array<double, kJointCount> velocity{};
  std::int64_t receipt_steady_ns{0};
  bool has_velocity{false};
  bool valid{false};
};

struct WrenchCommand {
  std::array<double, kCartesianDimension> wrench{};
  std::int64_t receipt_steady_ns{0};
  bool valid{false};
};

static_assert(std::is_trivially_copyable_v<JointCommand>);
static_assert(std::is_trivially_copyable_v<WrenchCommand>);

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__TYPES_HPP_
