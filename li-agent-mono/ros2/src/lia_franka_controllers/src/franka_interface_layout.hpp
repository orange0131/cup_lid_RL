#ifndef LIA_FRANKA_CONTROLLERS__FRANKA_INTERFACE_LAYOUT_HPP_
#define LIA_FRANKA_CONTROLLERS__FRANKA_INTERFACE_LAYOUT_HPP_

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "lia_franka_controllers/types.hpp"

namespace lia_franka_controllers {

using JointInterfaceNames = std::array<std::string, kJointCount>;
using JointStateInterfaceNames = std::array<std::string, 2 * kJointCount>;
using ModelInterfaceNames = std::array<std::string, 2>;
using WrenchInterfaceNames = std::array<std::string, kCartesianDimension>;

bool valid_robot_identity(std::string_view robot_type, std::string_view arm_prefix) noexcept;
JointInterfaceNames joint_names(std::string_view robot_type, std::string_view arm_prefix);
JointInterfaceNames effort_command_interface_names(
    std::string_view robot_type, std::string_view arm_prefix);
JointStateInterfaceNames joint_state_interface_names(
    std::string_view robot_type, std::string_view arm_prefix);
ModelInterfaceNames model_state_interface_names(
    std::string_view robot_type, std::string_view arm_prefix);
WrenchInterfaceNames wrench_state_interface_names(
    std::string_view robot_type, std::string_view arm_prefix);

template <std::size_t N>
bool exact_interface_order(
    const std::vector<std::string>& assigned, const std::array<std::string, N>& expected) {
  if (assigned.size() != expected.size()) {
    return false;
  }
  for (std::size_t index = 0; index < N; ++index) {
    if (assigned[index] != expected[index]) {
      return false;
    }
  }
  return true;
}

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__FRANKA_INTERFACE_LAYOUT_HPP_
