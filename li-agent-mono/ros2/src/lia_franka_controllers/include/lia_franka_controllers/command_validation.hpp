#ifndef LIA_FRANKA_CONTROLLERS__COMMAND_VALIDATION_HPP_
#define LIA_FRANKA_CONTROLLERS__COMMAND_VALIDATION_HPP_

#include <cstdint>
#include <string_view>

#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

LIA_FRANKA_CONTROLLERS_PUBLIC bool parse_joint_command(
    const trajectory_msgs::msg::JointTrajectoryPoint& message,
    std::int64_t receipt_steady_ns,
    JointCommand& accepted) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool parse_wrench_command(
    const geometry_msgs::msg::WrenchStamped& message,
    std::string_view required_frame,
    std::int64_t receipt_steady_ns,
    WrenchCommand& accepted) noexcept;

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__COMMAND_VALIDATION_HPP_
