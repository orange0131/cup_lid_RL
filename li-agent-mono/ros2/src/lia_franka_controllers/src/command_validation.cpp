// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/command_validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace lia_franka_controllers {

bool parse_joint_command(
    const trajectory_msgs::msg::JointTrajectoryPoint& message,
    const std::int64_t receipt_steady_ns,
    JointCommand& accepted) noexcept {
  if (message.positions.size() != kJointCount ||
      (!message.velocities.empty() && message.velocities.size() != kJointCount) ||
      !message.accelerations.empty() || !message.effort.empty() || receipt_steady_ns <= 0 ||
      !std::all_of(message.positions.begin(), message.positions.end(), [](const double value) {
        return std::isfinite(value);
      }) ||
      !std::all_of(message.velocities.begin(), message.velocities.end(), [](const double value) {
        return std::isfinite(value);
      })) {
    return false;
  }
  JointCommand candidate;
  std::copy(message.positions.begin(), message.positions.end(), candidate.position.begin());
  candidate.has_velocity = !message.velocities.empty();
  if (candidate.has_velocity) {
    std::copy(message.velocities.begin(), message.velocities.end(), candidate.velocity.begin());
  }
  candidate.receipt_steady_ns = receipt_steady_ns;
  candidate.valid = true;
  accepted = candidate;
  return true;
}

bool parse_wrench_command(
    const geometry_msgs::msg::WrenchStamped& message,
    const std::string_view required_frame,
    const std::int64_t receipt_steady_ns,
    WrenchCommand& accepted) noexcept {
  const std::array<double, kCartesianDimension> values{
      message.wrench.force.x, message.wrench.force.y, message.wrench.force.z,
      message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z};
  if (required_frame.empty() || message.header.frame_id != required_frame ||
      receipt_steady_ns <= 0 ||
      !std::all_of(values.begin(), values.end(), [](const double value) {
        return std::isfinite(value);
      })) {
    return false;
  }
  WrenchCommand candidate;
  candidate.wrench = values;
  candidate.receipt_steady_ns = receipt_steady_ns;
  candidate.valid = true;
  accepted = candidate;
  return true;
}

}  // namespace lia_franka_controllers
