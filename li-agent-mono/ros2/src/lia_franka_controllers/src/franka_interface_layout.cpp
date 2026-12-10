// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "franka_interface_layout.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace lia_franka_controllers {
namespace {

bool valid_component(const std::string_view value) noexcept {
  return !value.empty() &&
         std::all_of(value.begin(), value.end(), [](const char character) {
           return std::isalnum(static_cast<unsigned char>(character)) != 0;
         });
}

std::string normalized_prefix(const std::string_view arm_prefix) {
  if (!arm_prefix.empty() && !valid_component(arm_prefix)) {
    throw std::invalid_argument("arm_prefix must be alphanumeric and unsuffixed");
  }
  return arm_prefix.empty() ? std::string{} : std::string{arm_prefix} + "_";
}

}  // namespace

bool valid_robot_identity(
    const std::string_view robot_type, const std::string_view arm_prefix) noexcept {
  return valid_component(robot_type) &&
         (arm_prefix.empty() || valid_component(arm_prefix));
}

JointInterfaceNames joint_names(
    const std::string_view robot_type, const std::string_view arm_prefix) {
  if (!valid_robot_identity(robot_type, arm_prefix)) {
    throw std::invalid_argument("invalid robot_type or arm_prefix");
  }
  JointInterfaceNames names;
  const auto base = normalized_prefix(arm_prefix) + std::string{robot_type} + "_joint";
  for (std::size_t index = 0; index < names.size(); ++index) {
    names[index] = base + std::to_string(index + 1);
  }
  return names;
}

JointInterfaceNames effort_command_interface_names(
    const std::string_view robot_type, const std::string_view arm_prefix) {
  auto names = joint_names(robot_type, arm_prefix);
  for (auto& name : names) {
    name += "/effort";
  }
  return names;
}

JointStateInterfaceNames joint_state_interface_names(
    const std::string_view robot_type, const std::string_view arm_prefix) {
  const auto joints = joint_names(robot_type, arm_prefix);
  JointStateInterfaceNames names;
  for (std::size_t index = 0; index < joints.size(); ++index) {
    names[2 * index] = joints[index] + "/position";
    names[2 * index + 1] = joints[index] + "/velocity";
  }
  return names;
}

ModelInterfaceNames model_state_interface_names(
    const std::string_view robot_type, const std::string_view arm_prefix) {
  if (!valid_robot_identity(robot_type, arm_prefix)) {
    throw std::invalid_argument("invalid robot_type or arm_prefix");
  }
  const auto robot = normalized_prefix(arm_prefix) + std::string{robot_type};
  return {robot + "/robot_model", robot + "/robot_state"};
}

WrenchInterfaceNames wrench_state_interface_names(
    const std::string_view robot_type, const std::string_view arm_prefix) {
  if (!valid_robot_identity(robot_type, arm_prefix)) {
    throw std::invalid_argument("invalid robot_type or arm_prefix");
  }
  const auto sensor = normalized_prefix(arm_prefix) + std::string{robot_type} + "_tcp/";
  return {sensor + "force.x", sensor + "force.y", sensor + "force.z",
          sensor + "torque.x", sensor + "torque.y", sensor + "torque.z"};
}

}  // namespace lia_franka_controllers
