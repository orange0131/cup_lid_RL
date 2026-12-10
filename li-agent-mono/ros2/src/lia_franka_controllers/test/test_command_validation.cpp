// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include <limits>

#include <gtest/gtest.h>

#include "lia_franka_controllers/command_validation.hpp"

namespace lia_franka_controllers {
namespace {

TEST(CommandValidation, MalformedJointPointNeverMutatesLastAcceptedValue) {
  trajectory_msgs::msg::JointTrajectoryPoint message;
  message.positions.assign(kJointCount, 1.0);
  JointCommand accepted;
  ASSERT_TRUE(parse_joint_command(message, 100, accepted));
  const auto original = accepted;

  message.positions.pop_back();
  EXPECT_FALSE(parse_joint_command(message, 101, accepted));
  EXPECT_EQ(accepted.position, original.position);
  message.positions.assign(kJointCount, 1.0);
  message.velocities.assign(2, 0.0);
  EXPECT_FALSE(parse_joint_command(message, 102, accepted));
  EXPECT_EQ(accepted.receipt_steady_ns, 100);
  message.velocities.clear();
  message.positions[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(parse_joint_command(message, 103, accepted));
  EXPECT_TRUE(accepted.valid);
}

TEST(CommandValidation, OptionalVelocityDefaultsToZero) {
  trajectory_msgs::msg::JointTrajectoryPoint message;
  message.positions.assign(kJointCount, 0.25);
  JointCommand accepted;
  ASSERT_TRUE(parse_joint_command(message, 100, accepted));
  EXPECT_FALSE(accepted.has_velocity);
  const std::array<double, kJointCount> zero_velocity{};
  EXPECT_EQ(accepted.velocity, zero_velocity);
  message.velocities.assign(kJointCount, -0.5);
  ASSERT_TRUE(parse_joint_command(message, 101, accepted));
  EXPECT_TRUE(accepted.has_velocity);
  EXPECT_DOUBLE_EQ(accepted.velocity[6], -0.5);
}

TEST(CommandValidation, WrenchRequiresFiniteExactFrameAndPreservesLastValue) {
  geometry_msgs::msg::WrenchStamped message;
  message.header.frame_id = "left_fr3_stiffness";
  message.wrench.force.x = 2.0;
  WrenchCommand accepted;
  ASSERT_TRUE(parse_wrench_command(message, "left_fr3_stiffness", 10, accepted));
  const auto original = accepted;
  message.header.frame_id = "world";
  EXPECT_FALSE(parse_wrench_command(message, "left_fr3_stiffness", 11, accepted));
  EXPECT_EQ(accepted.wrench, original.wrench);
  message.header.frame_id = "left_fr3_stiffness";
  message.wrench.torque.z = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(parse_wrench_command(message, "left_fr3_stiffness", 12, accepted));
  EXPECT_EQ(accepted.receipt_steady_ns, 10);
}

}  // namespace
}  // namespace lia_franka_controllers
