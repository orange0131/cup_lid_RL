// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "lia_franka_controllers/control_math.hpp"
#include "franka_interface_layout.hpp"
#include "lia_franka_controllers/realtime.hpp"

namespace lia_franka_controllers {
namespace {

JointImpedanceConfig impedance_config() {
  JointImpedanceConfig config;
  config.stiffness.setConstant(10.0);
  config.damping.setConstant(2.0);
  config.effort_limit.setConstant(100.0);
  config.effort_rate_limit.setConstant(1000.0);
  config.max_update_period = 0.01;
  return config;
}

AdmittanceConfig admittance_config() {
  AdmittanceConfig config;
  config.mass.setOnes();
  config.damping.setConstant(2.0);
  config.stiffness.setConstant(4.0);
  config.deadband.setZero();
  config.acceleration_limit.setConstant(100.0);
  config.velocity_limit.setConstant(10.0);
  config.offset_limit.setConstant(1.0);
  config.selected = {true, false, false, false, false, false};
  config.filter_alpha = 1.0;
  config.max_update_period = 0.01;
  return config;
}

TEST(InterfaceNames, NormalizesOfficialPrefixesAndClaimsExactOrder) {
  EXPECT_EQ(joint_names("fr3", "").front(), "fr3_joint1");
  EXPECT_EQ(joint_names("fr3", "left").back(), "left_fr3_joint7");
  EXPECT_EQ(joint_names("fr3", "right").front(), "right_fr3_joint1");
  EXPECT_EQ(model_state_interface_names("fr3", "left")[0], "left_fr3/robot_model");
  EXPECT_EQ(wrench_state_interface_names("fr3", "left")[5], "left_fr3_tcp/torque.z");
  EXPECT_THROW(joint_names("fr3", "left_"), std::invalid_argument);

  const auto expected = joint_state_interface_names("fr3", "left");
  std::vector<std::string> assigned(expected.begin(), expected.end());
  EXPECT_TRUE(exact_interface_order(assigned, expected));
  assigned.pop_back();
  EXPECT_FALSE(exact_interface_order(assigned, expected));
  assigned.assign(expected.begin(), expected.end());
  assigned[1] = assigned[0];
  EXPECT_FALSE(exact_interface_order(assigned, expected));
  assigned.assign(expected.begin(), expected.end());
  std::swap(assigned[0], assigned[1]);
  EXPECT_FALSE(exact_interface_order(assigned, expected));
}

TEST(JointImpedance, GoldenCoriolisAndClampOrder) {
  auto config = impedance_config();
  const JointVector q_ref = JointVector::Constant(1.0);
  const JointVector dq_ref = JointVector::Constant(0.5);
  const JointVector q = JointVector::Constant(0.25);
  const JointVector dq = JointVector::Constant(0.1);
  const JointVector coriolis = JointVector::Constant(3.0);
  const JointVector previous = JointVector::Zero();
  JointVector effort;

  config.coriolis_scale = 0.0;
  ASSERT_TRUE(compute_joint_impedance(q_ref, dq_ref, q, dq, coriolis, previous, 0.001,
                                      config, effort));
  EXPECT_TRUE(effort.isApprox(JointVector::Constant(1.0)));  // rate clamp after raw 8.3

  config.coriolis_scale = 1.0;
  config.effort_rate_limit.setConstant(20000.0);
  ASSERT_TRUE(compute_joint_impedance(q_ref, dq_ref, q, dq, coriolis, previous, 0.001,
                                      config, effort));
  EXPECT_TRUE(effort.isApprox(JointVector::Constant(11.3)));

  config.effort_limit.setConstant(5.0);
  ASSERT_TRUE(compute_joint_impedance(q_ref, dq_ref, q, dq, coriolis, previous, 0.002,
                                      config, effort));
  EXPECT_TRUE(effort.isApprox(JointVector::Constant(5.0)));
}

TEST(JointImpedance, InvalidInputNeutralizesWithoutNaN) {
  auto config = impedance_config();
  JointVector effort = JointVector::Ones();
  JointVector invalid = JointVector::Zero();
  invalid[3] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(compute_joint_impedance(invalid, JointVector::Zero(), JointVector::Zero(),
                                       JointVector::Zero(), JointVector::Zero(),
                                       JointVector::Zero(), 0.001, config, effort));
  EXPECT_TRUE(effort.isZero());
  EXPECT_FALSE(compute_joint_impedance(JointVector::Zero(), JointVector::Zero(),
                                       JointVector::Zero(), JointVector::Zero(),
                                       JointVector::Zero(), JointVector::Zero(), 0.02,
                                       config, effort));
}

TEST(ConfigurationValidation, RejectsNonFiniteGainToleranceFilterAndLimit) {
  auto joint = impedance_config();
  EXPECT_TRUE(valid(joint));
  joint.stiffness[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(valid(joint));

  auto admittance = admittance_config();
  EXPECT_TRUE(valid(admittance));
  admittance.filter_alpha = 1.01;
  EXPECT_FALSE(valid(admittance));
  admittance = admittance_config();
  admittance.offset_limit[2] = 0.0;
  EXPECT_FALSE(valid(admittance));

}

TEST(Admittance, SelectedAxisStepReleaseAndDeadband) {
  auto config = admittance_config();
  config.deadband[0] = 1.0;
  AdmittanceState state;
  CartesianVector wrench = CartesianVector::Zero();
  wrench[0] = 3.0;
  ASSERT_TRUE(step_admittance(wrench, CartesianVector::Zero(), 0.01, config, state));
  EXPECT_DOUBLE_EQ(state.acceleration[0], 2.0);
  EXPECT_DOUBLE_EQ(state.velocity[0], 0.02);
  EXPECT_DOUBLE_EQ(state.offset[0], 0.0002);
  EXPECT_TRUE(state.offset.tail<5>().isZero());
  const double energy_before =
      0.5 * state.velocity.squaredNorm() + 2.0 * state.offset.squaredNorm();
  for (int index = 0; index < 100; ++index) {
    ASSERT_TRUE(step_admittance(CartesianVector::Zero(), CartesianVector::Zero(), 0.01,
                                config, state));
  }
  const double energy_after =
      0.5 * state.velocity.squaredNorm() + 2.0 * state.offset.squaredNorm();
  EXPECT_LT(energy_after, energy_before);
}

TEST(Admittance, ClampBackCalculatesAndInvalidInputResets) {
  auto config = admittance_config();
  config.offset_limit.setConstant(0.001);
  config.velocity_limit.setConstant(1.0);
  AdmittanceState state;
  CartesianVector wrench = CartesianVector::Zero();
  wrench[0] = 100.0;
  for (int index = 0; index < 20; ++index) {
    ASSERT_TRUE(step_admittance(wrench, CartesianVector::Zero(), 0.01, config, state));
  }
  EXPECT_DOUBLE_EQ(state.offset[0], 0.001);
  EXPECT_DOUBLE_EQ(state.velocity[0], 0.0);
  wrench[0] = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(step_admittance(wrench, CartesianVector::Zero(), 0.01, config, state));
  EXPECT_TRUE(state.offset.isZero());
}

TEST(Pseudoinverse, FullRankRankDeficientAndBoundedMapping) {
  Jacobian jacobian = Jacobian::Zero();
  jacobian.block<6, 6>(0, 0).setIdentity();
  Eigen::Matrix<double, 7, 6> inverse;
  ASSERT_TRUE(damped_pseudoinverse(jacobian, 0.1, inverse));
  EXPECT_NEAR(inverse(0, 0), 1.0 / 1.01, 1e-12);
  jacobian.row(5).setZero();
  ASSERT_TRUE(damped_pseudoinverse(jacobian, 0.1, inverse));
  EXPECT_TRUE(inverse.array().isFinite().all());

  JointVector q_limit = JointVector::Constant(0.01);
  JointVector dq_limit = JointVector::Constant(0.02);
  JointVector q_correction;
  JointVector dq_correction;
  ASSERT_TRUE(map_cartesian_correction(
      jacobian, 0.1, CartesianVector::Ones(), CartesianVector::Ones(), q_limit,
      dq_limit, q_correction, dq_correction));
  EXPECT_LE(q_correction.cwiseAbs().maxCoeff(), 0.01);
  EXPECT_LE(dq_correction.cwiseAbs().maxCoeff(), 0.02);
  EXPECT_FALSE(damped_pseudoinverse(jacobian, 0.0, inverse));
}

TEST(RealtimePrimitives, RejectDoesNotOverwriteAndUpdatePathAllocatesNothing) {
  RealtimeMailbox<JointCommand> mailbox;
  JointCommand valid_command;
  valid_command.position.fill(1.0);
  valid_command.valid = true;
  valid_command.receipt_steady_ns = 10;
  mailbox.write_from_non_realtime(valid_command);
  EXPECT_TRUE(mailbox.read_from_realtime().valid);
  EXPECT_TRUE(fresh(15, 10, 5));
  EXPECT_FALSE(fresh(16, 10, 5));

  auto config = impedance_config();
  JointVector effort;
  Eigen::internal::set_is_malloc_allowed(false);
  const auto snapshot = mailbox.read_from_realtime();
  const bool result = compute_joint_impedance(
      Eigen::Map<const JointVector>(snapshot.position.data()), JointVector::Zero(),
      JointVector::Zero(), JointVector::Zero(), JointVector::Zero(), JointVector::Zero(),
      0.001, config, effort);
  Eigen::internal::set_is_malloc_allowed(true);
  EXPECT_TRUE(result);
}

}  // namespace
}  // namespace lia_franka_controllers
