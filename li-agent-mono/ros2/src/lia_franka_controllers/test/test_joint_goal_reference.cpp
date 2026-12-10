#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "lia_franka_controllers/joint_goal_reference.hpp"

namespace lia_franka_controllers {
namespace {

TEST(JointGoalReference, RetargetingPreservesVelocityAccelerationAndJerkLimits) {
  JointGoalReference generator;
  generator.reset(JointVector::Zero());
  JointVector position = JointVector::Zero(), velocity = JointVector::Zero();
  JointVector previous_velocity = velocity, previous_acceleration = velocity;
  const JointVector lower = JointVector::Constant(-2.0), upper = -lower;
  double peak_velocity = 0.0;
  Eigen::internal::set_is_malloc_allowed(false);
  for (int tick = 0; tick < 9000; ++tick) {
    const JointVector goal = JointVector::Constant(tick < 5000 ? (tick / 333 % 2 ? -.8 : .8) : .4);
    ASSERT_TRUE(generator.step(goal, .001, .72, 2.0, 20.0, lower, upper, position, velocity));
    const JointVector acceleration = (velocity - previous_velocity) / .001;
    EXPECT_LE(velocity.cwiseAbs().maxCoeff(), .72 + 1e-8);
    EXPECT_LE(acceleration.cwiseAbs().maxCoeff(), 2.0 + 1e-8);
    EXPECT_LE((acceleration - previous_acceleration).cwiseAbs().maxCoeff() / .001, 20.0 + 1e-5);
    EXPECT_TRUE((position.array() >= lower.array()).all());
    EXPECT_TRUE((position.array() <= upper.array()).all());
    peak_velocity = std::max(peak_velocity, velocity.cwiseAbs().maxCoeff());
    previous_velocity = velocity;
    previous_acceleration = acceleration;
  }
  Eigen::internal::set_is_malloc_allowed(true);
  EXPECT_GT(peak_velocity, .6);
  EXPECT_TRUE(position.isApprox(JointVector::Constant(.4), 1e-8));
  EXPECT_LT(velocity.cwiseAbs().maxCoeff(), 1e-8);
}

TEST(JointGoalReference, RejectsInvalidGoalsAndTiming) {
  JointGoalReference generator;
  generator.reset(JointVector::Zero());
  JointVector position, velocity;
  const JointVector lower = JointVector::Constant(-1.0), upper = -lower;
  EXPECT_FALSE(generator.step(upper * 2, .001, .72, 2, 20, lower, upper, position, velocity));
  EXPECT_FALSE(generator.step(upper, 0, .72, 2, 20, lower, upper, position, velocity));
  EXPECT_FALSE(generator.step(upper, .02, .72, 2, 20, lower, upper, position, velocity));
  EXPECT_FALSE(generator.step(upper, .001, 0, 2, 20, lower, upper, position, velocity));
  EXPECT_FALSE(generator.step(upper, .001, .72, 2, 20, upper, lower, position, velocity));
  EXPECT_FALSE(generator.step(upper * std::numeric_limits<double>::quiet_NaN(),
                              .001, .72, 2, 20, lower, upper, position, velocity));
}

TEST(JointGoalReference, SyntheticWristPlantFollowsWithoutMeasuredPositionClamp) {
  JointGoalReference generator;
  generator.reset(JointVector::Zero());
  JointImpedanceConfig config;
  config.stiffness << 600, 600, 600, 600, 250, 150, 50;
  config.damping << 30, 30, 30, 25, 25, 25, 15;
  config.effort_limit << 87, 87, 87, 87, 12, 12, 12;
  config.effort_rate_limit << 1000, 1000, 1000, 1000, 500, 500, 500;
  JointVector inertia;
  inertia << 1, 1, 1, 1, .3, .2, .1;
  JointVector q = JointVector::Zero(), dq = q, effort = q, old_q = q, old_dq = q, old_effort = q;
  JointVector reference = q, velocity = q, old_target = q, goal = q;
  const JointVector lower = JointVector::Constant(-2.0), upper = -lower;
  for (int tick = 0; tick < 3000; ++tick) {
    if (tick % 33 == 0) {
      goal.setConstant(std::min(.6, tick * .001 * .5));
      old_target = old_q + (goal - old_q).cwiseMin(.024).cwiseMax(-.024);
    }
    ASSERT_TRUE(generator.step(goal, .001, .72, 2, 20, lower, upper, reference, velocity));
    JointVector next_effort, next_old_effort;
    ASSERT_TRUE(compute_joint_impedance(reference, velocity, q, dq, JointVector::Zero(),
                                       effort, .001, config, next_effort));
    ASSERT_TRUE(compute_joint_impedance(old_target, JointVector::Zero(), old_q, old_dq,
                                       JointVector::Zero(), old_effort, .001, config, next_old_effort));
    effort = next_effort;
    old_effort = next_old_effort;
    dq += effort.cwiseQuotient(inertia) * .001;
    old_dq += old_effort.cwiseQuotient(inertia) * .001;
    q += dq * .001;
    old_q += old_dq * .001;
  }
  for (int joint = 4; joint < 7; ++joint) {
    RecordProperty("new_joint" + std::to_string(joint + 1) + "_error_rad", std::to_string(std::abs(.6 - q[joint])));
    RecordProperty("old_joint" + std::to_string(joint + 1) + "_error_rad", std::to_string(std::abs(.6 - old_q[joint])));
    EXPECT_NEAR(q[joint], .6, .01);
  }
  EXPECT_GT(.6 - old_q[6], .3);
}

}  // namespace
}  // namespace lia_franka_controllers
