#ifndef LIA_FRANKA_CONTROLLERS__JOINT_GOAL_REFERENCE_HPP_
#define LIA_FRANKA_CONTROLLERS__JOINT_GOAL_REFERENCE_HPP_

#include <cmath>
#include <ruckig/ruckig.hpp>

#include "lia_franka_controllers/control_math.hpp"

namespace lia_franka_controllers {

class JointGoalReference {
 public:
  void reset(const JointVector& position) noexcept {
    for (std::size_t i = 0; i < kJointCount; ++i) {
      input_.current_position[i] = position[i];
      input_.current_velocity[i] = input_.current_acceleration[i] = 0.0;
      input_.target_velocity[i] = input_.target_acceleration[i] = 0.0;
    }
    input_.synchronization = ruckig::Synchronization::None;
    generator_.reset();
  }

  bool step(const JointVector& goal, double period, double velocity_limit,
            double acceleration_limit, double jerk_limit,
            const JointVector& lower, const JointVector& upper,
            JointVector& position, JointVector& velocity) {
    if (!valid_period(period, .01) || !finite(goal) ||
        !std::isfinite(velocity_limit) || velocity_limit <= 0.0 ||
        !std::isfinite(acceleration_limit) || acceleration_limit <= 0.0 ||
        !std::isfinite(jerk_limit) || jerk_limit <= 0.0 ||
        !finite(lower) || !finite(upper) || (lower.array() >= upper.array()).any() ||
        (goal.array() < lower.array()).any() || (goal.array() > upper.array()).any()) return false;
    for (std::size_t i = 0; i < kJointCount; ++i) {
      input_.target_position[i] = goal[i];
      input_.max_velocity[i] = velocity_limit;
      input_.max_acceleration[i] = acceleration_limit;
      input_.max_jerk[i] = jerk_limit;
    }
    generator_.delta_time = period;
    const auto result = generator_.update(input_, output_);
    if (result != ruckig::Result::Working && result != ruckig::Result::Finished) return false;
    if (output_.new_calculation) {
      const auto extrema = output_.trajectory.get_position_extrema();
      for (std::size_t i = 0; i < kJointCount; ++i) {
        if (extrema[i].min < lower[i] - 1e-9 || extrema[i].max > upper[i] + 1e-9) return false;
      }
    }
    for (std::size_t i = 0; i < kJointCount; ++i) {
      position[i] = output_.new_position[i];
      velocity[i] = output_.new_velocity[i];
    }
    if (!finite(position) || !finite(velocity)) return false;
    output_.pass_to_input(input_);
    return true;
  }

 private:
  ruckig::Ruckig<kJointCount> generator_{.001};
  ruckig::InputParameter<kJointCount> input_;
  ruckig::OutputParameter<kJointCount> output_;
};

}  // namespace lia_franka_controllers

#endif
