// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/control_math.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Cholesky>

namespace lia_franka_controllers {
namespace {
template <typename Derived>
bool all_finite(const Eigen::MatrixBase<Derived>& value) noexcept {
  return value.array().isFinite().all();
}

template <typename ValueDerived, typename LimitDerived>
typename LimitDerived::PlainObject symmetric_clamp(
    const Eigen::MatrixBase<ValueDerived>& value,
    const Eigen::MatrixBase<LimitDerived>& limit) noexcept {
  return value.cwiseMin(limit).cwiseMax(-limit);
}
}  // namespace

bool finite(const JointVector& value) noexcept { return all_finite(value); }
bool finite(const CartesianVector& value) noexcept { return all_finite(value); }
bool finite(const Jacobian& value) noexcept { return all_finite(value); }

bool valid(const JointImpedanceConfig& config) noexcept {
  return finite(config.stiffness) && finite(config.damping) &&
         finite(config.effort_limit) && finite(config.effort_rate_limit) &&
         (config.stiffness.array() >= 0.0).all() &&
         (config.damping.array() >= 0.0).all() &&
         (config.effort_limit.array() > 0.0).all() &&
         (config.effort_rate_limit.array() > 0.0).all() &&
         std::isfinite(config.coriolis_scale) && config.coriolis_scale >= 0.0 &&
         config.coriolis_scale <= 1.0 && std::isfinite(config.max_update_period) &&
         config.max_update_period > 0.0;
}

bool valid(const AdmittanceConfig& config) noexcept {
  return finite(config.mass) && finite(config.damping) && finite(config.stiffness) &&
         finite(config.deadband) && finite(config.acceleration_limit) &&
         finite(config.velocity_limit) && finite(config.offset_limit) &&
         (config.mass.array() > 0.0).all() && (config.damping.array() > 0.0).all() &&
         (config.stiffness.array() >= 0.0).all() &&
         (config.deadband.array() >= 0.0).all() &&
         (config.acceleration_limit.array() > 0.0).all() &&
         (config.velocity_limit.array() > 0.0).all() &&
         (config.offset_limit.array() > 0.0).all() &&
         std::isfinite(config.filter_alpha) && config.filter_alpha >= 0.0 &&
         config.filter_alpha <= 1.0 && std::isfinite(config.max_update_period) &&
         config.max_update_period > 0.0;
}

bool valid_period(const double period, const double maximum) noexcept {
  return std::isfinite(period) && period > 0.0 && period <= maximum;
}

bool compute_joint_impedance(
    const JointVector& reference_position,
    const JointVector& reference_velocity,
    const JointVector& measured_position,
    const JointVector& measured_velocity,
    const JointVector& coriolis,
    const JointVector& previous_effort,
    const double period,
    const JointImpedanceConfig& config,
    JointVector& effort) noexcept {
  if (!valid(config) || !valid_period(period, config.max_update_period) ||
      !finite(reference_position) || !finite(reference_velocity) ||
      !finite(measured_position) || !finite(measured_velocity) || !finite(coriolis) ||
      !finite(previous_effort)) {
    neutral_effort(effort);
    return false;
  }
  const JointVector raw = config.stiffness.cwiseProduct(reference_position - measured_position) +
                          config.damping.cwiseProduct(reference_velocity - measured_velocity) +
                          config.coriolis_scale * coriolis;
  const JointVector absolute_limited = symmetric_clamp(raw, config.effort_limit);
  const JointVector maximum_delta = config.effort_rate_limit * period;
  effort = previous_effort +
           symmetric_clamp(absolute_limited - previous_effort, maximum_delta);
  if (!finite(effort)) {
    neutral_effort(effort);
    return false;
  }
  return true;
}

void neutral_effort(JointVector& effort) noexcept { effort.setZero(); }

bool step_admittance(
    const CartesianVector& measured_wrench,
    const CartesianVector& reference_wrench,
    const double period,
    const AdmittanceConfig& config,
    AdmittanceState& state) noexcept {
  if (!valid(config) || !valid_period(period, config.max_update_period) ||
      !finite(measured_wrench) || !finite(reference_wrench) ||
      !finite(state.filtered_wrench) || !finite(state.acceleration) ||
      !finite(state.velocity) || !finite(state.offset)) {
    state = AdmittanceState{};
    return false;
  }

  CartesianVector wrench_error = measured_wrench - reference_wrench;
  for (Eigen::Index axis = 0; axis < wrench_error.size(); ++axis) {
    const double magnitude = std::max(0.0, std::abs(wrench_error[axis]) - config.deadband[axis]);
    wrench_error[axis] = std::copysign(magnitude, wrench_error[axis]);
    if (!config.selected[static_cast<std::size_t>(axis)]) {
      wrench_error[axis] = 0.0;
      state.filtered_wrench[axis] = 0.0;
      state.acceleration[axis] = 0.0;
      state.velocity[axis] = 0.0;
      state.offset[axis] = 0.0;
    }
  }

  state.filtered_wrench =
      config.filter_alpha * wrench_error + (1.0 - config.filter_alpha) * state.filtered_wrench;
  const auto unconstrained_acceleration =
      (state.filtered_wrench - config.damping.cwiseProduct(state.velocity) -
       config.stiffness.cwiseProduct(state.offset))
          .cwiseQuotient(config.mass);
  state.acceleration = symmetric_clamp(unconstrained_acceleration, config.acceleration_limit);
  state.velocity = symmetric_clamp(
      state.velocity + period * state.acceleration, config.velocity_limit);

  const CartesianVector previous_offset = state.offset;
  const CartesianVector proposed_offset = previous_offset + period * state.velocity;
  state.offset = symmetric_clamp(proposed_offset, config.offset_limit);
  for (Eigen::Index axis = 0; axis < state.offset.size(); ++axis) {
    if (state.offset[axis] != proposed_offset[axis]) {
      // Back-calculate the realizable velocity so no hidden state remains past a clamp.
      state.velocity[axis] = (state.offset[axis] - previous_offset[axis]) / period;
    }
  }
  if (!finite(state.filtered_wrench) || !finite(state.acceleration) ||
      !finite(state.velocity) || !finite(state.offset)) {
    state = AdmittanceState{};
    return false;
  }
  return true;
}

bool damped_pseudoinverse(
    const Jacobian& jacobian,
    const double damping,
    Eigen::Matrix<double, 7, 6>& inverse) noexcept {
  if (!finite(jacobian) || !std::isfinite(damping) || damping <= 0.0) {
    inverse.setZero();
    return false;
  }
  const Eigen::Matrix<double, 6, 6> normal =
      jacobian * jacobian.transpose() +
      damping * damping * Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::LDLT<Eigen::Matrix<double, 6, 6>> factorization(normal);
  if (factorization.info() != Eigen::Success ||
      (factorization.vectorD().array() <= 0.0).any()) {
    inverse.setZero();
    return false;
  }
  inverse = jacobian.transpose() *
            factorization.solve(Eigen::Matrix<double, 6, 6>::Identity());
  if (!inverse.array().isFinite().all()) {
    inverse.setZero();
    return false;
  }
  return true;
}

bool map_cartesian_correction(
    const Jacobian& jacobian,
    const double damping,
    const CartesianVector& offset,
    const CartesianVector& velocity,
    const JointVector& position_limit,
    const JointVector& velocity_limit,
    JointVector& joint_offset,
    JointVector& joint_velocity) noexcept {
  if (!finite(offset) || !finite(velocity) || !finite(position_limit) ||
      !finite(velocity_limit) || (position_limit.array() <= 0.0).any() ||
      (velocity_limit.array() <= 0.0).any()) {
    joint_offset.setZero();
    joint_velocity.setZero();
    return false;
  }
  Eigen::Matrix<double, 7, 6> inverse;
  if (!damped_pseudoinverse(jacobian, damping, inverse)) {
    joint_offset.setZero();
    joint_velocity.setZero();
    return false;
  }
  joint_offset = symmetric_clamp(inverse * offset, position_limit);
  joint_velocity = symmetric_clamp(inverse * velocity, velocity_limit);
  return finite(joint_offset) && finite(joint_velocity);
}

}  // namespace lia_franka_controllers
