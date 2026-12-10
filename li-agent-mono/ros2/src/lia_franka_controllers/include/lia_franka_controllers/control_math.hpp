#ifndef LIA_FRANKA_CONTROLLERS__CONTROL_MATH_HPP_
#define LIA_FRANKA_CONTROLLERS__CONTROL_MATH_HPP_

#include <array>

#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

struct JointImpedanceConfig {
  JointVector stiffness{JointVector::Zero()};
  JointVector damping{JointVector::Zero()};
  JointVector effort_limit{JointVector::Zero()};
  JointVector effort_rate_limit{JointVector::Zero()};
  double coriolis_scale{0.0};
  double max_update_period{0.01};
};

struct AdmittanceConfig {
  CartesianVector mass{CartesianVector::Ones()};
  CartesianVector damping{CartesianVector::Ones()};
  CartesianVector stiffness{CartesianVector::Zero()};
  CartesianVector deadband{CartesianVector::Zero()};
  CartesianVector acceleration_limit{CartesianVector::Ones()};
  CartesianVector velocity_limit{CartesianVector::Ones()};
  CartesianVector offset_limit{CartesianVector::Ones()};
  std::array<bool, kCartesianDimension> selected{};
  double filter_alpha{1.0};
  double max_update_period{0.01};
};

struct AdmittanceState {
  CartesianVector filtered_wrench{CartesianVector::Zero()};
  CartesianVector acceleration{CartesianVector::Zero()};
  CartesianVector velocity{CartesianVector::Zero()};
  CartesianVector offset{CartesianVector::Zero()};
};

LIA_FRANKA_CONTROLLERS_PUBLIC bool finite(const JointVector& value) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool finite(const CartesianVector& value) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool finite(const Jacobian& value) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool valid(const JointImpedanceConfig& config) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool valid(const AdmittanceConfig& config) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool valid_period(
    double period, double maximum) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool compute_joint_impedance(
    const JointVector& reference_position,
    const JointVector& reference_velocity,
    const JointVector& measured_position,
    const JointVector& measured_velocity,
    const JointVector& coriolis,
    const JointVector& previous_effort,
    double period,
    const JointImpedanceConfig& config,
    JointVector& effort) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC void neutral_effort(JointVector& effort) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool step_admittance(
    const CartesianVector& measured_wrench,
    const CartesianVector& reference_wrench,
    double period,
    const AdmittanceConfig& config,
    AdmittanceState& state) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool damped_pseudoinverse(
    const Jacobian& jacobian, double damping, Eigen::Matrix<double, 7, 6>& inverse) noexcept;
LIA_FRANKA_CONTROLLERS_PUBLIC bool map_cartesian_correction(
    const Jacobian& jacobian,
    double damping,
    const CartesianVector& offset,
    const CartesianVector& velocity,
    const JointVector& position_limit,
    const JointVector& velocity_limit,
    JointVector& joint_offset,
    JointVector& joint_velocity) noexcept;

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__CONTROL_MATH_HPP_
