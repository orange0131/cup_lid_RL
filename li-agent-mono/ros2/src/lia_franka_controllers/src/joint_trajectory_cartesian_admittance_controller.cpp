// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/joint_trajectory_cartesian_admittance_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <controller_interface/helpers.hpp>
#include <hardware_interface/types/hardware_interface_type_values.hpp>

#include "lia_franka_controllers/command_validation.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace lia_franka_controllers {
namespace {

template <typename Vector>
bool copy_parameter_vector(const std::vector<double>& input, Vector& output) noexcept {
  if (input.size() != static_cast<std::size_t>(output.size())) {
    return false;
  }
  for (Eigen::Index index = 0; index < output.size(); ++index) {
    output[index] = input[static_cast<std::size_t>(index)];
  }
  return output.array().isFinite().all();
}

std::int64_t steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool finite_point(const trajectory_msgs::msg::JointTrajectoryPoint& point) noexcept {
  return std::all_of(point.positions.begin(), point.positions.end(), [](const double value) {
           return std::isfinite(value);
         }) &&
         std::all_of(point.velocities.begin(), point.velocities.end(), [](const double value) {
           return std::isfinite(value);
         });
}

}  // namespace

JointTrajectoryCartesianAdmittanceController::JointTrajectoryCartesianAdmittanceController() =
    default;

JointTrajectoryCartesianAdmittanceController::JointTrajectoryCartesianAdmittanceController(
    std::unique_ptr<FrankaModelAccess> model_access)
    : model_access_(std::move(model_access)), injected_model_access_(true) {}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_init() {
  const auto base_result = joint_trajectory_controller::JointTrajectoryController::on_init();
  if (base_result != controller_interface::CallbackReturn::SUCCESS) {
    return base_result;
  }
  try {
    extension_parameter_listener_ = std::make_shared<
        joint_trajectory_cartesian_admittance_controller::ParamListener>(get_node());
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

bool JointTrajectoryCartesianAdmittanceController::load_extension_parameters() {
  extension_parameters_ = extension_parameter_listener_->get_params();
  if (extension_parameters_.wrench_frame.empty() ||
      !copy_parameter_vector(extension_parameters_.k_gains, impedance_config_.stiffness) ||
      !copy_parameter_vector(extension_parameters_.d_gains, impedance_config_.damping) ||
      !copy_parameter_vector(
          extension_parameters_.effort_limits, impedance_config_.effort_limit) ||
      !copy_parameter_vector(
          extension_parameters_.effort_rate_limits, impedance_config_.effort_rate_limit) ||
      !copy_parameter_vector(extension_parameters_.cartesian_mass, admittance_config_.mass) ||
      !copy_parameter_vector(
          extension_parameters_.cartesian_damping, admittance_config_.damping) ||
      !copy_parameter_vector(
          extension_parameters_.cartesian_stiffness, admittance_config_.stiffness) ||
      !copy_parameter_vector(extension_parameters_.wrench_deadband, admittance_config_.deadband) ||
      !copy_parameter_vector(
          extension_parameters_.cartesian_acceleration_limits,
          admittance_config_.acceleration_limit) ||
      !copy_parameter_vector(
          extension_parameters_.cartesian_velocity_limits,
          admittance_config_.velocity_limit) ||
      !copy_parameter_vector(
          extension_parameters_.joint_correction_limits, joint_correction_limit_) ||
      !copy_parameter_vector(
          extension_parameters_.joint_correction_rate_limits,
          joint_correction_rate_limit_) ||
      extension_parameters_.selected_axes.size() != kCartesianDimension ||
      extension_parameters_.cartesian_translation_limits.size() != 3 ||
      extension_parameters_.cartesian_rotation_limits.size() != 3) {
    return false;
  }
  for (std::size_t axis = 0; axis < kCartesianDimension; ++axis) {
    admittance_config_.selected[axis] = extension_parameters_.selected_axes[axis];
    admittance_config_.offset_limit[static_cast<Eigen::Index>(axis)] =
        axis < 3 ? extension_parameters_.cartesian_translation_limits[axis]
                 : extension_parameters_.cartesian_rotation_limits[axis - 3];
  }
  impedance_config_.coriolis_scale = extension_parameters_.coriolis_scale;
  impedance_config_.max_update_period = extension_parameters_.max_update_period;
  admittance_config_.filter_alpha = extension_parameters_.wrench_filter_alpha;
  admittance_config_.max_update_period = extension_parameters_.max_update_period;
  return valid(impedance_config_) && valid(admittance_config_) &&
         joint_correction_limit_.array().isFinite().all() &&
         joint_correction_rate_limit_.array().isFinite().all() &&
         (joint_correction_limit_.array() > 0.0).all() &&
         (joint_correction_rate_limit_.array() > 0.0).all() &&
         std::isfinite(extension_parameters_.pseudoinverse_damping) &&
         extension_parameters_.pseudoinverse_damping > 0.0 &&
         std::isfinite(extension_parameters_.wrench_reference_timeout) &&
         extension_parameters_.wrench_reference_timeout > 0.0;
}

bool JointTrajectoryCartesianAdmittanceController::derive_franka_resources() {
  if (params_.joints.size() != kJointCount) {
    return false;
  }
  std::string resource;
  for (std::size_t index = 0; index < kJointCount; ++index) {
    const auto suffix = "_joint" + std::to_string(index + 1);
    const auto& joint = params_.joints[index];
    if (joint.size() <= suffix.size() ||
        joint.compare(joint.size() - suffix.size(), suffix.size(), suffix) != 0) {
      return false;
    }
    const auto candidate = joint.substr(0, joint.size() - suffix.size());
    if (candidate.empty() || (!resource.empty() && candidate != resource)) {
      return false;
    }
    resource = candidate;
  }
  robot_resource_name_ = resource;
  const auto sensor = resource + "_tcp/";
  wrench_interface_names_ = {
      sensor + "force.x", sensor + "force.y", sensor + "force.z",
      sensor + "torque.x", sensor + "torque.y", sensor + "torque.z"};
  return true;
}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_configure(
    const rclcpp_lifecycle::State& previous_state) {
  const auto base_result =
      joint_trajectory_controller::JointTrajectoryController::on_configure(previous_state);
  if (base_result != controller_interface::CallbackReturn::SUCCESS) {
    return base_result;
  }
  try {
    if (!load_extension_parameters() || !derive_franka_resources()) {
      return controller_interface::CallbackReturn::ERROR;
    }
    if (!injected_model_access_) {
      model_access_ = std::make_unique<SemanticFrankaModelAccess>(
          robot_resource_name_ + "/robot_model", robot_resource_name_ + "/robot_state");
    }
    if (!model_access_) {
      return controller_interface::CallbackReturn::ERROR;
    }
    wrench_subscription_ = get_node()->create_subscription<geometry_msgs::msg::WrenchStamped>(
        "~/wrench_reference", rclcpp::SystemDefaultsQoS(),
        [this](const geometry_msgs::msg::WrenchStamped::SharedPtr message) {
          WrenchCommand accepted = wrench_commands_.read_from_realtime();
          if (parse_wrench_command(
                  *message, extension_parameters_.wrench_frame, steady_now_ns(), accepted)) {
            wrench_commands_.write_from_non_realtime(accepted);
          } else {
            diagnostics_.record(DiagnosticCode::kRejectedCommand);
          }
        });
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
JointTrajectoryCartesianAdmittanceController::state_interface_configuration() const {
  auto configuration =
      joint_trajectory_controller::JointTrajectoryController::state_interface_configuration();
  if (model_access_) {
    const auto model_names = model_access_->interface_names();
    configuration.names.insert(
        configuration.names.end(), model_names.begin(), model_names.end());
  }
  configuration.names.insert(
      configuration.names.end(), wrench_interface_names_.begin(), wrench_interface_names_.end());
  return configuration;
}

bool JointTrajectoryCartesianAdmittanceController::bind_extension_interfaces() {
  wrench_interfaces_.clear();
  return controller_interface::get_ordered_interfaces(
      state_interfaces_, wrench_interface_names_, "", wrench_interfaces_);
}

bool JointTrajectoryCartesianAdmittanceController::read_wrench(
    CartesianVector& wrench) const noexcept {
  if (wrench_interfaces_.size() != kCartesianDimension) {
    return false;
  }
  for (std::size_t axis = 0; axis < kCartesianDimension; ++axis) {
    wrench[static_cast<Eigen::Index>(axis)] = wrench_interfaces_[axis].get().get_value();
  }
  return finite(wrench);
}

bool JointTrajectoryCartesianAdmittanceController::copy_joint_state(
    const trajectory_msgs::msg::JointTrajectoryPoint& point,
    JointVector& position,
    JointVector& velocity) const noexcept {
  if (point.positions.size() != kJointCount || point.velocities.size() != kJointCount ||
      !finite_point(point)) {
    return false;
  }
  for (std::size_t index = 0; index < kJointCount; ++index) {
    position[static_cast<Eigen::Index>(index)] = point.positions[index];
    velocity[static_cast<Eigen::Index>(index)] = point.velocities[index];
  }
  return true;
}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_activate(
    const rclcpp_lifecycle::State& previous_state) {
  write_neutral();
  wrench_commands_.clear_from_non_realtime();
  last_controller_time_ns_ = -1;
  reset_admittance();
  const auto base_result =
      joint_trajectory_controller::JointTrajectoryController::on_activate(previous_state);
  if (base_result != controller_interface::CallbackReturn::SUCCESS) {
    write_neutral();
    return base_result;
  }
  CartesianVector wrench;
  JointVector position;
  JointVector velocity;
  try {
    if (!bind_extension_interfaces() || !read_wrench(wrench) ||
        !copy_joint_state(state_current_, position, velocity)) {
      write_neutral();
      return controller_interface::CallbackReturn::ERROR;
    }
    model_access_->assign(state_interfaces_);
  } catch (const std::exception&) {
    write_neutral();
    return controller_interface::CallbackReturn::ERROR;
  }
  admittance_state_.filtered_wrench = wrench;
  previous_effort_.setZero();
  was_holding_ = rt_is_holding_.load(std::memory_order_acquire);
  write_neutral();
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type JointTrajectoryCartesianAdmittanceController::update(
    const rclcpp::Time& time, const rclcpp::Duration& period) {
  const double seconds = period.seconds();
  const auto controller_time_ns = time.nanoseconds();
  if (!valid_period(seconds, impedance_config_.max_update_period) ||
      (last_controller_time_ns_ >= 0 && controller_time_ns <= last_controller_time_ns_)) {
    return fatal(DiagnosticCode::kInvalidState);
  }
  last_controller_time_ns_ = controller_time_ns;

  const auto base_result =
      joint_trajectory_controller::JointTrajectoryController::update(time, period);
  if (base_result != controller_interface::return_type::OK) {
    return fatal(DiagnosticCode::kInvalidState);
  }

  JointVector position;
  JointVector velocity;
  JointVector nominal_position;
  JointVector nominal_velocity;
  CartesianVector measured_wrench;
  if (!copy_joint_state(state_current_, position, velocity) ||
      !copy_joint_state(state_desired_, nominal_position, nominal_velocity) ||
      !read_wrench(measured_wrench)) {
    return fatal(DiagnosticCode::kInvalidState);
  }

  const bool holding = rt_is_holding_.load(std::memory_order_acquire);
  if (holding && !was_holding_) {
    reset_admittance();
  }
  was_holding_ = holding;

  CartesianVector reference_wrench = CartesianVector::Zero();
  const auto wrench_command = wrench_commands_.read_from_realtime();
  const auto wrench_timeout_ns = static_cast<std::int64_t>(
      extension_parameters_.wrench_reference_timeout * 1.0e9);
  if (wrench_command.valid &&
      fresh(steady_now_ns(), wrench_command.receipt_steady_ns, wrench_timeout_ns)) {
    reference_wrench = Eigen::Map<const CartesianVector>(wrench_command.wrench.data());
  }
  if (!step_admittance(
          measured_wrench, reference_wrench, seconds, admittance_config_, admittance_state_)) {
    return fatal(DiagnosticCode::kInvalidState);
  }

  std::array<double, kJointCount> coriolis_values;
  std::array<double, kCartesianDimension * kJointCount> jacobian_values;
  try {
    coriolis_values = model_access_->coriolis();
    jacobian_values = model_access_->zero_jacobian();
  } catch (const std::exception&) {
    return fatal(DiagnosticCode::kSemanticFailure);
  }
  const JointVector coriolis = Eigen::Map<const JointVector>(coriolis_values.data());
  const Jacobian jacobian = Eigen::Map<const Jacobian>(jacobian_values.data());
  if (!finite(coriolis) || !finite(jacobian)) {
    return fatal(DiagnosticCode::kSemanticFailure);
  }
  JointVector joint_offset;
  JointVector joint_offset_velocity;
  if (!map_cartesian_correction(
          jacobian, extension_parameters_.pseudoinverse_damping, admittance_state_.offset,
          admittance_state_.velocity, joint_correction_limit_, joint_correction_rate_limit_,
          joint_offset, joint_offset_velocity)) {
    return fatal(DiagnosticCode::kSemanticFailure);
  }

  const JointVector reference_position = nominal_position + joint_offset;
  const JointVector reference_velocity = nominal_velocity + joint_offset_velocity;
  JointVector effort;
  if (!compute_joint_impedance(
          reference_position, reference_velocity, position, velocity, coriolis,
          previous_effort_, seconds, impedance_config_, effort) ||
      joint_command_interface_.size() <= kUpstreamEffortInterfaceIndex ||
      joint_command_interface_[kUpstreamEffortInterfaceIndex].size() != kJointCount) {
    return fatal(DiagnosticCode::kInvalidState);
  }
  previous_effort_ = effort;
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    joint_command_interface_[kUpstreamEffortInterfaceIndex][joint].get().set_value(
        effort[static_cast<Eigen::Index>(joint)]);
  }
  return controller_interface::return_type::OK;
}

void JointTrajectoryCartesianAdmittanceController::reset_admittance() noexcept {
  admittance_state_ = AdmittanceState{};
}

void JointTrajectoryCartesianAdmittanceController::write_neutral() noexcept {
  if (joint_command_interface_.size() > kUpstreamEffortInterfaceIndex &&
      joint_command_interface_[kUpstreamEffortInterfaceIndex].size() == kJointCount) {
    for (auto& interface : joint_command_interface_[kUpstreamEffortInterfaceIndex]) {
      interface.get().set_value(0.0);
    }
  } else {
    for (auto& interface : command_interfaces_) {
      interface.set_value(0.0);
    }
  }
  previous_effort_.setZero();
}

controller_interface::return_type JointTrajectoryCartesianAdmittanceController::fatal(
    const DiagnosticCode code) noexcept {
  write_neutral();
  reset_admittance();
  diagnostics_.record(code);
  return controller_interface::return_type::ERROR;
}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_deactivate(
    const rclcpp_lifecycle::State& previous_state) {
  write_neutral();
  reset_admittance();
  wrench_commands_.clear_from_non_realtime();
  wrench_interfaces_.clear();
  if (model_access_) {
    model_access_->release();
  }
  return joint_trajectory_controller::JointTrajectoryController::on_deactivate(previous_state);
}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_cleanup(
    const rclcpp_lifecycle::State& previous_state) {
  write_neutral();
  wrench_subscription_.reset();
  wrench_commands_.clear_from_non_realtime();
  wrench_interfaces_.clear();
  if (model_access_) {
    model_access_->release();
  }
  if (!injected_model_access_) {
    model_access_.reset();
  }
  return joint_trajectory_controller::JointTrajectoryController::on_cleanup(previous_state);
}

controller_interface::CallbackReturn
JointTrajectoryCartesianAdmittanceController::on_error(
    const rclcpp_lifecycle::State& previous_state) {
  write_neutral();
  reset_admittance();
  wrench_commands_.clear_from_non_realtime();
  wrench_interfaces_.clear();
  if (model_access_) {
    model_access_->release();
  }
  return joint_trajectory_controller::JointTrajectoryController::on_error(previous_state);
}

}  // namespace lia_franka_controllers

PLUGINLIB_EXPORT_CLASS(
    lia_franka_controllers::JointTrajectoryCartesianAdmittanceController,
    controller_interface::ControllerInterface)
