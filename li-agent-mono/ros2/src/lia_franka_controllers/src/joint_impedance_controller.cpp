// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/joint_impedance_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <string>
#include <vector>

#include "lia_franka_controllers/command_validation.hpp"
#include "lia_franka_controllers/gello_control.hpp"
#include "franka_interface_layout.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace lia_franka_controllers {
namespace {
bool copy_vector(const std::vector<double>& input, JointVector& output) noexcept {
  if (input.size() != kJointCount) {
    return false;
  }
  for (std::size_t index = 0; index < kJointCount; ++index) {
    output[static_cast<Eigen::Index>(index)] = input[index];
  }
  return finite(output);
}
}  // namespace

controller_interface::CallbackReturn JointImpedanceController::on_init() {
  try {
    parameter_listener_ =
        std::make_shared<joint_impedance_controller::ParamListener>(get_node());
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn JointImpedanceController::on_configure(
    const rclcpp_lifecycle::State&) {
  try {
    parameters_ = parameter_listener_->get_params();
    if (!valid_robot_identity(parameters_.robot_type, parameters_.arm_prefix) ||
        !copy_vector(parameters_.k_gains, impedance_config_.stiffness) ||
        !copy_vector(parameters_.d_gains, impedance_config_.damping) ||
        !copy_vector(parameters_.effort_limits, impedance_config_.effort_limit) ||
        !copy_vector(parameters_.effort_rate_limits, impedance_config_.effort_rate_limit) ||
        !std::isfinite(parameters_.command_timeout) || parameters_.command_timeout <= 0.0) {
      return controller_interface::CallbackReturn::ERROR;
    }
    impedance_config_.coriolis_scale = parameters_.coriolis_scale;
    impedance_config_.max_update_period = parameters_.max_update_period;
    if (!valid(impedance_config_)) {
      return controller_interface::CallbackReturn::ERROR;
    }
    if ((parameters_.streaming_mode && parameters_.gello_mode) ||
        !std::isfinite(parameters_.interpolation_min_s) ||
        !std::isfinite(parameters_.interpolation_max_s) ||
        parameters_.interpolation_min_s <= 0.0 ||
        parameters_.interpolation_max_s < parameters_.interpolation_min_s ||
        !std::isfinite(parameters_.state_publish_rate) || parameters_.state_publish_rate <= 0.0) {
      return controller_interface::CallbackReturn::ERROR;
    }
    goal_bounds_valid_ = copy_vector(parameters_.goal_position_lower, goal_lower_) &&
        copy_vector(parameters_.goal_position_upper, goal_upper_) &&
        (goal_lower_.array() < goal_upper_.array()).all();
    if ((!parameters_.goal_position_lower.empty() || !parameters_.goal_position_upper.empty()) &&
        !goal_bounds_valid_) return controller_interface::CallbackReturn::ERROR;
    for (const double limit : {parameters_.goal_velocity_limit, parameters_.goal_acceleration_limit,
                              parameters_.goal_jerk_limit, parameters_.goal_tracking_error}) {
      if (!std::isfinite(limit) || limit <= 0.0) return controller_interface::CallbackReturn::ERROR;
    }
    const auto model_names =
        model_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
    robot_model_ = std::make_unique<franka_semantic_components::FrankaRobotModel>(
        model_names[0], model_names[1]);
    if (parameters_.streaming_mode) {
      const auto names = joint_names(parameters_.robot_type, parameters_.arm_prefix);
      const std::vector<std::string> expected(names.begin(), names.end());
      stream_subscription_ = get_node()->create_subscription<lia_interfaces::msg::ArmCommand>(
          "~/stream_command", rclcpp::QoS(1),
          [this](const lia_interfaces::msg::ArmCommand::SharedPtr message) {
            receive_stream_command(*message, 0.0);
          });
      if (goal_bounds_valid_) {
        goal_subscription_ = get_node()->create_subscription<lia_interfaces::msg::ArmGoal>(
            "~/joint_goal", rclcpp::QoS(1),
            [this](const lia_interfaces::msg::ArmGoal::SharedPtr message) {
              if (message->velocity_limit > 0.0) receive_stream_command(message->target, message->velocity_limit);
            });
      }
      hold_service_ = get_node()->create_service<lia_interfaces::srv::SetArmHold>(
          "~/set_hold", [this](const std::shared_ptr<lia_interfaces::srv::SetArmHold::Request> request,
                                std::shared_ptr<lia_interfaces::srv::SetArmHold::Response> response) {
            response->accepted = active_.load() && request->control_id > 0 &&
                request->control_id >= last_hold_request_.id &&
                (request->control_id != last_hold_request_.id || request->hold == last_hold_request_.hold);
            if (!response->accepted) { response->message = "Inactive or stale/conflicting control request"; return; }
            if (request->control_id > last_hold_request_.id) {
              last_hold_request_ = {request->control_id, request->hold};
              received_sequence_ = 0;
              hold_mailbox_.write_from_non_realtime(last_hold_request_);
            }
            response->message = "Queued; require matching valid ArmControlState";
          });
      stream_state_publisher_ = get_node()->create_publisher<lia_interfaces::msg::ArmControlState>("~/stream_state", rclcpp::QoS(1));
      realtime_state_ = std::make_unique<realtime_tools::RealtimePublisher<lia_interfaces::msg::ArmControlState>>(stream_state_publisher_);
      auto& message = realtime_state_->msg_;
      message.joint_names = expected;
      message.reference_position.resize(kJointCount);
      message.reference_velocity.resize(kJointCount);
      message.position.resize(kJointCount);
      message.velocity.resize(kJointCount);
      message.effort.resize(kJointCount);
    } else {
      command_subscription_ = get_node()->create_subscription<
          trajectory_msgs::msg::JointTrajectoryPoint>(
          "~/command", rclcpp::SystemDefaultsQoS(),
          [this](const trajectory_msgs::msg::JointTrajectoryPoint::SharedPtr message) {
            JointCommand accepted = command_mailbox_.read_from_realtime();
            if (parse_joint_command(*message, steady_now_ns(), accepted) &&
                (!parameters_.gello_mode || !accepted.has_velocity)) {
              command_mailbox_.write_from_non_realtime(accepted);
            } else {
              diagnostics_.record(DiagnosticCode::kRejectedCommand);
            }
          });
    }
    if (parameters_.gello_mode) {
      auto publisher = get_node()->create_publisher<State>("~/controller_state", 1);
      state_publisher_ = std::make_shared<realtime_tools::RealtimePublisher<State>>(publisher);
      auto& message = state_publisher_->msg_;
      const auto names = joint_names(parameters_.robot_type, parameters_.arm_prefix);
      message.joint_names.assign(names.begin(), names.end());
      message.reference.positions.resize(kJointCount);
      message.reference.velocities.assign(kJointCount, 0.0);
      message.feedback.positions.resize(kJointCount);
      message.feedback.velocities.resize(kJointCount);
      message.error.positions.resize(kJointCount);
      message.error.velocities.resize(kJointCount);
      message.output.effort.resize(kJointCount);
    }
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  clear_runtime_state();
  last_controller_time_ns_ = -1;
  return controller_interface::CallbackReturn::SUCCESS;
}

void JointImpedanceController::receive_stream_command(
    const lia_interfaces::msg::ArmCommand& message, const double velocity_limit) {
  const auto names = joint_names(parameters_.robot_type, parameters_.arm_prefix);
  if (!active_.load() || last_hold_request_.hold || message.control_id != last_hold_request_.id ||
      message.sequence == 0 || message.sequence <= received_sequence_ ||
      message.joint_names.size() != kJointCount ||
      !std::equal(names.begin(), names.end(), message.joint_names.begin())) return;
  const double age = (get_node()->now() - rclcpp::Time(message.header.stamp)).seconds();
  if (age < 0.0 || age > parameters_.command_timeout || !std::isfinite(velocity_limit) ||
      velocity_limit < 0.0 || velocity_limit > parameters_.goal_velocity_limit) return;
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions = message.positions;
  StreamCommand accepted;
  if (!parse_joint_command(point, steady_now_ns(), accepted.point)) return;
  if (velocity_limit > 0.0) {
    const Eigen::Map<const JointVector> goal(accepted.point.position.data());
    if (!goal_bounds_valid_ || (goal.array() < goal_lower_.array()).any() ||
        (goal.array() > goal_upper_.array()).any()) return;
  }
  accepted.velocity_limit = velocity_limit;
  accepted.control_id = message.control_id;
  accepted.sequence = message.sequence;
  received_sequence_ = message.sequence;
  stream_mailbox_.write_from_non_realtime(accepted);
}

controller_interface::InterfaceConfiguration
JointImpedanceController::command_interface_configuration() const {
  const auto names = effort_command_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  return {controller_interface::interface_configuration_type::INDIVIDUAL,
          std::vector<std::string>(names.begin(), names.end())};
}

controller_interface::InterfaceConfiguration
JointImpedanceController::state_interface_configuration() const {
  const auto joints = joint_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  const auto model = model_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  std::vector<std::string> names(joints.begin(), joints.end());
  names.insert(names.end(), model.begin(), model.end());
  return {controller_interface::interface_configuration_type::INDIVIDUAL, std::move(names)};
}

bool JointImpedanceController::interfaces_are_exact() const {
  const auto commands_expected =
      effort_command_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  const auto joints_expected =
      joint_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  const auto model_expected =
      model_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  std::vector<std::string> commands;
  std::vector<std::string> state;
  commands.reserve(command_interfaces_.size());
  state.reserve(state_interfaces_.size());
  for (const auto& interface : command_interfaces_) {
    commands.push_back(interface.get_name());
  }
  for (const auto& interface : state_interfaces_) {
    state.push_back(interface.get_name());
  }
  std::vector<std::string> expected_state(joints_expected.begin(), joints_expected.end());
  expected_state.insert(expected_state.end(), model_expected.begin(), model_expected.end());
  return exact_interface_order(commands, commands_expected) && state == expected_state;
}

bool JointImpedanceController::read_joint_state(
    JointVector& position, JointVector& velocity) const noexcept {
  if (state_interfaces_.size() < 2 * kJointCount) {
    return false;
  }
  for (std::size_t index = 0; index < kJointCount; ++index) {
    position[static_cast<Eigen::Index>(index)] = state_interfaces_[2 * index].get_value();
    velocity[static_cast<Eigen::Index>(index)] = state_interfaces_[2 * index + 1].get_value();
  }
  return finite(position) && finite(velocity);
}

controller_interface::CallbackReturn JointImpedanceController::on_activate(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  clear_runtime_state();
  last_controller_time_ns_ = -1;
  JointVector velocity;
  interfaces_valid_ = interfaces_are_exact();
  if (!interfaces_valid_ || !read_joint_state(hold_position_, velocity)) {
    return controller_interface::CallbackReturn::ERROR;
  }
  try {
    robot_model_->assign_loaned_state_interfaces(state_interfaces_);
  } catch (const std::exception&) {
    write_neutral();
    return controller_interface::CallbackReturn::ERROR;
  }
  applied_reference_ = ramp_from_ = ramp_to_ = hold_position_;
  active_.store(true);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type JointImpedanceController::update(
    const rclcpp::Time& time, const rclcpp::Duration& period) {
  JointVector position;
  JointVector velocity;
  const double seconds = period.seconds();
  const auto controller_time_ns = time.nanoseconds();
  if (!interfaces_valid_ || !valid_period(seconds, impedance_config_.max_update_period) ||
      (last_controller_time_ns_ >= 0 && controller_time_ns <= last_controller_time_ns_) ||
      !read_joint_state(position, velocity)) {
    diagnostics_.record(DiagnosticCode::kInvalidState);
    write_neutral();
    return controller_interface::return_type::ERROR;
  }
  last_controller_time_ns_ = controller_time_ns;

  const auto command = command_mailbox_.read_from_realtime();
  const auto timeout_ns = static_cast<std::int64_t>(parameters_.command_timeout * 1.0e9);
  const bool command_fresh = command.valid &&
      fresh(steady_now_ns(), command.receipt_steady_ns, timeout_ns);
  JointVector reference_position = hold_position_;
  if (parameters_.gello_mode) {
    if (command_fresh) {
      reference_position = Eigen::Map<const JointVector>(command.position.data());
      timeout_holding_ = false;
    } else if (!timeout_holding_) {
      hold_position_ = position;
      reference_position = hold_position_;
      timeout_holding_ = true;
    }
    const JointVector raw = gello_torque(reference_position, position, velocity,
        impedance_config_.stiffness, impedance_config_.damping, parameters_.k_alpha,
        filtered_velocity_);
    const JointVector limited = raw.cwiseMin(impedance_config_.effort_limit)
                                  .cwiseMax(-impedance_config_.effort_limit);
    const JointVector delta = impedance_config_.effort_rate_limit * seconds;
    previous_effort_ += (limited - previous_effort_).cwiseMin(delta).cwiseMax(-delta);
    if (!finite(previous_effort_)) {
      write_neutral();
      return controller_interface::return_type::ERROR;
    }
  } else if (!parameters_.streaming_mode && !command_fresh) {
    diagnostics_.record(DiagnosticCode::kStaleCommand);
    const JointVector maximum_delta = impedance_config_.effort_rate_limit * seconds;
    for (Eigen::Index index = 0; index < previous_effort_.size(); ++index) {
      const double magnitude = std::max(0.0, std::abs(previous_effort_[index]) -
                                                maximum_delta[index]);
      previous_effort_[index] = std::copysign(magnitude, previous_effort_[index]);
    }
  } else {
    reference_position = Eigen::Map<const JointVector>(command.position.data());
    const Eigen::Map<const JointVector> command_velocity(command.velocity.data());
    JointVector reference_velocity =
        command.has_velocity ? JointVector(command_velocity) : JointVector::Zero();
    JointVector interpolation_velocity = reference_velocity;
    if (parameters_.streaming_mode) {
      streaming_reference(position, steady_now_ns(), seconds, reference_position, interpolation_velocity);
      reference_velocity = goal_velocity_limit_ > 0.0 ? interpolation_velocity : JointVector::Zero();
    }
    JointVector coriolis = JointVector::Zero();
    if (impedance_config_.coriolis_scale > 0.0) {
      try {
        const auto values = robot_model_->getCoriolisForceVector();
        coriolis = Eigen::Map<const JointVector>(values.data());
      } catch (const std::exception&) {
        diagnostics_.record(DiagnosticCode::kSemanticFailure);
        write_neutral();
        return controller_interface::return_type::ERROR;
      }
    }
    JointVector effort;
    if (!compute_joint_impedance(reference_position, reference_velocity, position, velocity,
                                 coriolis, previous_effort_, seconds, impedance_config_, effort)) {
      diagnostics_.record(DiagnosticCode::kInvalidState);
      write_neutral();
      return controller_interface::return_type::ERROR;
    }
    previous_effort_ = effort;
    if (parameters_.streaming_mode) {
      publish_streaming_state(time, position, velocity, reference_position, interpolation_velocity, true);
    }
  }

  for (std::size_t index = 0; index < kJointCount; ++index) {
    command_interfaces_[index].set_value(previous_effort_[static_cast<Eigen::Index>(index)]);
  }
  if (state_publisher_ && controller_time_ns - last_publish_ns_ >= 20000000 &&
      state_publisher_->trylock()) {
    auto& message = state_publisher_->msg_;
    message.header.stamp = time;
    for (std::size_t index = 0; index < kJointCount; ++index) {
      message.reference.positions[index] = reference_position[index];
      message.feedback.positions[index] = position[index];
      message.feedback.velocities[index] = velocity[index];
      message.error.positions[index] = reference_position[index] - position[index];
      message.error.velocities[index] = -velocity[index];
      message.output.effort[index] = previous_effort_[index];
    }
    state_publisher_->unlockAndPublish();
    last_publish_ns_ = controller_time_ns;
  }
  return controller_interface::return_type::OK;
}

bool JointImpedanceController::streaming_reference(
    const JointVector& position, const std::int64_t now, const double period,
    JointVector& reference, JointVector& velocity) noexcept {
  const auto request = hold_mailbox_.read_from_realtime();
  if (request.id > control_id_) {
    control_id_ = request.id;
    sequence_ = 0;
    holding_ = request.hold;
    awaiting_command_ = !holding_;
    enabled_at_ = now;
    last_receipt_ = 0;
    hold_position_ = applied_reference_ = ramp_from_ = ramp_to_ = position;
    goal_velocity_limit_ = 0.0;
    goal_reference_.reset(position);
  }
  const auto command = stream_mailbox_.read_from_realtime();
  const auto timeout = static_cast<std::int64_t>(parameters_.command_timeout * 1e9);
  if (!holding_) {
    if (command.control_id == control_id_ && command.sequence > sequence_ &&
        fresh(now, command.point.receipt_steady_ns, timeout)) {
      ramp_from_ = applied_reference_;
      ramp_to_ = Eigen::Map<const JointVector>(command.point.position.data());
      if (command.velocity_limit > 0.0 && goal_velocity_limit_ == 0.0) {
        goal_reference_.reset(applied_reference_);
      }
      goal_velocity_limit_ = command.velocity_limit;
      ramp_duration_ = last_receipt_ > 0
          ? std::clamp((command.point.receipt_steady_ns - last_receipt_) / 1e9,
                       parameters_.interpolation_min_s, parameters_.interpolation_max_s)
          : parameters_.interpolation_max_s;
      last_receipt_ = command.point.receipt_steady_ns;
      ramp_start_ = now;
      sequence_ = command.sequence;
      awaiting_command_ = false;
    }
    if ((!awaiting_command_ && !fresh(now, last_receipt_, timeout)) ||
        (awaiting_command_ && now - enabled_at_ > timeout)) {
      holding_ = true;
      hold_position_ = position;
      diagnostics_.record(DiagnosticCode::kStaleCommand);
    }
  }
  velocity.setZero();
  if (holding_ || awaiting_command_) {
    reference = hold_position_;
    goal_velocity_limit_ = 0.0;
  } else if (goal_velocity_limit_ > 0.0) {
    if (!goal_reference_.step(ramp_to_, period, goal_velocity_limit_, parameters_.goal_acceleration_limit,
                             parameters_.goal_jerk_limit, goal_lower_, goal_upper_, reference, velocity) ||
        (reference - position).cwiseAbs().maxCoeff() > parameters_.goal_tracking_error) {
      holding_ = true;
      hold_position_ = reference = position;
      velocity.setZero();
      goal_velocity_limit_ = 0.0;
      diagnostics_.record(DiagnosticCode::kRejectedCommand);
    }
  } else {
    const double alpha = std::clamp((now - ramp_start_) / (1e9 * ramp_duration_), 0.0, 1.0);
    reference = ramp_from_ + alpha * (ramp_to_ - ramp_from_);
    if (alpha < 1.0) velocity = (ramp_to_ - ramp_from_) / ramp_duration_;
  }
  applied_reference_ = reference;
  return true;
}

void JointImpedanceController::publish_streaming_state(
    const rclcpp::Time& time, const JointVector& position, const JointVector& velocity,
    const JointVector& reference, const JointVector& reference_velocity, const bool valid) {
  if (!realtime_state_ || time.nanoseconds() - last_state_publish_ < 1e9 / parameters_.state_publish_rate ||
      !realtime_state_->trylock()) return;
  last_state_publish_ = time.nanoseconds();
  auto& message = realtime_state_->msg_;
  message.header.stamp = time;
  message.control_id = control_id_;
  message.command_sequence = sequence_;
  message.holding = holding_;
  message.valid = valid;
  for (std::size_t i = 0; i < kJointCount; ++i) {
    const auto j = static_cast<Eigen::Index>(i);
    message.reference_position[i] = reference[j];
    message.reference_velocity[i] = reference_velocity[j];
    message.position[i] = position[j];
    message.velocity[i] = velocity[j];
    message.effort[i] = previous_effort_[j];
  }
  realtime_state_->unlockAndPublish();
}

void JointImpedanceController::write_neutral() noexcept {
  active_.store(false);
  previous_effort_.setZero();
  filtered_velocity_.setZero();
  timeout_holding_ = true;
  last_publish_ns_ = 0;
  for (auto& interface : command_interfaces_) {
    interface.set_value(0.0);
  }
}

void JointImpedanceController::clear_runtime_state() noexcept {
  command_mailbox_.clear_from_non_realtime();
  active_.store(false);
  stream_mailbox_.clear_from_non_realtime();
  hold_mailbox_.clear_from_non_realtime();
  last_hold_request_ = {};
  received_sequence_ = 0;
  control_id_ = sequence_ = 0;
  holding_ = true;
  awaiting_command_ = false;
  goal_velocity_limit_ = 0.0;
  goal_reference_.reset(JointVector::Zero());
  enabled_at_ = last_receipt_ = ramp_start_ = last_state_publish_ = 0;
  hold_position_.setZero();
  previous_effort_.setZero();
}

controller_interface::CallbackReturn JointImpedanceController::on_deactivate(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  command_mailbox_.clear_from_non_realtime();
  interfaces_valid_ = false;
  last_controller_time_ns_ = -1;
  if (robot_model_) {
    robot_model_->release_interfaces();
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn JointImpedanceController::on_cleanup(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  command_mailbox_.clear_from_non_realtime();
  interfaces_valid_ = false;
  last_controller_time_ns_ = -1;
  command_subscription_.reset();
  stream_subscription_.reset();
  goal_subscription_.reset();
  hold_service_.reset();
  realtime_state_.reset();
  stream_state_publisher_.reset();
  state_publisher_.reset();
  robot_model_.reset();
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn JointImpedanceController::on_error(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  command_mailbox_.clear_from_non_realtime();
  interfaces_valid_ = false;
  last_controller_time_ns_ = -1;
  if (robot_model_) {
    robot_model_->release_interfaces();
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

std::int64_t JointImpedanceController::steady_now_ns() const noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace lia_franka_controllers

PLUGINLIB_EXPORT_CLASS(lia_franka_controllers::JointImpedanceController,
                       controller_interface::ControllerInterface)
