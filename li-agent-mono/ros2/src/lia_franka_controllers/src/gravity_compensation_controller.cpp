// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/gravity_compensation_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "franka_interface_layout.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace lia_franka_controllers {

controller_interface::CallbackReturn GravityCompensationController::on_init() {
  try {
    parameter_listener_ =
        std::make_shared<gravity_compensation_controller::ParamListener>(get_node());
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn GravityCompensationController::on_configure(
    const rclcpp_lifecycle::State&) {
  try {
    parameters_ = parameter_listener_->get_params();
    if (!valid_robot_identity(parameters_.robot_type, parameters_.arm_prefix) ||
        parameters_.wrench_frame.empty() || !std::isfinite(parameters_.max_update_period) ||
        parameters_.max_update_period <= 0.0 || parameters_.diagnostic_publish_rate <= 0) {
      return controller_interface::CallbackReturn::ERROR;
    }
    wrench_publisher_ = get_node()->create_publisher<geometry_msgs::msg::WrenchStamped>(
        "~/wrench", rclcpp::SystemDefaultsQoS());
    const auto assign = [](const std::vector<double>& values, JointVector& target) {
      if (values.size() != kJointCount) {
        return false;
      }
      target = Eigen::Map<const JointVector>(values.data());
      return true;
    };
    hold_config_.max_update_period = parameters_.max_update_period;
    if (!assign(parameters_.hold_k_gains, hold_config_.stiffness) ||
        !assign(parameters_.hold_d_gains, hold_config_.damping) ||
        !assign(parameters_.hold_effort_limits, hold_config_.effort_limit) ||
        !assign(parameters_.hold_effort_rate_limits, hold_config_.effort_rate_limit) ||
        !valid(hold_config_) || !(hold_config_.stiffness.array() > 0.0).all() ||
        !(hold_config_.damping.array() > 0.0).all()) {
      return controller_interface::CallbackReturn::ERROR;
    }
    state_publisher_ = get_node()->create_publisher<lia_interfaces::msg::TeachingState>(
        "~/teaching_state", rclcpp::SystemDefaultsQoS());
    realtime_state_ = std::make_unique<realtime_tools::RealtimePublisher<lia_interfaces::msg::TeachingState>>(
        state_publisher_);
    const auto joints = joint_names(parameters_.robot_type, parameters_.arm_prefix);
    realtime_state_->msg_.joint_names.assign(joints.begin(), joints.end());
    realtime_state_->msg_.q.resize(kJointCount);
    realtime_state_->msg_.dq.resize(kJointCount);
    realtime_state_->msg_.hold_q.reserve(kJointCount);
    hold_service_ = get_node()->create_service<lia_interfaces::srv::SetTeachingMode>(
        "~/set_teaching_mode", [this](
            const std::shared_ptr<lia_interfaces::srv::SetTeachingMode::Request> request,
            std::shared_ptr<lia_interfaces::srv::SetTeachingMode::Response> response) {
          const std::lock_guard<std::mutex> lock(request_mutex_);
          if (!active_.load(std::memory_order_acquire) || request->request_id == 0 ||
              request->request_id < last_request_.id ||
              (request->request_id == last_request_.id && request->hold != last_request_.hold) ||
              (parameters_.start_in_hold && !request->hold)) {
            response->accepted = false;
            response->message = "Inactive controller, stale/conflicting request, or hold-only controller";
            return;
          }
          if (request->request_id > last_request_.id) {
            last_request_ = HoldRequest{request->request_id, request->hold};
            hold_request_.write_from_non_realtime(last_request_);
          }
          response->accepted = true;
          response->message = "Queued; require matching valid realtime TeachingState before switching";
        });
    const auto period = std::chrono::nanoseconds(
        1000000000LL / parameters_.diagnostic_publish_rate);
    wrench_timer_ = get_node()->create_wall_timer(
        period, std::bind(&GravityCompensationController::publish_wrench_diagnostic, this));
  } catch (const std::exception&) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
GravityCompensationController::command_interface_configuration() const {
  const auto names = effort_command_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  return {controller_interface::interface_configuration_type::INDIVIDUAL,
          std::vector<std::string>(names.begin(), names.end())};
}

controller_interface::InterfaceConfiguration
GravityCompensationController::state_interface_configuration() const {
  const auto names = wrench_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  const auto joints = joint_state_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  std::vector<std::string> interfaces(names.begin(), names.end());
  interfaces.insert(interfaces.end(), joints.begin(), joints.end());
  return {controller_interface::interface_configuration_type::INDIVIDUAL,
          interfaces};
}

bool GravityCompensationController::interfaces_are_exact() const {
  const auto expected_commands =
      effort_command_interface_names(parameters_.robot_type, parameters_.arm_prefix);
  const auto expected_state = state_interface_configuration().names;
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
  return exact_interface_order(commands, expected_commands) &&
         state == expected_state;
}

bool GravityCompensationController::read_joints(JointVector& q, JointVector& dq) const noexcept {
  if (state_interfaces_.size() != kCartesianDimension + 2 * kJointCount) {
    return false;
  }
  for (std::size_t index = 0; index < kJointCount; ++index) {
    q[static_cast<Eigen::Index>(index)] = state_interfaces_[kCartesianDimension + 2 * index].get_value();
    dq[static_cast<Eigen::Index>(index)] = state_interfaces_[kCartesianDimension + 2 * index + 1].get_value();
  }
  return finite(q) && finite(dq);
}

void GravityCompensationController::reset_hold() {
  active_.store(false, std::memory_order_release);
  const std::lock_guard<std::mutex> lock(request_mutex_);
  hold_request_.clear_from_non_realtime();
  last_request_ = HoldRequest{};
  applied_request_id_ = 0;
  holding_ = parameters_.start_in_hold;
  hold_q_.setZero();
  previous_effort_.setZero();
}

controller_interface::CallbackReturn GravityCompensationController::on_activate(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  reset_hold();
  last_controller_time_ns_ = -1;
  interfaces_valid_ = interfaces_are_exact();
  if (!interfaces_valid_) {
    return controller_interface::CallbackReturn::ERROR;
  }
  JointVector velocity;
  if (!read_joints(hold_q_, velocity)) {
    return controller_interface::CallbackReturn::ERROR;
  }
  for (std::size_t index = 0; index < last_wrench_.size(); ++index) {
    last_wrench_[index] = state_interfaces_[index].get_value();
    if (!std::isfinite(last_wrench_[index])) {
      write_neutral();
      return controller_interface::CallbackReturn::ERROR;
    }
    wrench_snapshot_[index].store(last_wrench_[index], std::memory_order_relaxed);
  }
  wrench_snapshot_valid_.store(false, std::memory_order_release);
  active_.store(true, std::memory_order_release);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type GravityCompensationController::update(
    const rclcpp::Time& time, const rclcpp::Duration& period) {
  const auto controller_time_ns = time.nanoseconds();
  JointVector q;
  JointVector dq;
  if (!std::isfinite(period.seconds()) || period.seconds() <= 0.0 ||
      period.seconds() > parameters_.max_update_period || !interfaces_valid_ ||
      (last_controller_time_ns_ >= 0 && controller_time_ns <= last_controller_time_ns_) ||
      !read_joints(q, dq)) {
    active_.store(false, std::memory_order_release);
    wrench_snapshot_valid_.store(false, std::memory_order_release);
    write_neutral();
    return controller_interface::return_type::ERROR;
  }
  last_controller_time_ns_ = controller_time_ns;
  wrench_sequence_.fetch_add(1, std::memory_order_acq_rel);
  for (std::size_t index = 0; index < last_wrench_.size(); ++index) {
    last_wrench_[index] = state_interfaces_[index].get_value();
    if (!std::isfinite(last_wrench_[index])) {
      wrench_snapshot_valid_.store(false, std::memory_order_release);
      active_.store(false, std::memory_order_release);
      wrench_sequence_.fetch_add(1, std::memory_order_release);
      write_neutral();
      return controller_interface::return_type::ERROR;
    }
    wrench_snapshot_[index].store(last_wrench_[index], std::memory_order_relaxed);
  }
  wrench_stamp_ns_.store(controller_time_ns, std::memory_order_relaxed);
  wrench_sequence_.fetch_add(1, std::memory_order_release);
  wrench_snapshot_valid_.store(true, std::memory_order_release);
  const auto request = hold_request_.read_from_realtime();
  if (request.id > applied_request_id_) {
    if (request.hold && !holding_) {
      hold_q_ = q;
    }
    holding_ = request.hold;
    applied_request_id_ = request.id;
  }
  if (holding_) {
    JointVector effort;
    if (!compute_joint_impedance(hold_q_, JointVector::Zero(), q, dq,
                                  JointVector::Zero(), previous_effort_, period.seconds(),
                                  hold_config_, effort)) {
      active_.store(false, std::memory_order_release);
      write_neutral();
      publish_teaching_state(time, q, dq, false);
      return controller_interface::return_type::ERROR;
    }
    previous_effort_ = effort;
    for (std::size_t index = 0; index < kJointCount; ++index) {
      command_interfaces_[index].set_value(effort[static_cast<Eigen::Index>(index)]);
    }
  } else {
    previous_effort_.setZero();
    write_neutral();
  }
  publish_teaching_state(time, q, dq, true);
  return controller_interface::return_type::OK;
}

void GravityCompensationController::publish_teaching_state(
    const rclcpp::Time& time, const JointVector& q, const JointVector& dq, const bool valid) {
  if (!realtime_state_ || !realtime_state_->trylock()) {
    return;
  }
  auto& message = realtime_state_->msg_;
  message.header.stamp = time;
  message.request_id = applied_request_id_;
  message.holding = holding_;
  message.valid = valid;
  message.hold_q.resize(holding_ ? kJointCount : 0);
  for (std::size_t index = 0; index < kJointCount; ++index) {
    message.q[index] = q[static_cast<Eigen::Index>(index)];
    message.dq[index] = dq[static_cast<Eigen::Index>(index)];
    if (holding_) {
      message.hold_q[index] = hold_q_[static_cast<Eigen::Index>(index)];
    }
  }
  realtime_state_->unlockAndPublish();
}

void GravityCompensationController::write_neutral() noexcept {
  for (auto& interface : command_interfaces_) {
    interface.set_value(0.0);
  }
}

void GravityCompensationController::publish_wrench_diagnostic() {
  if (!wrench_snapshot_valid_.load(std::memory_order_acquire) || !wrench_publisher_) {
    return;
  }
  const auto sequence = wrench_sequence_.load(std::memory_order_acquire);
  if (sequence % 2 != 0) {
    return;
  }
  geometry_msgs::msg::WrenchStamped message;
  message.header.stamp = rclcpp::Time(wrench_stamp_ns_.load(std::memory_order_relaxed));
  message.header.frame_id = parameters_.wrench_frame;
  message.wrench.force.x = wrench_snapshot_[0].load(std::memory_order_relaxed);
  message.wrench.force.y = wrench_snapshot_[1].load(std::memory_order_relaxed);
  message.wrench.force.z = wrench_snapshot_[2].load(std::memory_order_relaxed);
  message.wrench.torque.x = wrench_snapshot_[3].load(std::memory_order_relaxed);
  message.wrench.torque.y = wrench_snapshot_[4].load(std::memory_order_relaxed);
  message.wrench.torque.z = wrench_snapshot_[5].load(std::memory_order_relaxed);
  if (sequence != wrench_sequence_.load(std::memory_order_acquire) ||
      !wrench_snapshot_valid_.load(std::memory_order_acquire)) {
    return;
  }
  wrench_publisher_->publish(message);
}

controller_interface::CallbackReturn GravityCompensationController::on_deactivate(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  reset_hold();
  last_wrench_.fill(0.0);
  wrench_snapshot_valid_.store(false, std::memory_order_release);
  last_controller_time_ns_ = -1;
  interfaces_valid_ = false;
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn GravityCompensationController::on_cleanup(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  reset_hold();
  last_wrench_.fill(0.0);
  wrench_snapshot_valid_.store(false, std::memory_order_release);
  last_controller_time_ns_ = -1;
  interfaces_valid_ = false;
  wrench_timer_.reset();
  wrench_publisher_.reset();
  hold_service_.reset();
  realtime_state_.reset();
  state_publisher_.reset();
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn GravityCompensationController::on_error(
    const rclcpp_lifecycle::State&) {
  write_neutral();
  reset_hold();
  last_wrench_.fill(0.0);
  wrench_snapshot_valid_.store(false, std::memory_order_release);
  last_controller_time_ns_ = -1;
  interfaces_valid_ = false;
  return controller_interface::CallbackReturn::SUCCESS;
}

std::array<double, kCartesianDimension>
GravityCompensationController::last_wrench_for_test() const noexcept {
  return last_wrench_;
}

}  // namespace lia_franka_controllers

PLUGINLIB_EXPORT_CLASS(lia_franka_controllers::GravityCompensationController,
                       controller_interface::ControllerInterface)
