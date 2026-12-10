// Software-only diagonal-inertia, gravity-compensated plant. No contact model.
#include "lia_franka_controllers/teaching_simulation_system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <kdl_parser/kdl_parser.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <urdf_parser/urdf_parser.h>

namespace lia_franka_controllers {
namespace {
bool enabled(const char* key) {
  const auto* value = std::getenv(key);
  return value != nullptr && std::string(value) == "1";
}
}  // namespace

hardware_interface::CallbackReturn TeachingSimulationSystem::on_init(
    const hardware_interface::HardwareInfo& info) {
  using Return = hardware_interface::CallbackReturn;
  if (!enabled("LIA_TEACHING_SIMULATION") || !enabled("ROS_LOCALHOST_ONLY") ||
      hardware_interface::SystemInterface::on_init(info) != Return::SUCCESS || info.joints.size() != 7) {
    return Return::ERROR;
  }
  try {
    const auto& parameters = info.hardware_parameters;
    const auto prefix = parameters.at("arm_prefix");
    if (prefix != "left" && prefix != "right") return Return::ERROR;
    wrench_frame_ = parameters.at("wrench_frame");
    sensor_ = prefix + "_fr3v2_tcp";
    if (info.sensors.size() != 1 || info.sensors[0].name != sensor_) return Return::ERROR;
    const std::array<std::string, 6> sensor_names{"force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"};
    if (info.sensors[0].state_interfaces.size() != sensor_names.size()) return Return::ERROR;
    for (std::size_t i = 0; i < sensor_names.size(); ++i) {
      if (info.sensors[0].state_interfaces[i].name != sensor_names[i]) return Return::ERROR;
    }
    inertia_ = std::stod(parameters.at("joint_inertia"));
    damping_ = std::stod(parameters.at("joint_damping"));
    if (!std::isfinite(inertia_) || inertia_ < .01 || inertia_ > 100 ||
        !std::isfinite(damping_) || damping_ <= 0 || damping_ > 100) return Return::ERROR;
    const auto model = urdf::parseURDF(info.original_xml);
    KDL::Tree tree;
    if (!model || !kdl_parser::treeFromUrdfModel(*model, tree) ||
        !tree.getChain(parameters.at("base_frame"), wrench_frame_, chain_) || chain_.getNrOfJoints() != 7) {
      return Return::ERROR;
    }
    std::vector<std::string> chain_names;
    for (const auto& segment : chain_.segments) {
      if (segment.getJoint().getType() != KDL::Joint::None) chain_names.push_back(segment.getJoint().getName());
    }
    for (std::size_t index = 0; index < 7; ++index) {
      const auto& joint = info.joints[index];
      if (joint.name != chain_names[index] || joint.command_interfaces.size() != 1 ||
          joint.command_interfaces[0].name != "effort") return Return::ERROR;
      const auto configured = model->getJoint(joint.name);
      if (!configured || !configured->limits) return Return::ERROR;
      lower_[index] = configured->limits->lower;
      upper_[index] = configured->limits->upper;
      if (!std::isfinite(lower_[index]) || !std::isfinite(upper_[index]) || lower_[index] >= upper_[index] ||
          joint.state_interfaces.size() != 3 || joint.state_interfaces[1].name != "velocity" ||
          joint.state_interfaces[2].name != "effort") return Return::ERROR;
      const auto position = std::find_if(joint.state_interfaces.begin(), joint.state_interfaces.end(),
                                        [](const auto& value) { return value.name == "position"; });
      if (position == joint.state_interfaces.end()) return Return::ERROR;
      q_[index] = std::stod(position->initial_value);
      if (!std::isfinite(q_[index]) || q_[index] < lower_[index] || q_[index] > upper_[index]) return Return::ERROR;
    }
    jacobian_solver_ = std::make_unique<KDL::ChainJntToJacSolver>(chain_);
    fk_ = std::make_unique<KDL::ChainFkSolverPos_recursive>(chain_);
    node_ = std::make_shared<rclcpp::Node>("lia_teaching_simulation_" + prefix);
    subscription_ = node_->create_subscription<geometry_msgs::msg::WrenchStamped>(
        "/lia/simulation/" + prefix + "/applied_wrench", 1,
        [this](const geometry_msgs::msg::WrenchStamped& message) {
          const auto& force = message.wrench.force;
          const auto& torque = message.wrench.torque;
          const std::array<double, 6> values{force.x, force.y, force.z, torque.x, torque.y, torque.z};
          const int64_t timestamp = static_cast<int64_t>(message.header.stamp.sec) * 1000000000LL + message.header.stamp.nanosec;
          const int64_t age = node_->now().nanoseconds() - timestamp;
          if (!active_ || message.header.frame_id != wrench_frame_ || age < 0 || age > 200000000LL || timestamp <= force_stamp_ ||
              !std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value) && std::abs(value) <= 20.0; })) return;
          wrench_ = values;
          force_stamp_ = timestamp;
        });
  } catch (const std::exception&) {
    return Return::ERROR;
  }
  return Return::SUCCESS;
}

hardware_interface::CallbackReturn TeachingSimulationSystem::on_activate(const rclcpp_lifecycle::State&) {
  effort_.fill(0.0); applied_.fill(0.0); dq_.fill(0.0); wrench_.fill(0.0);
  force_stamp_ = -1;
  active_ = true;
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn TeachingSimulationSystem::on_deactivate(const rclcpp_lifecycle::State&) {
  active_ = false;
  applied_.fill(0.0); wrench_.fill(0.0);
  return hardware_interface::CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::CommandInterface> TeachingSimulationSystem::export_command_interfaces() {
  std::vector<hardware_interface::CommandInterface> values;
  for (std::size_t i = 0; i < 7; ++i) values.emplace_back(info_.joints[i].name, "effort", &effort_[i]);
  return values;
}

std::vector<hardware_interface::StateInterface> TeachingSimulationSystem::export_state_interfaces() {
  std::vector<hardware_interface::StateInterface> values;
  for (std::size_t i = 0; i < 7; ++i) {
    values.emplace_back(info_.joints[i].name, "position", &q_[i]);
    values.emplace_back(info_.joints[i].name, "velocity", &dq_[i]);
    values.emplace_back(info_.joints[i].name, "effort", &applied_[i]);
  }
  const std::array<std::string, 6> names{"force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"};
  for (std::size_t i = 0; i < 6; ++i) values.emplace_back(sensor_, names[i], &wrench_[i]);
  return values;
}

hardware_interface::return_type TeachingSimulationSystem::write(const rclcpp::Time&, const rclcpp::Duration&) {
  if (!std::all_of(effort_.begin(), effort_.end(), [](double v) { return std::isfinite(v); })) {
    applied_.fill(0.0);
    return hardware_interface::return_type::ERROR;
  }
  if (active_) {
    for (std::size_t i = 0; i < 7; ++i) applied_[i] = std::clamp(effort_[i], -40.0, 40.0);
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type TeachingSimulationSystem::read(const rclcpp::Time& time, const rclcpp::Duration& period) {
  if (!active_) return hardware_interface::return_type::OK;
  const double dt = period.seconds();
  if (!std::isfinite(dt) || dt <= 0 || dt > 0.1) return hardware_interface::return_type::ERROR;
  // This is a software integration plant, not a realtime hardware driver.
  rclcpp::spin_some(node_);
  if (force_stamp_ < 0 || time.nanoseconds() - force_stamp_ > 200000000LL || time.nanoseconds() < force_stamp_) wrench_.fill(0.0);
  for (std::size_t i = 0; i < 7; ++i) positions_(i) = q_[i];
  KDL::Frame pose;
  if (jacobian_solver_->JntToJac(positions_, jacobian_) < 0 || fk_->JntToCart(positions_, pose) < 0) return hardware_interface::return_type::ERROR;
  // Jacobian uses base-frame axes at the TCP; rotate the applied TCP wrench.
  const auto force = pose.M * KDL::Vector(wrench_[0], wrench_[1], wrench_[2]);
  const auto torque = pose.M * KDL::Vector(wrench_[3], wrench_[4], wrench_[5]);
  Eigen::Matrix<double, 6, 1> external;
  external << force.x(), force.y(), force.z(), torque.x(), torque.y(), torque.z();
  const Eigen::Matrix<double, 7, 1> joint_force = jacobian_.data.transpose() * external;
  const double maximum_step = std::min(0.001, .5 * inertia_ / damping_);
  const auto steps = static_cast<int>(std::ceil(dt / maximum_step));
  const double step = dt / steps;
  for (int substep = 0; substep < steps; ++substep) {
    for (std::size_t i = 0; i < 7; ++i) {
      dq_[i] += step * (applied_[i] + joint_force(i) - damping_ * dq_[i]) / inertia_;
      q_[i] += step * dq_[i];
      if (q_[i] < lower_[i] || q_[i] > upper_[i]) {
        q_[i] = std::clamp(q_[i], lower_[i], upper_[i]);
        dq_[i] = 0;
      }
    }
  }
  return hardware_interface::return_type::OK;
}

}  // namespace lia_franka_controllers

PLUGINLIB_EXPORT_CLASS(lia_franka_controllers::TeachingSimulationSystem, hardware_interface::SystemInterface)
