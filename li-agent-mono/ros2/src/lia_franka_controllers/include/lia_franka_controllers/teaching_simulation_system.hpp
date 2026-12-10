// Software-only effort plant for integration testing; never connects to hardware.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <hardware_interface/system_interface.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <rclcpp/rclcpp.hpp>

namespace lia_franka_controllers {

class TeachingSimulationSystem : public hardware_interface::SystemInterface {
 public:
  hardware_interface::CallbackReturn on_init(const hardware_interface::HardwareInfo& info) override;
  hardware_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State&) override;
  hardware_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override;
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;
  hardware_interface::return_type read(const rclcpp::Time&, const rclcpp::Duration&) override;
  hardware_interface::return_type write(const rclcpp::Time&, const rclcpp::Duration&) override;

 private:
  std::array<double, 7> q_{}, dq_{}, effort_{}, applied_{}, lower_{}, upper_{};
  std::array<double, 6> wrench_{};
  KDL::Chain chain_;
  KDL::JntArray positions_{7};
  KDL::Jacobian jacobian_{7};
  std::unique_ptr<KDL::ChainJntToJacSolver> jacobian_solver_;
  std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr subscription_;
  std::string wrench_frame_, sensor_;
  int64_t force_stamp_{-1};
  double inertia_{1.0}, damping_{4.0};
  bool active_{false};
};

}  // namespace lia_franka_controllers
