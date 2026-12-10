#ifndef LIA_FRANKA_CONTROLLERS__JOINT_TRAJECTORY_CARTESIAN_ADMITTANCE_CONTROLLER_HPP_
#define LIA_FRANKA_CONTROLLERS__JOINT_TRAJECTORY_CARTESIAN_ADMITTANCE_CONTROLLER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <joint_trajectory_controller/joint_trajectory_controller.hpp>
#include <rclcpp/subscription.hpp>

#include "lia_franka_controllers/control_math.hpp"
#include "lia_franka_controllers/joint_trajectory_cartesian_admittance_parameters.hpp"
#include "lia_franka_controllers/model_access.hpp"
#include "lia_franka_controllers/realtime.hpp"
#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

class LIA_FRANKA_CONTROLLERS_PUBLIC JointTrajectoryCartesianAdmittanceController
    : public joint_trajectory_controller::JointTrajectoryController {
 public:
  JointTrajectoryCartesianAdmittanceController();
  explicit JointTrajectoryCartesianAdmittanceController(
      std::unique_ptr<FrankaModelAccess> model_access);

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(
      const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_activate(
      const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_deactivate(
      const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_cleanup(
      const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_error(
      const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(
      const rclcpp::Time& time, const rclcpp::Duration& period) override;

 private:
  // ROS Humble JTC orders command-interface buckets as position, velocity,
  // acceleration, effort. This protected-layout seam is pinned and tested.
  static constexpr std::size_t kUpstreamEffortInterfaceIndex = 3;

  bool load_extension_parameters();
  bool derive_franka_resources();
  bool bind_extension_interfaces();
  bool read_wrench(CartesianVector& wrench) const noexcept;
  bool copy_joint_state(
      const trajectory_msgs::msg::JointTrajectoryPoint& point,
      JointVector& position,
      JointVector& velocity) const noexcept;
  void reset_admittance() noexcept;
  void write_neutral() noexcept;
  controller_interface::return_type fatal(DiagnosticCode code) noexcept;

  std::shared_ptr<joint_trajectory_cartesian_admittance_controller::ParamListener>
      extension_parameter_listener_;
  joint_trajectory_cartesian_admittance_controller::Params extension_parameters_;
  JointImpedanceConfig impedance_config_;
  AdmittanceConfig admittance_config_;
  JointVector joint_correction_limit_{JointVector::Zero()};
  JointVector joint_correction_rate_limit_{JointVector::Zero()};
  std::unique_ptr<FrankaModelAccess> model_access_;
  bool injected_model_access_{false};

  std::string robot_resource_name_;
  std::vector<std::string> wrench_interface_names_;
  std::vector<std::reference_wrapper<hardware_interface::LoanedStateInterface>>
      wrench_interfaces_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_subscription_;
  RealtimeMailbox<WrenchCommand> wrench_commands_;
  AdmittanceState admittance_state_;
  JointVector previous_effort_{JointVector::Zero()};
  std::int64_t last_controller_time_ns_{-1};
  bool was_holding_{true};
  RealtimeDiagnostics diagnostics_;
};

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__JOINT_TRAJECTORY_CARTESIAN_ADMITTANCE_CONTROLLER_HPP_
