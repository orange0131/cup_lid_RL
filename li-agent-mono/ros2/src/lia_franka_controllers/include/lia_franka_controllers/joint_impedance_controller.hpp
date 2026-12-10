#ifndef LIA_FRANKA_CONTROLLERS__JOINT_IMPEDANCE_CONTROLLER_HPP_
#define LIA_FRANKA_CONTROLLERS__JOINT_IMPEDANCE_CONTROLLER_HPP_

#include <atomic>
#include <cstdint>
#include <lia_interfaces/msg/arm_command.hpp>
#include <lia_interfaces/msg/arm_goal.hpp>
#include <lia_interfaces/msg/arm_control_state.hpp>
#include <lia_interfaces/srv/set_arm_hold.hpp>
#include <memory>
#include <string>

#include <controller_interface/controller_interface.hpp>
#include <control_msgs/msg/joint_trajectory_controller_state.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <franka_semantic_components/franka_robot_model.hpp>
#include <rclcpp/subscription.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "lia_franka_controllers/control_math.hpp"
#include "lia_franka_controllers/joint_goal_reference.hpp"
#include "lia_franka_controllers/joint_impedance_parameters.hpp"
#include "lia_franka_controllers/realtime.hpp"
#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

class LIA_FRANKA_CONTROLLERS_PUBLIC JointImpedanceController
    : public controller_interface::ControllerInterface {
 public:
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
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(
      const rclcpp::Time& time, const rclcpp::Duration& period) override;

 protected:
  virtual std::int64_t steady_now_ns() const noexcept;

 private:
  bool read_joint_state(JointVector& position, JointVector& velocity) const noexcept;
  bool interfaces_are_exact() const;
  void write_neutral() noexcept;
  void clear_runtime_state() noexcept;
  void receive_stream_command(const lia_interfaces::msg::ArmCommand& message, double velocity_limit);

  bool streaming_reference(const JointVector& position, std::int64_t now, double period, JointVector& reference,
                           JointVector& velocity) noexcept;
  void publish_streaming_state(const rclcpp::Time& time, const JointVector& position,
                               const JointVector& velocity, const JointVector& reference,
                               const JointVector& reference_velocity, bool valid);

  struct StreamCommand {
    JointCommand point{};
    std::uint64_t control_id{0};
    std::uint64_t sequence{0};
    double velocity_limit{0.0};
  };
  struct HoldRequest {
    std::uint64_t id{0};
    bool hold{true};
  };
  RealtimeMailbox<StreamCommand> stream_mailbox_;
  RealtimeMailbox<HoldRequest> hold_mailbox_;
  HoldRequest last_hold_request_{};
  std::uint64_t received_sequence_{0};
  std::atomic<bool> active_{false};
  std::uint64_t control_id_{0}, sequence_{0};
  bool holding_{true}, awaiting_command_{false};
  std::int64_t enabled_at_{0}, last_receipt_{0}, ramp_start_{0}, last_state_publish_{0};
  double ramp_duration_{0.01};
  double goal_velocity_limit_{0.0};
  bool goal_bounds_valid_{false};
  JointVector goal_lower_{JointVector::Zero()}, goal_upper_{JointVector::Zero()};
  JointGoalReference goal_reference_;
  JointVector applied_reference_{JointVector::Zero()}, ramp_from_{JointVector::Zero()},
      ramp_to_{JointVector::Zero()};
  rclcpp::Subscription<lia_interfaces::msg::ArmCommand>::SharedPtr stream_subscription_;
  rclcpp::Subscription<lia_interfaces::msg::ArmGoal>::SharedPtr goal_subscription_;
  rclcpp::Service<lia_interfaces::srv::SetArmHold>::SharedPtr hold_service_;
  rclcpp::Publisher<lia_interfaces::msg::ArmControlState>::SharedPtr stream_state_publisher_;
  std::unique_ptr<realtime_tools::RealtimePublisher<lia_interfaces::msg::ArmControlState>> realtime_state_;

  std::shared_ptr<joint_impedance_controller::ParamListener> parameter_listener_;
  joint_impedance_controller::Params parameters_;
  JointImpedanceConfig impedance_config_;
  std::unique_ptr<franka_semantic_components::FrankaRobotModel> robot_model_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectoryPoint>::SharedPtr command_subscription_;
  RealtimeMailbox<JointCommand> command_mailbox_;
  RealtimeDiagnostics diagnostics_;
  JointVector hold_position_{JointVector::Zero()};
  JointVector previous_effort_{JointVector::Zero()};
  JointVector filtered_velocity_{JointVector::Zero()};
  bool timeout_holding_{true};
  using State = control_msgs::msg::JointTrajectoryControllerState;
  std::shared_ptr<realtime_tools::RealtimePublisher<State>> state_publisher_;
  std::int64_t last_publish_ns_{0};
  std::int64_t last_controller_time_ns_{-1};
  bool interfaces_valid_{false};
};

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__JOINT_IMPEDANCE_CONTROLLER_HPP_
