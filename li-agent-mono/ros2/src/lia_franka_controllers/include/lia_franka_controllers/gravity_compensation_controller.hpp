#ifndef LIA_FRANKA_CONTROLLERS__GRAVITY_COMPENSATION_CONTROLLER_HPP_
#define LIA_FRANKA_CONTROLLERS__GRAVITY_COMPENSATION_CONTROLLER_HPP_

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include <controller_interface/controller_interface.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/timer.hpp>
#include <rclcpp/service.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <lia_interfaces/msg/teaching_state.hpp>
#include <lia_interfaces/srv/set_teaching_mode.hpp>

#include "lia_franka_controllers/control_math.hpp"
#include "lia_franka_controllers/realtime.hpp"
#include "lia_franka_controllers/gravity_compensation_parameters.hpp"
#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

class LIA_FRANKA_CONTROLLERS_PUBLIC GravityCompensationController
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

  [[nodiscard]] std::array<double, kCartesianDimension> last_wrench_for_test() const noexcept;

 private:
  void write_neutral() noexcept;
  bool interfaces_are_exact() const;
  void publish_wrench_diagnostic();
  bool read_joints(JointVector& q, JointVector& dq) const noexcept;
  void publish_teaching_state(const rclcpp::Time& time, const JointVector& q,
                              const JointVector& dq, bool valid);
  void reset_hold();

  struct HoldRequest {
    std::uint64_t id{0};
    bool hold{false};
  };
  RealtimeMailbox<HoldRequest> hold_request_;
  HoldRequest last_request_;
  std::mutex request_mutex_;
  std::uint64_t applied_request_id_{0};
  std::atomic<bool> active_{false};
  bool holding_{false};
  JointVector hold_q_{JointVector::Zero()};
  JointVector previous_effort_{JointVector::Zero()};
  JointImpedanceConfig hold_config_;
  rclcpp::Service<lia_interfaces::srv::SetTeachingMode>::SharedPtr hold_service_;
  rclcpp::Publisher<lia_interfaces::msg::TeachingState>::SharedPtr state_publisher_;
  std::unique_ptr<realtime_tools::RealtimePublisher<lia_interfaces::msg::TeachingState>> realtime_state_;

  std::shared_ptr<gravity_compensation_controller::ParamListener> parameter_listener_;
  gravity_compensation_controller::Params parameters_;
  std::array<double, kCartesianDimension> last_wrench_{};
  std::array<std::atomic<double>, kCartesianDimension> wrench_snapshot_{};
  std::atomic<bool> wrench_snapshot_valid_{false};
  std::atomic<std::int64_t> wrench_stamp_ns_{0};
  std::atomic<std::uint64_t> wrench_sequence_{0};
  rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_publisher_;
  rclcpp::TimerBase::SharedPtr wrench_timer_;
  std::int64_t last_controller_time_ns_{-1};
  bool interfaces_valid_{false};
};

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__GRAVITY_COMPENSATION_CONTROLLER_HPP_
