// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <hardware_interface/handle.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <lia_interfaces/msg/teaching_state.hpp>
#include <lia_interfaces/msg/arm_command.hpp>
#include <lia_interfaces/srv/set_arm_hold.hpp>
#include <lia_interfaces/srv/set_teaching_mode.hpp>
#include <joint_trajectory_controller/joint_trajectory_controller.hpp>

#include "lia_franka_controllers/gravity_compensation_controller.hpp"
#include "franka_interface_layout.hpp"
#include "lia_franka_controllers/joint_impedance_controller.hpp"
#include "lia_franka_controllers/gello_control.hpp"

namespace lia_franka_controllers {
namespace {

struct SyntheticInterfaces {
  std::array<double, kJointCount> effort{};
  std::array<double, kJointCount> position{};
  std::array<double, kJointCount> velocity{};
  std::array<double, kCartesianDimension> wrench{};
  double model_pointer{0.0};
  double state_pointer{0.0};
  std::vector<hardware_interface::CommandInterface> command_storage;
  std::vector<hardware_interface::StateInterface> state_storage;

  std::vector<hardware_interface::LoanedCommandInterface> commands() {
    command_storage.clear();
    const auto names = joint_names("fr3", "");
    for (std::size_t index = 0; index < kJointCount; ++index) {
      command_storage.emplace_back(names[index], "effort", &effort[index]);
    }
    std::vector<hardware_interface::LoanedCommandInterface> loaned;
    loaned.reserve(command_storage.size());
    for (auto& interface : command_storage) {
      loaned.emplace_back(interface);
    }
    return loaned;
  }

  std::vector<hardware_interface::LoanedStateInterface> gravity_state() {
    state_storage.clear();
    const auto names = wrench_state_interface_names("fr3", "");
    for (std::size_t index = 0; index < names.size(); ++index) {
      const auto separator = names[index].find('/');
      state_storage.emplace_back(names[index].substr(0, separator),
                                 names[index].substr(separator + 1), &wrench[index]);
    }
    const auto joints = joint_names("fr3", "");
    for (std::size_t index = 0; index < kJointCount; ++index) {
      state_storage.emplace_back(joints[index], "position", &position[index]);
      state_storage.emplace_back(joints[index], "velocity", &velocity[index]);
    }
    return loan_state();
  }

  std::vector<hardware_interface::LoanedStateInterface> joint_state() {
    state_storage.clear();
    const auto joints = joint_names("fr3", "");
    for (std::size_t index = 0; index < kJointCount; ++index) {
      state_storage.emplace_back(joints[index], "position", &position[index]);
      state_storage.emplace_back(joints[index], "velocity", &velocity[index]);
    }
    state_storage.emplace_back("fr3", "robot_model", &model_pointer);
    state_storage.emplace_back("fr3", "robot_state", &state_pointer);
    return loan_state();
  }

 private:
  std::vector<hardware_interface::LoanedStateInterface> loan_state() {
    std::vector<hardware_interface::LoanedStateInterface> loaned;
    loaned.reserve(state_storage.size());
    for (auto& interface : state_storage) {
      loaned.emplace_back(interface);
    }
    return loaned;
  }
};

class ControllerTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
};

TEST(GelloControl, MatchesUpstreamFilteredMeasuredVelocityDamping) {
  JointVector filtered = JointVector::Zero();
  const auto k = JointVector::Constant(240.0);
  const auto d = JointVector::Constant(20.0);
  for (int sample = 0; sample < 50; ++sample) {
    const auto goal = JointVector::Constant(sample % 2 ? .03 : -.03);
    const auto q = JointVector::Constant(.002 * sample);
    const auto dq = JointVector::Constant(.1);
    const JointVector expected_filtered = .01 * filtered + .99 * dq;
    const JointVector expected = k.cwiseProduct(goal - q) - d.cwiseProduct(expected_filtered);
    const JointVector actual = gello_torque(goal, q, dq, k, d, .99, filtered);
    EXPECT_TRUE(actual.isApprox(expected));
    EXPECT_TRUE(filtered.isApprox(expected_filtered));
  }
}

class GelloTestController : public JointImpedanceController {
 public:
  std::int64_t now{1000000000};
 protected:
  std::int64_t steady_now_ns() const noexcept override { return now; }
};

TEST_F(ControllerTest, GelloTracksPositionRejectsVelocityAndLatchesHoldOnTimeout) {
  auto controller = std::make_shared<GelloTestController>();
  ASSERT_EQ(controller->init("gello_test"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("gello_mode", true));
  controller->get_node()->set_parameter(rclcpp::Parameter("k_alpha", 1.0));
  controller->get_node()->set_parameter(rclcpp::Parameter("effort_rate_limits", std::vector<double>(7, 20000.0)));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  fixture.position.fill(.5);
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  auto tick = [&]() {
    controller->now += 1000000;
    return controller->update(rclcpp::Time(controller->now), rclcpp::Duration::from_seconds(.001));
  };
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_DOUBLE_EQ(fixture.effort[0], 0.0);
  auto source = std::make_shared<rclcpp::Node>("gello_test_source");
  auto publisher = source->create_publisher<trajectory_msgs::msg::JointTrajectoryPoint>("/gello_test/command", 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(source);
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions.assign(7, .51);
  publisher->publish(point);
  executor.spin_some(std::chrono::milliseconds(20));
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], 6.0, 1e-9);
  point.positions.assign(7, .55);
  point.velocities.assign(7, .72);
  publisher->publish(point);
  executor.spin_some(std::chrono::milliseconds(20));
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], 6.0, 1e-9);
  controller->now += 300000000;
  fixture.position.fill(.505);
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-9);
  fixture.position.fill(.504);
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], .6, 1e-9);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(tick(), controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-9);
}

TEST_F(ControllerTest, GravityClaimsWrenchAndAlwaysWritesSevenZeros) {
  const std::array<double, kJointCount> zero_effort{};
  auto controller = std::make_shared<GravityCompensationController>();
  ASSERT_EQ(controller->init("gravity"), controller_interface::return_type::OK);
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  fixture.effort.fill(7.0);
  fixture.wrench = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
  controller->assign_interfaces(fixture.commands(), fixture.gravity_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(rclcpp::Time(1), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);
  EXPECT_EQ(controller->last_wrench_for_test(), fixture.wrench);
  auto diagnostic_node = std::make_shared<rclcpp::Node>("gravity_diagnostic_observer");
  geometry_msgs::msg::WrenchStamped::SharedPtr diagnostic;
  const auto subscription = diagnostic_node->create_subscription<geometry_msgs::msg::WrenchStamped>(
      "/gravity/wrench", 1,
      [&diagnostic](geometry_msgs::msg::WrenchStamped::SharedPtr message) {
        diagnostic = std::move(message);
      });
  rclcpp::executors::SingleThreadedExecutor diagnostic_executor;
  diagnostic_executor.add_node(controller->get_node()->get_node_base_interface());
  diagnostic_executor.add_node(diagnostic_node);
  for (int attempt = 0; attempt < 10 && !diagnostic; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    diagnostic_executor.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_EQ(diagnostic->header.frame_id, "fr3_stiffness");
  EXPECT_DOUBLE_EQ(diagnostic->wrench.force.x, 1.0);
  EXPECT_DOUBLE_EQ(diagnostic->wrench.torque.z, -6.0);
  (void)subscription;
  fixture.wrench.fill(42.0);
  ASSERT_EQ(controller->update(rclcpp::Time(2), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);
  EXPECT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.wrench.fill(4.0);
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(rclcpp::Time(3), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);
  fixture.effort.fill(9.0);
  EXPECT_EQ(controller->on_error(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  EXPECT_EQ(fixture.effort, zero_effort);
  EXPECT_EQ(controller->on_cleanup(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
}

TEST_F(ControllerTest, GravityRejectsMissingWrenchAndNeutralizesNaN) {
  const std::array<double, kJointCount> zero_effort{};
  auto controller = std::make_shared<GravityCompensationController>();
  ASSERT_EQ(controller->init("gravity_missing"), controller_interface::return_type::OK);
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  auto state = fixture.gravity_state();
  state.pop_back();
  controller->assign_interfaces(fixture.commands(), std::move(state));
  EXPECT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::ERROR);

  controller->release_interfaces();
  fixture.effort.fill(3.0);
  auto complete_state = fixture.gravity_state();
  controller->assign_interfaces(fixture.commands(), std::move(complete_state));
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.wrench[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(controller->update(rclcpp::Time(1), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  EXPECT_EQ(fixture.effort, zero_effort);
}

TEST_F(ControllerTest, TeachAcknowledgesHoldOnlyAfterRealtimeMeasuredPositionLatch) {
  auto controller = std::make_shared<GravityCompensationController>();
  ASSERT_EQ(controller->init("teaching_handoff"), controller_interface::return_type::OK);
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  fixture.position.fill(0.4);
  controller->assign_interfaces(fixture.commands(), fixture.gravity_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  auto observer = std::make_shared<rclcpp::Node>("hold_observer");
  auto service = observer->create_client<lia_interfaces::srv::SetTeachingMode>("/teaching_handoff/set_teaching_mode");
  lia_interfaces::msg::TeachingState::SharedPtr state;
  auto subscription = observer->create_subscription<lia_interfaces::msg::TeachingState>(
      "/teaching_handoff/teaching_state", 10,
      [&state](lia_interfaces::msg::TeachingState::SharedPtr message) { state = std::move(message); });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(observer);
  ASSERT_TRUE(service->wait_for_service(std::chrono::seconds(2)));
  auto request = std::make_shared<lia_interfaces::srv::SetTeachingMode::Request>();
  request->request_id = 10;
  request->hold = true;
  auto queued = service->async_send_request(request);
  ASSERT_EQ(executor.spin_until_future_complete(queued, std::chrono::seconds(2)), rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_TRUE(queued.get()->accepted);
  EXPECT_TRUE(!state || state->request_id != 10);
  // Position is read in update, after the service callback, not from activation.
  fixture.position.fill(0.45);
  std::int64_t tick = 1;
  for (; tick < 100 && (!state || state->request_id != 10); ++tick) {
    ASSERT_EQ(controller->update(rclcpp::Time(tick * 1000000), rclcpp::Duration::from_seconds(.001)),
              controller_interface::return_type::OK);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    executor.spin_some();
  }
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(state->request_id, 10u);
  EXPECT_TRUE(state->valid);
  EXPECT_TRUE(state->holding);
  EXPECT_EQ(state->hold_q, std::vector<double>(kJointCount, .45));
  fixture.position.fill(.44);
  ASSERT_EQ(controller->update(rclcpp::Time(tick++ * 1000000), rclcpp::Duration::from_seconds(.001)),
            controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);
  // The same request does not latch a new drifting target.
  auto duplicate = service->async_send_request(request);
  ASSERT_EQ(executor.spin_until_future_complete(duplicate, std::chrono::seconds(2)), rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_TRUE(duplicate.get()->accepted);
  for (int attempt = 0; attempt < 5; ++attempt) {
    controller->update(rclcpp::Time(tick++ * 1000000), rclcpp::Duration::from_seconds(.001));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    executor.spin_some();
  }
  EXPECT_EQ(state->hold_q, std::vector<double>(kJointCount, .45));
  request->hold = false;
  auto conflict = service->async_send_request(request);
  ASSERT_EQ(executor.spin_until_future_complete(conflict, std::chrono::seconds(2)), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_FALSE(conflict.get()->accepted);
  EXPECT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  (void)subscription;
}

TEST_F(ControllerTest, HoldControllerSeedsOnActivationAndRejectsFreeTeach) {
  auto controller = std::make_shared<GravityCompensationController>();
  ASSERT_EQ(controller->init("hold_only"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("start_in_hold", true));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  fixture.position.fill(.5);
  controller->assign_interfaces(fixture.commands(), fixture.gravity_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  fixture.position.fill(.49);
  ASSERT_EQ(controller->update(rclcpp::Time(1000000), rclcpp::Duration::from_seconds(.001)),
            controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);
  EXPECT_LE(fixture.effort[0], 1.0);  // Bounded torque ramp, even at activation.
  auto observer = std::make_shared<rclcpp::Node>("hold_only_observer");
  auto service = observer->create_client<lia_interfaces::srv::SetTeachingMode>("/hold_only/set_teaching_mode");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(observer);
  auto request = std::make_shared<lia_interfaces::srv::SetTeachingMode::Request>();
  request->request_id = 1;
  request->hold = false;
  auto future = service->async_send_request(request);
  ASSERT_EQ(executor.spin_until_future_complete(future, std::chrono::seconds(2)), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_FALSE(future.get()->accepted);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  fixture.position.fill(.1);
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(rclcpp::Time(1000000), rclcpp::Duration::from_seconds(.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, (std::array<double, kJointCount>{}));
  EXPECT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
}

TEST_F(ControllerTest, TrajectoryTakeoverStartsAtMeasuredPositionWithNoNewGoal) {
  auto controller = std::make_shared<joint_trajectory_controller::JointTrajectoryController>();
  const auto names = joint_names("fr3", "");
  rclcpp::NodeOptions options;
  std::vector<rclcpp::Parameter> params = {
      rclcpp::Parameter("joints", std::vector<std::string>(names.begin(), names.end())),
      rclcpp::Parameter("command_interfaces", std::vector<std::string>{"effort"}),
      rclcpp::Parameter("state_interfaces", std::vector<std::string>{"position", "velocity"}),
      rclcpp::Parameter("open_loop_control", false),
      rclcpp::Parameter("set_last_command_interface_value_as_state_on_activation", false),
      rclcpp::Parameter("allow_nonzero_velocity_at_trajectory_end", false),
  };
  for (const auto& name : names) {
    params.emplace_back("gains." + name + ".p", 10.0);
    params.emplace_back("gains." + name + ".d", 0.0);
    params.emplace_back("gains." + name + ".i", 0.0);
  }
  options.parameter_overrides(params);
  ASSERT_EQ(controller->init("trajectory_takeover", "", options), controller_interface::return_type::OK);
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  fixture.position.fill(.7);
  fixture.effort.fill(9.);
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  const auto initial_time = controller->get_node()->now();
  ASSERT_EQ(controller->update(initial_time, rclcpp::Duration::from_seconds(.001)), controller_interface::return_type::OK);
  for (const double effort : fixture.effort) EXPECT_NEAR(effort, 0., 1e-9);
  fixture.position.fill(.69);
  ASSERT_EQ(controller->update(initial_time + rclcpp::Duration::from_seconds(.001),
                              rclcpp::Duration::from_seconds(.001)), controller_interface::return_type::OK);
  for (const double effort : fixture.effort) EXPECT_NEAR(effort, .1, 1e-9);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
}

TEST_F(ControllerTest, StreamingAndGelloModesAreMutuallyExclusive) {
  auto controller = std::make_shared<JointImpedanceController>();
  ASSERT_EQ(controller->init("conflicting_modes"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("streaming_mode", true));
  controller->get_node()->set_parameter(rclcpp::Parameter("gello_mode", true));
  EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::ERROR);
}

class TimedStreamingController : public JointImpedanceController {
 public:
  std::int64_t now{1000000000};
 protected:
  std::int64_t steady_now_ns() const noexcept override { return now; }
};

TEST_F(ControllerTest, StreamingTargetsRemainContinuousAndHoldFencesOldCommands) {
  auto controller = std::make_shared<TimedStreamingController>();
  ASSERT_EQ(controller->init("stream_test"), controller_interface::return_type::OK);
  auto node = controller->get_node();
  node->set_parameter(rclcpp::Parameter("streaming_mode", true));
  node->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
  node->set_parameter(rclcpp::Parameter("k_gains", std::vector<double>(7, 10.0)));
  node->set_parameter(rclcpp::Parameter("d_gains", std::vector<double>(7, 0.0)));
  node->set_parameter(rclcpp::Parameter("effort_rate_limits", std::vector<double>(7, 20000.0)));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  auto client_node = std::make_shared<rclcpp::Node>("stream_test_client");
  auto publisher = client_node->create_publisher<lia_interfaces::msg::ArmCommand>("/stream_test/stream_command", 1);
  auto hold = client_node->create_client<lia_interfaces::srv::SetArmHold>("/stream_test/set_hold");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  executor.add_node(client_node);
  const auto spin = [&]() {
    for (int i = 0; i < 10; ++i) {
      executor.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  };
  const auto update = [&](std::int64_t elapsed) {
    controller->now += elapsed;
    EXPECT_EQ(controller->update(rclcpp::Time(controller->now), rclcpp::Duration::from_seconds(0.001)), controller_interface::return_type::OK);
  };
  const auto request = [&](std::uint64_t id, bool holding) {
    auto message = std::make_shared<lia_interfaces::srv::SetArmHold::Request>();
    message->control_id = id;
    message->hold = holding;
    auto future = hold->async_send_request(message);
    spin();
    EXPECT_EQ(future.wait_for(std::chrono::milliseconds(100)), std::future_status::ready);
    EXPECT_TRUE(future.get()->accepted);
    update(1000000);
  };
  spin();
  request(1, false);
  lia_interfaces::msg::ArmCommand command;
  const auto names = joint_names("fr3", "");
  command.joint_names.assign(names.begin(), names.end());
  command.control_id = 1;
  command.sequence = 1;
  command.positions.assign(7, 1.0);
  command.header.stamp = client_node->now();
  publisher->publish(command);
  spin();
  update(1000000);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-8);
  update(10000000);
  EXPECT_NEAR(fixture.effort[0], 5.0, 1e-8);
  command.sequence = 2;
  command.positions.assign(7, -1.0);
  command.header.stamp = client_node->now();
  publisher->publish(command);
  spin();
  update(1000000);
  EXPECT_NEAR(fixture.effort[0], 5.0, 1e-8);
  fixture.position.fill(0.3);
  request(2, true);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-8);
  command.sequence = 3;
  command.header.stamp = client_node->now();
  publisher->publish(command);
  spin();
  update(1000000);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-8);
  request(3, false);
  update(250000000);
  command.control_id = 3;
  command.sequence = 1;
  command.header.stamp = client_node->now();
  publisher->publish(command);
  spin();
  update(1000000);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1e-8);
}

TEST_F(ControllerTest, StreamingGoalsUseGeneratedVelocityAndRetainHoldFencesAndWatchdog) {
  auto controller = std::make_shared<TimedStreamingController>();
  ASSERT_EQ(controller->init("bounded_goal_test"), controller_interface::return_type::OK);
  auto node = controller->get_node();
  node->set_parameter(rclcpp::Parameter("streaming_mode", true));
  node->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
  node->set_parameter(rclcpp::Parameter("k_gains", std::vector<double>(7, 0.0)));
  node->set_parameter(rclcpp::Parameter("d_gains", std::vector<double>(7, 15.0)));
  node->set_parameter(rclcpp::Parameter("goal_position_lower", std::vector<double>(7, -2.0)));
  node->set_parameter(rclcpp::Parameter("goal_position_upper", std::vector<double>(7, 2.0)));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  auto source = std::make_shared<rclcpp::Node>("bounded_goal_source");
  auto goals = source->create_publisher<lia_interfaces::msg::ArmGoal>("/bounded_goal_test/joint_goal", 1);
  auto points = source->create_publisher<lia_interfaces::msg::ArmCommand>("/bounded_goal_test/stream_command", 1);
  auto hold = source->create_client<lia_interfaces::srv::SetArmHold>("/bounded_goal_test/set_hold");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  executor.add_node(source);
  const auto spin = [&]() {
    for (int i = 0; i < 10; ++i) {
      executor.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  };
  const auto step = [&](int count) {
    for (int i = 0; i < count; ++i) {
      controller->now += 1000000;
      ASSERT_EQ(controller->update(rclcpp::Time(controller->now), rclcpp::Duration::from_seconds(.001)),
                controller_interface::return_type::OK);
    }
  };
  const auto request = [&](std::uint64_t id, bool holding) {
    auto message = std::make_shared<lia_interfaces::srv::SetArmHold::Request>();
    message->control_id = id;
    message->hold = holding;
    auto future = hold->async_send_request(message);
    ASSERT_EQ(executor.spin_until_future_complete(future, std::chrono::seconds(2)), rclcpp::FutureReturnCode::SUCCESS);
    ASSERT_TRUE(future.get()->accepted);
    step(1);
  };
  spin();
  request(1, false);
  lia_interfaces::msg::ArmGoal goal;
  const auto names = joint_names("fr3", "");
  goal.target.joint_names.assign(names.begin(), names.end());
  goal.target.positions.assign(7, 1.0);
  goal.target.control_id = 1;
  goal.target.sequence = 1;
  goal.velocity_limit = .72;
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_GT(fixture.effort[6], .1);
  goal.target.sequence = 2;
  goal.target.header.stamp = source->now();
  points->publish(goal.target);
  spin();
  step(30);
  EXPECT_DOUBLE_EQ(fixture.effort[6], 0.0);
  goal.target.sequence = 3;
  goal.velocity_limit = 1.01;
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_DOUBLE_EQ(fixture.effort[6], 0.0);
  goal.target.sequence = 4;
  fixture.position.fill(1.0);
  goal.target.positions.assign(7, 1.5);
  goal.velocity_limit = .72;
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_GT(fixture.effort[6], .1);
  request(2, true);
  goal.target.sequence = 5;
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_DOUBLE_EQ(fixture.effort[6], 0.0);
  request(3, false);
  goal.target.control_id = 3;
  goal.target.sequence = 1;
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_GT(fixture.effort[6], .1);
  controller->now += 250000000;
  step(1);
  step(30);
  EXPECT_DOUBLE_EQ(fixture.effort[6], 0.0);
  request(4, false);
  goal.target.control_id = 4;
  for (int tick = 0; tick < 1200; ++tick) {
    if (tick % 30 == 0) {
      goal.target.sequence++;
      goal.target.header.stamp = source->now();
      goals->publish(goal);
      spin();
    }
    step(1);
  }
  goal.target.sequence++;
  goal.target.positions.assign(7, 1.7);
  goal.target.header.stamp = source->now();
  goals->publish(goal);
  spin();
  step(30);
  EXPECT_DOUBLE_EQ(fixture.effort[6], 0.0);
}

TEST_F(ControllerTest, JointImpedanceSeedsHoldAndTracksExternalPoint) {
  const std::array<double, kJointCount> zero_effort{};
  auto controller = std::make_shared<JointImpedanceController>();
  ASSERT_EQ(controller->init("joint_impedance"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
  controller->get_node()->set_parameter(
      rclcpp::Parameter("k_gains", std::vector<double>(kJointCount, 10.0)));
  controller->get_node()->set_parameter(
      rclcpp::Parameter("d_gains", std::vector<double>(kJointCount, 0.0)));
  controller->get_node()->set_parameter(
      rclcpp::Parameter("effort_rate_limits", std::vector<double>(kJointCount, 20000.0)));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(rclcpp::Time(1), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);

  auto publisher_node = std::make_shared<rclcpp::Node>("point_source");
  auto publisher = publisher_node->create_publisher<trajectory_msgs::msg::JointTrajectoryPoint>(
      "/joint_impedance/command", 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(publisher_node);
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions.assign(kJointCount, 1.0);
  publisher->publish(point);
  executor.spin_some(std::chrono::milliseconds(20));
  ASSERT_EQ(controller->update(rclcpp::Time(2), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 10.0);
  }

  point.positions.pop_back();
  publisher->publish(point);
  executor.spin_some(std::chrono::milliseconds(20));
  ASSERT_EQ(controller->update(rclcpp::Time(3), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 10.0);
  }
}

TEST_F(ControllerTest, JointImpedanceReactivationDropsStaleCommand) {
  const std::array<double, kJointCount> zero_effort{};
  auto controller = std::make_shared<JointImpedanceController>();
  ASSERT_EQ(controller->init("joint_reactivate"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.effort.fill(5.0);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.position.fill(2.0);
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(rclcpp::Time(1), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  EXPECT_EQ(controller->on_cleanup(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
}

TEST_F(ControllerTest, JointImpedanceStaleCommandRateLimitsToNeutral) {
  const std::array<double, kJointCount> zero_effort{};
  auto controller = std::make_shared<JointImpedanceController>();
  ASSERT_EQ(controller->init("joint_timeout"), controller_interface::return_type::OK);
  controller->get_node()->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
  controller->get_node()->set_parameter(rclcpp::Parameter("command_timeout", 0.001));
  controller->get_node()->set_parameter(
      rclcpp::Parameter("effort_rate_limits", std::vector<double>(kJointCount, 10.0)));
  ASSERT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  SyntheticInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.joint_state());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto publisher_node = std::make_shared<rclcpp::Node>("timeout_source");
  auto publisher = publisher_node->create_publisher<trajectory_msgs::msg::JointTrajectoryPoint>(
      "/joint_timeout/command", 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(publisher_node);
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions.assign(kJointCount, 1.0);
  publisher->publish(point);
  executor.spin_some(std::chrono::milliseconds(20));
  ASSERT_EQ(controller->update(rclcpp::Time(1), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(3));
  ASSERT_EQ(controller->update(rclcpp::Time(2), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_EQ(fixture.effort, zero_effort);
}

}  // namespace
}  // namespace lia_franka_controllers
