// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <Eigen/Core>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <gtest/gtest.h>
#include <hardware_interface/handle.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp_action/create_client.hpp>

#include "franka_interface_layout.hpp"
#include "lia_franka_controllers/joint_trajectory_cartesian_admittance_controller.hpp"
#include "lia_franka_controllers/model_access.hpp"

namespace lia_franka_controllers {
namespace {

using namespace std::chrono_literals;

class FakeModelAccess final : public FrankaModelAccess {
 public:
  FakeModelAccess() {
    Jacobian matrix = Jacobian::Zero();
    for (Eigen::Index axis = 0; axis < static_cast<Eigen::Index>(kCartesianDimension); ++axis) {
      matrix(axis, axis) = 1.0;
    }
    Eigen::Map<Jacobian>(jacobian.data()) = matrix;
  }

  std::array<std::string, 2> interface_names() const override {
    return {"fr3/robot_model", "fr3/robot_state"};
  }

  void assign(std::vector<hardware_interface::LoanedStateInterface>& interfaces) override {
    if (interfaces.size() != 2 * kJointCount + 2 + kCartesianDimension) {
      throw std::runtime_error("unexpected synthetic interface count");
    }
    assigned = true;
  }

  void release() noexcept override {
    assigned = false;
    released = true;
  }

  std::array<double, kJointCount> coriolis() override {
    if (throw_on_read) {
      throw std::runtime_error("synthetic semantic failure");
    }
    return coriolis_values;
  }

  std::array<double, kCartesianDimension * kJointCount> zero_jacobian() override {
    if (throw_on_read) {
      throw std::runtime_error("synthetic semantic failure");
    }
    return jacobian;
  }

  std::array<double, kJointCount> coriolis_values{};
  std::array<double, kCartesianDimension * kJointCount> jacobian{};
  bool assigned{false};
  bool released{false};
  bool throw_on_read{false};
};

struct CombinedInterfaces {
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
    const auto joints = joint_names("fr3", "");
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      command_storage.emplace_back(joints[joint], "effort", &effort[joint]);
    }
    std::vector<hardware_interface::LoanedCommandInterface> loaned;
    loaned.reserve(command_storage.size());
    for (auto& interface : command_storage) {
      loaned.emplace_back(interface);
    }
    return loaned;
  }

  std::vector<hardware_interface::LoanedStateInterface> states(
      const std::size_t omitted = std::numeric_limits<std::size_t>::max()) {
    state_storage.clear();
    const auto joints = joint_names("fr3", "");
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      state_storage.emplace_back(joints[joint], "position", &position[joint]);
      state_storage.emplace_back(joints[joint], "velocity", &velocity[joint]);
    }
    state_storage.emplace_back("fr3", "robot_model", &model_pointer);
    state_storage.emplace_back("fr3", "robot_state", &state_pointer);
    const auto wrench_names = wrench_state_interface_names("fr3", "");
    for (std::size_t axis = 0; axis < kCartesianDimension; ++axis) {
      const auto separator = wrench_names[axis].find('/');
      state_storage.emplace_back(
          wrench_names[axis].substr(0, separator),
          wrench_names[axis].substr(separator + 1), &wrench[axis]);
    }
    std::vector<hardware_interface::LoanedStateInterface> loaned;
    loaned.reserve(state_storage.size());
    for (std::size_t index = 0; index < state_storage.size(); ++index) {
      if (index != omitted) {
        loaned.emplace_back(state_storage[index]);
      }
    }
    return loaned;
  }
};

class CombinedControllerTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  static std::shared_ptr<JointTrajectoryCartesianAdmittanceController> make_controller(
      const std::string& name, FakeModelAccess*& fake,
      const double first_joint_path_tolerance = 0.0) {
    auto model = std::make_unique<FakeModelAccess>();
    fake = model.get();
    auto controller = std::make_shared<JointTrajectoryCartesianAdmittanceController>(
        std::move(model));
    rclcpp::NodeOptions options;
    const auto names = joint_names("fr3", "");
    std::vector<rclcpp::Parameter> overrides = {
        rclcpp::Parameter("joints", std::vector<std::string>(names.begin(), names.end())),
        rclcpp::Parameter("command_interfaces", std::vector<std::string>{"effort"}),
        rclcpp::Parameter(
            "state_interfaces", std::vector<std::string>{"position", "velocity"}),
        rclcpp::Parameter("set_last_command_interface_value_as_state_on_activation", false),
        rclcpp::Parameter("allow_nonzero_velocity_at_trajectory_end", false),
    };
    for (const auto& joint : names) {
      overrides.emplace_back("gains." + joint + ".p", 1000.0);
      overrides.emplace_back("gains." + joint + ".i", 0.0);
      overrides.emplace_back("gains." + joint + ".d", 0.0);
      overrides.emplace_back("gains." + joint + ".ff_velocity_scale", 1.0);
    }
    if (first_joint_path_tolerance > 0.0) {
      overrides.emplace_back(
          "constraints." + names.front() + ".trajectory", first_joint_path_tolerance);
    }
    options.parameter_overrides(overrides);
    EXPECT_EQ(controller->init(name, "", options), controller_interface::return_type::OK);
    controller->get_node()->set_parameter(rclcpp::Parameter("coriolis_scale", 0.0));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("k_gains", std::vector<double>(kJointCount, 100.0)));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("d_gains", std::vector<double>(kJointCount, 0.0)));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("effort_rate_limits", std::vector<double>(kJointCount, 1.0e6)));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("wrench_deadband", std::vector<double>(kCartesianDimension, 0.0)));
    controller->get_node()->set_parameter(rclcpp::Parameter("wrench_filter_alpha", 1.0));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("cartesian_mass", std::vector<double>(kCartesianDimension, 1.0)));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("cartesian_damping", std::vector<double>(kCartesianDimension, 1.0)));
    controller->get_node()->set_parameter(
        rclcpp::Parameter("cartesian_stiffness", std::vector<double>(kCartesianDimension, 0.0)));
    EXPECT_EQ(controller->on_configure(rclcpp_lifecycle::State()),
              controller_interface::CallbackReturn::SUCCESS);
    return controller;
  }

  static control_msgs::action::FollowJointTrajectory::Goal stationary_goal(
      const double duration_seconds, const double final_position = 0.0) {
    control_msgs::action::FollowJointTrajectory::Goal goal;
    const auto names = joint_names("fr3", "");
    goal.trajectory.joint_names.assign(names.begin(), names.end());
    trajectory_msgs::msg::JointTrajectoryPoint start;
    start.positions.assign(kJointCount, 0.0);
    start.time_from_start.sec = 0;
    trajectory_msgs::msg::JointTrajectoryPoint finish = start;
    finish.positions.assign(kJointCount, final_position);
    finish.time_from_start.sec = static_cast<std::int32_t>(duration_seconds);
    goal.trajectory.points = {start, finish};
    return goal;
  }
};

TEST_F(CombinedControllerTest, ZeroWrenchTracksHoldAndSelectedAxisWrenchIsBounded) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_math", model);
  ASSERT_NE(model, nullptr);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  EXPECT_TRUE(model->assigned);
  const auto zero_wrench_result = controller->update(
      rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001));
  ASSERT_EQ(zero_wrench_result, controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }

  fixture.wrench[0] = 10.0;
  const auto forced_result = controller->update(
      rclcpp::Time(1001000000LL), rclcpp::Duration::from_seconds(0.001));
  ASSERT_EQ(forced_result, controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);
  EXPECT_LT(fixture.effort[0], 1.0);
  for (std::size_t joint = 1; joint < kJointCount; ++joint) {
    EXPECT_NEAR(fixture.effort[joint], 0.0, 1.0e-12);
  }
  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(1001000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  EXPECT_TRUE(model->released);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }

  fixture.position.fill(0.0);
  controller->release_interfaces();
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.wrench[4] = std::numeric_limits<double>::quiet_NaN();
  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(5000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
}

TEST_F(CombinedControllerTest, FatalInputsNeutralizeEveryEffort) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_fatal", model);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.0)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }

  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  controller->release_interfaces();
  fixture.wrench.fill(0.0);
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  model->throw_on_read = true;
  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(2000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }

  model->throw_on_read = false;
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  controller->release_interfaces();
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  model->jacobian[0] = std::numeric_limits<double>::quiet_NaN();
  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(3000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }

  model->jacobian[0] = 1.0;
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  controller->release_interfaces();
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  fixture.position[3] = std::numeric_limits<double>::quiet_NaN();
  fixture.effort.fill(5.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(4000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
}

TEST_F(CombinedControllerTest, MissingJointModelOrWrenchInterfaceRejectsActivation) {
  const std::array<std::size_t, 3> omitted_indices = {
      0, 2 * kJointCount, 2 * kJointCount + 2 + kCartesianDimension - 1};
  for (std::size_t case_index = 0; case_index < omitted_indices.size(); ++case_index) {
    FakeModelAccess* model = nullptr;
    auto controller = make_controller(
        "combined_missing_" + std::to_string(case_index), model);
    CombinedInterfaces fixture;
    fixture.effort.fill(5.0);
    controller->assign_interfaces(
        fixture.commands(), fixture.states(omitted_indices[case_index]));
    EXPECT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
              controller_interface::CallbackReturn::ERROR);
    for (const double effort : fixture.effort) {
      EXPECT_DOUBLE_EQ(effort, 0.0);
    }
  }
}

TEST_F(CombinedControllerTest, WrenchReferenceRequiresFrameAndTimesOutToZero) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_wrench", model);
  CombinedInterfaces fixture;
  fixture.wrench[0] = 10.0;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto source = std::make_shared<rclcpp::Node>("combined_wrench_source");
  auto publisher = source->create_publisher<geometry_msgs::msg::WrenchStamped>(
      "/combined_wrench/wrench_reference", 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(source);
  geometry_msgs::msg::WrenchStamped command;
  command.header.frame_id = "wrong_frame";
  command.wrench.force.x = 10.0;
  publisher->publish(command);
  executor.spin_some(20ms);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);

  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  controller->release_interfaces();
  fixture.effort.fill(0.0);
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  command.header.frame_id = "fr3_stiffness";
  publisher->publish(command);
  executor.spin_some(20ms);
  ASSERT_EQ(controller->update(
                rclcpp::Time(2000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_NEAR(fixture.effort[0], 0.0, 1.0e-12);

  std::this_thread::sleep_for(250ms);
  ASSERT_EQ(controller->update(
                rclcpp::Time(2001000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  EXPECT_GT(fixture.effort[0], 0.0);
}

TEST_F(CombinedControllerTest, FollowJointTrajectorySucceedsAndCancellationHoldsMeasuredState) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_action", model);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto client_node = std::make_shared<rclcpp::Node>("combined_action_client");
  auto client = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
      client_node, "/combined_action/follow_joint_trajectory");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(client_node);
  ASSERT_TRUE(client->wait_for_action_server(1s));

  const auto topics = controller->get_node()->get_topic_names_and_types();
  EXPECT_NE(topics.find("/combined_action/joint_trajectory"), topics.end());
  EXPECT_NE(topics.find("/combined_action/state"), topics.end());
  EXPECT_NE(topics.find("/combined_action/controller_state"), topics.end());
  EXPECT_NE(topics.find("/combined_action/wrench_reference"), topics.end());
  const auto services = controller->get_node()->get_service_names_and_types();
  EXPECT_NE(services.find("/combined_action/query_state"), services.end());

  auto goal_future = client->async_send_goal(stationary_goal(1.0, 0.1));
  ASSERT_EQ(executor.spin_until_future_complete(goal_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  auto goal_handle = goal_future.get();
  ASSERT_NE(goal_handle, nullptr);
  auto result_future = client->async_get_result(goal_handle);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1500000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_NEAR(effort, 5.0, 1.0e-9);
  }
  fixture.position.fill(0.1);
  ASSERT_EQ(controller->update(
                rclcpp::Time(2000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  ASSERT_EQ(executor.spin_until_future_complete(result_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(result_future.get().code, rclcpp_action::ResultCode::SUCCEEDED);

  auto malformed = stationary_goal(1.0);
  malformed.trajectory.joint_names[0] = "not_a_franka_joint";
  auto malformed_future = client->async_send_goal(malformed);
  ASSERT_EQ(executor.spin_until_future_complete(malformed_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(malformed_future.get(), nullptr);

  auto first_long_future = client->async_send_goal(stationary_goal(10.0));
  ASSERT_EQ(executor.spin_until_future_complete(first_long_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  auto first_long_handle = first_long_future.get();
  ASSERT_NE(first_long_handle, nullptr);
  ASSERT_EQ(controller->update(
                rclcpp::Time(3000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);

  auto replacement = stationary_goal(10.0);
  replacement.trajectory.points.front().positions.assign(kJointCount, 1.0);
  auto replacement_future = client->async_send_goal(replacement);
  ASSERT_EQ(executor.spin_until_future_complete(replacement_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  auto replacement_handle = replacement_future.get();
  ASSERT_NE(replacement_handle, nullptr);
  auto cancel_result_future = client->async_get_result(replacement_handle);
  ASSERT_EQ(controller->update(
                rclcpp::Time(3001000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  auto cancel_future = client->async_cancel_goal(replacement_handle);
  ASSERT_EQ(executor.spin_until_future_complete(cancel_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_EQ(controller->update(
                rclcpp::Time(3002000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  ASSERT_EQ(executor.spin_until_future_complete(cancel_result_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(cancel_result_future.get().code, rclcpp_action::ResultCode::CANCELED);
  ASSERT_EQ(controller->update(
                rclcpp::Time(3003000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
}

TEST_F(CombinedControllerTest, InheritedPathToleranceAbortReturnsToNeutralHold) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_path_abort", model, 0.001);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto client_node = std::make_shared<rclcpp::Node>("combined_path_abort_client");
  auto client = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
      client_node, "/combined_path_abort/follow_joint_trajectory");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(client_node);
  ASSERT_TRUE(client->wait_for_action_server(1s));

  auto goal_future = client->async_send_goal(stationary_goal(1.0, 0.1));
  ASSERT_EQ(executor.spin_until_future_complete(goal_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  auto goal_handle = goal_future.get();
  ASSERT_NE(goal_handle, nullptr);
  auto result_future = client->async_get_result(goal_handle);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1500000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  ASSERT_EQ(executor.spin_until_future_complete(result_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(result_future.get().code, rclcpp_action::ResultCode::ABORTED);

  ASSERT_EQ(controller->update(
                rclcpp::Time(1501000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
}

TEST_F(CombinedControllerTest, LiaFailureOverwritesNonzeroUpstreamEffort) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_override_failure", model);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto client_node = std::make_shared<rclcpp::Node>("combined_override_failure_client");
  auto client = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
      client_node, "/combined_override_failure/follow_joint_trajectory");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(client_node);
  ASSERT_TRUE(client->wait_for_action_server(1s));

  auto goal_future = client->async_send_goal(stationary_goal(1.0, 0.1));
  ASSERT_EQ(executor.spin_until_future_complete(goal_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_NE(goal_future.get(), nullptr);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);

  model->throw_on_read = true;
  fixture.effort.fill(123.0);
  EXPECT_EQ(controller->update(
                rclcpp::Time(1500000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::ERROR);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
  EXPECT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
}

TEST_F(CombinedControllerTest, DeactivationTerminatesGoalAndReactivationSeedsNewHold) {
  FakeModelAccess* model = nullptr;
  auto controller = make_controller("combined_reactivate", model);
  CombinedInterfaces fixture;
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);

  auto client_node = std::make_shared<rclcpp::Node>("combined_reactivate_client");
  auto client = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
      client_node, "/combined_reactivate/follow_joint_trajectory");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(client_node);
  ASSERT_TRUE(client->wait_for_action_server(1s));
  auto goal_future = client->async_send_goal(stationary_goal(10.0));
  ASSERT_EQ(executor.spin_until_future_complete(goal_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  auto goal_handle = goal_future.get();
  ASSERT_NE(goal_handle, nullptr);
  auto result_future = client->async_get_result(goal_handle);
  ASSERT_EQ(controller->update(
                rclcpp::Time(1000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);

  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(executor.spin_until_future_complete(result_future, 1s),
            rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(result_future.get().code, rclcpp_action::ResultCode::ABORTED);
  controller->release_interfaces();
  fixture.position.fill(0.4);
  fixture.velocity.fill(0.0);
  controller->assign_interfaces(fixture.commands(), fixture.states());
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->update(
                rclcpp::Time(2000000000LL), rclcpp::Duration::from_seconds(0.001)),
            controller_interface::return_type::OK);
  for (const double effort : fixture.effort) {
    EXPECT_DOUBLE_EQ(effort, 0.0);
  }
  ASSERT_EQ(controller->on_cleanup(rclcpp_lifecycle::State()),
            controller_interface::CallbackReturn::SUCCESS);
  EXPECT_TRUE(model->released);
}

}  // namespace
}  // namespace lia_franka_controllers
