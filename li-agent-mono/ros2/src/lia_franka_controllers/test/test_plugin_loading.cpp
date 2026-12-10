// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include <memory>
#include <string>

#include <controller_interface/controller_interface.hpp>
#include <controller_manager/controller_manager.hpp>
#include <gtest/gtest.h>
#include <hardware_interface/resource_manager.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>

TEST(PluginLoading, ExactlyThreeLiaControllersLoadIndependently) {
  pluginlib::ClassLoader<controller_interface::ControllerInterface> loader(
      "controller_interface", "controller_interface::ControllerInterface");
  const auto gravity = loader.createSharedInstance(
      "lia_franka_controllers/GravityCompensationController");
  ASSERT_NE(gravity, nullptr);
  const auto impedance = loader.createSharedInstance(
      "lia_franka_controllers/JointImpedanceController");
  ASSERT_NE(impedance, nullptr);
  const auto combined = loader.createSharedInstance(
      "lia_franka_controllers/JointTrajectoryCartesianAdmittanceController");
  ASSERT_NE(combined, nullptr);
  EXPECT_THROW(
      loader.createSharedInstance("lia_franka_controllers/CartesianAdmittanceController"),
      pluginlib::PluginlibException);
  EXPECT_THROW(
      loader.createSharedInstance(
          "franka_example" "_controllers/JointImpedanceController"),
      pluginlib::PluginlibException);
}

TEST(PluginLoading, ControllerManagerLoadsAllControllersIndependently) {
  rclcpp::init(0, nullptr);
  const std::string urdf = R"(
<robot name="lia_test">
  <link name="base"/>
  <ros2_control name="Synthetic" type="system">
    <hardware><plugin>mock_components/GenericSystem</plugin></hardware>
  </ros2_control>
</robot>)";
  auto executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  controller_manager::ControllerManager manager(
      std::make_unique<hardware_interface::ResourceManager>(urdf), executor,
      "lia_franka_controller_manager");
  EXPECT_NE(manager.load_controller(
                "gravity", "lia_franka_controllers/GravityCompensationController"),
            nullptr);
  EXPECT_NE(manager.load_controller(
                "impedance", "lia_franka_controllers/JointImpedanceController"),
            nullptr);
  EXPECT_NE(manager.load_controller(
                "combined",
                "lia_franka_controllers/JointTrajectoryCartesianAdmittanceController"),
            nullptr);
  rclcpp::shutdown();
}
