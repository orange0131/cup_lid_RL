#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <sstream>
#include <thread>

#include <gtest/gtest.h>
#include <hardware_interface/component_parser.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <pluginlib/class_loader.hpp>
#include "lia_franka_controllers/teaching_simulation_system.hpp"
#include "lia_franka_controllers/gravity_compensation_controller.hpp"

namespace lia_franka_controllers {
namespace {

hardware_interface::HardwareInfo configuration() {
  std::ostringstream xml;
  xml << "<robot name='sim'><link name='base'/>";
  for (int i = 1; i <= 7; ++i) {
    xml << "<link name='link" << i << "'/><joint name='left_fr3v2_joint" << i
        << "' type='revolute'><parent link='" << (i == 1 ? "base" : "link" + std::to_string(i-1))
        << "'/><child link='link" << i << "'/><origin xyz='.1 0 0'/><axis xyz='0 0 1'/>"
        << "<limit lower='-2' upper='2' effort='40' velocity='2'/></joint>";
  }
  xml << "<ros2_control name='left_sim' type='system'><hardware>"
      << "<plugin>lia_franka_controllers/TeachingSimulationSystem</plugin>"
      << "<param name='arm_prefix'>left</param><param name='base_frame'>base</param>"
      << "<param name='wrench_frame'>link7</param><param name='joint_inertia'>1</param>"
      << "<param name='joint_damping'>4</param></hardware>";
  for (int i = 1; i <= 7; ++i) {
    xml << "<joint name='left_fr3v2_joint" << i << "'><command_interface name='effort'/>"
        << "<state_interface name='position'><param name='initial_value'>.2</param></state_interface>"
        << "<state_interface name='velocity'/><state_interface name='effort'/></joint>";
  }
  xml << "<sensor name='left_fr3v2_tcp'>";
  for (const auto* field : {"force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"}) {
    xml << "<state_interface name='" << field << "'/>";
  }
  xml << "</sensor></ros2_control></robot>";
  return hardware_interface::parse_control_resources_from_urdf(xml.str()).at(0);
}

class SimulationTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    setenv("LIA_TEACHING_SIMULATION", "1", 1);
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    rclcpp::init(0, nullptr);
  }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
};

TEST_F(SimulationTest, RequiresExplicitSimulationAndLoopbackBeforeCreatingEndpoints) {
  unsetenv("LIA_TEACHING_SIMULATION");
  TeachingSimulationSystem denied;
  EXPECT_EQ(denied.on_init(configuration()), hardware_interface::CallbackReturn::ERROR);
  setenv("LIA_TEACHING_SIMULATION", "1", 1);
  setenv("ROS_LOCALHOST_ONLY", "0", 1);
  TeachingSimulationSystem networked;
  EXPECT_EQ(networked.on_init(configuration()), hardware_interface::CallbackReturn::ERROR);
  setenv("ROS_LOCALHOST_ONLY", "1", 1);
}

TEST_F(SimulationTest, PluginIntegratesEffortInsteadOfMirroringCommands) {
  pluginlib::ClassLoader<hardware_interface::SystemInterface> loader("hardware_interface", "hardware_interface::SystemInterface");
  auto plant = loader.createSharedInstance("lia_franka_controllers/TeachingSimulationSystem");
  ASSERT_EQ(plant->on_init(configuration()), hardware_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(plant->on_activate(rclcpp_lifecycle::State()), hardware_interface::CallbackReturn::SUCCESS);
  auto commands = plant->export_command_interfaces();
  auto state = plant->export_state_interfaces();
  ASSERT_EQ(commands.size(), 7U);
  ASSERT_EQ(state.size(), 27U);
  const auto period = rclcpp::Duration::from_seconds(.001);
  commands[0].set_value(1.0);
  for (int i = 0; i < 100; ++i) {
    ASSERT_EQ(plant->write(rclcpp::Time(i+1), period), hardware_interface::return_type::OK);
    ASSERT_EQ(plant->read(rclcpp::Time(i+1), period), hardware_interface::return_type::OK);
  }
  EXPECT_GT(state[0].get_value(), .2);
  EXPECT_LT(state[0].get_value(), .21);
  EXPECT_GT(state[1].get_value(), 0.0);
  EXPECT_DOUBLE_EQ(state[3].get_value(), .2);
  commands[0].set_value(std::numeric_limits<double>::quiet_NaN());
  EXPECT_EQ(plant->write(rclcpp::Time(101), period), hardware_interface::return_type::ERROR);
  EXPECT_DOUBLE_EQ(state[2].get_value(), 0.0);
  EXPECT_EQ(plant->read(rclcpp::Time(102), rclcpp::Duration::from_seconds(.2)), hardware_interface::return_type::ERROR);
}

TEST_F(SimulationTest, ActualHoldControllerStabilizesTheEffortPlant) {
  TeachingSimulationSystem plant;
  ASSERT_EQ(plant.on_init(configuration()), hardware_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(plant.on_activate(rclcpp_lifecycle::State()), hardware_interface::CallbackReturn::SUCCESS);
  auto commands = plant.export_command_interfaces();
  auto states = plant.export_state_interfaces();
  auto hold = std::make_shared<GravityCompensationController>();
  ASSERT_EQ(hold->init("sim_hold"), controller_interface::return_type::OK);
  hold->get_node()->set_parameter(rclcpp::Parameter("robot_type", "fr3v2"));
  hold->get_node()->set_parameter(rclcpp::Parameter("arm_prefix", "left"));
  hold->get_node()->set_parameter(rclcpp::Parameter("start_in_hold", true));
  ASSERT_EQ(hold->on_configure(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  std::vector<hardware_interface::LoanedCommandInterface> command_handles;
  for (auto& value : commands) command_handles.emplace_back(value);
  std::vector<hardware_interface::LoanedStateInterface> state_handles;
  for (const auto& name : hold->state_interface_configuration().names) {
    auto found = std::find_if(states.begin(), states.end(), [&](const auto& value) { return value.get_name() == name; });
    ASSERT_NE(found, states.end());
    state_handles.emplace_back(*found);
  }
  hold->assign_interfaces(std::move(command_handles), std::move(state_handles));
  ASSERT_EQ(hold->on_activate(rclcpp_lifecycle::State()), controller_interface::CallbackReturn::SUCCESS);
  const auto period = rclcpp::Duration::from_seconds(.001);
  commands[0].set_value(10.0);
  plant.write(rclcpp::Time(1), period);
  for (int i = 0; i < 50; ++i) plant.read(rclcpp::Time(i+1), period);
  ASSERT_GT(states[0].get_value(), .205);
  for (int i = 51; i < 3000; ++i) {
    ASSERT_EQ(hold->update(rclcpp::Time(i), period), controller_interface::return_type::OK);
    ASSERT_EQ(plant.write(rclcpp::Time(i), period), hardware_interface::return_type::OK);
    ASSERT_EQ(plant.read(rclcpp::Time(i), period), hardware_interface::return_type::OK);
  }
  EXPECT_NEAR(states[0].get_value(), .2, .001);
  EXPECT_NEAR(states[1].get_value(), 0., .001);
  hold->on_deactivate(rclcpp_lifecycle::State());
  hold->release_interfaces();
}

TEST_F(SimulationTest, RejectsWrongKinematicChainAndInvalidInertia) {
  auto config = configuration();
  config.hardware_parameters["joint_inertia"] = "nan";
  TeachingSimulationSystem invalid;
  EXPECT_EQ(invalid.on_init(config), hardware_interface::CallbackReturn::ERROR);
  config = configuration();
  config.hardware_parameters["wrench_frame"] = "link6";
  TeachingSimulationSystem short_chain;
  EXPECT_EQ(short_chain.on_init(config), hardware_interface::CallbackReturn::ERROR);
}

TEST_F(SimulationTest, AppliedTcpForceUsesKinematicsAndExpiresWhenPublisherStops) {
  TeachingSimulationSystem plant;
  ASSERT_EQ(plant.on_init(configuration()), hardware_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(plant.on_activate(rclcpp_lifecycle::State()), hardware_interface::CallbackReturn::SUCCESS);
  auto state = plant.export_state_interfaces();
  auto source = std::make_shared<rclcpp::Node>("sim_force_test");
  auto publisher = source->create_publisher<geometry_msgs::msg::WrenchStamped>("/lia/simulation/left/applied_wrench", 1);
  geometry_msgs::msg::WrenchStamped message;
  message.header.frame_id = "link7";
  message.wrench.force.y = 1.0;
  const auto period = rclcpp::Duration::from_seconds(.001);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (state[22].get_value() != 1.0 && std::chrono::steady_clock::now() < deadline) {
    message.header.stamp = source->now();
    publisher->publish(message);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_EQ(plant.read(source->now(), period), hardware_interface::return_type::OK);
  }
  ASSERT_DOUBLE_EQ(state[22].get_value(), 1.0);
  for (int i = 0; i < 20; ++i) plant.read(source->now(), period);
  EXPECT_GT(state[0].get_value(), .2);
  EXPECT_DOUBLE_EQ(state[18].get_value(), .2);  // Last joint axis passes through the force point.
  ASSERT_EQ(plant.read(source->now() + rclcpp::Duration::from_seconds(.3), period), hardware_interface::return_type::OK);
  EXPECT_DOUBLE_EQ(state[22].get_value(), 0.0);
}

}  // namespace
}  // namespace lia_franka_controllers
