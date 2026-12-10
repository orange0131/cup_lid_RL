cmake_minimum_required(VERSION 3.16)
project(lia_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(action_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vision_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ArmCommand.msg"
  "msg/ArmGoal.msg"
  "msg/ArmControlState.msg"
  "srv/SetArmHold.srv"
  "msg/TeachingState.msg"
  "srv/SetTeachingMode.srv"
  "action/CheckCutCompletion.action"
  "action/EstimateObjectPose.action"
  "action/HandCommand.action"
  "action/SegmentByText.action"
  "action/SegmentInstancesByText.action"
  "action/SkillExecution.action"
  DEPENDENCIES
    action_msgs
    sensor_msgs
    std_msgs
    vision_msgs
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(
    generated_interfaces
    test/test_generated_interfaces.py
  )
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
