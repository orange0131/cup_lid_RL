cmake_minimum_required(VERSION 3.16)
project(lia_franka_controllers LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(
    -Wall -Wextra -Wpedantic -Werror
    -Wno-error=deprecated-declarations
    # GCC 12 reports these false positives while instantiating the Humble
    # rclcpp intra-process publisher templates used by rclcpp_action.
    -Wno-error=array-bounds
    -Wno-error=stringop-overflow
  )
endif()

set(PACKAGE_DEPENDENCIES
  control_msgs
  controller_interface
  franka_semantic_components
  geometry_msgs
  hardware_interface
  joint_trajectory_controller
  lia_interfaces
  pluginlib
  rclcpp
  rclcpp_action
  rclcpp_lifecycle
  realtime_tools
  trajectory_msgs
)

find_package(ament_cmake REQUIRED)
find_package(generate_parameter_library REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Franka REQUIRED)
find_package(ruckig REQUIRED)
foreach(dependency IN LISTS PACKAGE_DEPENDENCIES)
  find_package(${dependency} REQUIRED)
endforeach()

generate_parameter_library(gravity_compensation_parameters config/gravity_compensation_parameters.yaml)
generate_parameter_library(joint_impedance_parameters config/joint_impedance_parameters.yaml)
generate_parameter_library(
  joint_trajectory_cartesian_admittance_parameters
  config/joint_trajectory_cartesian_admittance_parameters.yaml
)

add_library(${PROJECT_NAME} SHARED
  src/command_validation.cpp
  src/control_math.cpp
  src/gravity_compensation_controller.cpp
  src/franka_interface_layout.cpp
  src/joint_impedance_controller.cpp
  src/joint_trajectory_cartesian_admittance_controller.cpp
  src/model_access.cpp
)
target_compile_definitions(${PROJECT_NAME} PRIVATE LIA_FRANKA_CONTROLLERS_BUILDING_DLL)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME} PUBLIC
  Eigen3::Eigen
  Franka::Franka
  ruckig::ruckig
  gravity_compensation_parameters
  joint_impedance_parameters
  joint_trajectory_cartesian_admittance_parameters
)
ament_target_dependencies(${PROJECT_NAME} PUBLIC ${PACKAGE_DEPENDENCIES})

pluginlib_export_plugin_description_file(controller_interface lia_franka_controllers.xml)

find_package(kdl_parser REQUIRED)
find_package(orocos_kdl REQUIRED)
find_package(urdf REQUIRED)
add_library(lia_teaching_simulation SHARED src/teaching_simulation_system.cpp)
target_include_directories(lia_teaching_simulation PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
ament_target_dependencies(lia_teaching_simulation hardware_interface geometry_msgs rclcpp pluginlib kdl_parser orocos_kdl urdf)
pluginlib_export_plugin_description_file(hardware_interface teaching_simulation_system.xml)
install(TARGETS lia_teaching_simulation LIBRARY DESTINATION lib)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(FILES README.md DESTINATION share/${PROJECT_NAME})
install(FILES NOTICE.gello LICENSE.gello DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(controller_manager REQUIRED)
  ament_add_gtest(test_shared_primitives test/test_shared_primitives.cpp)
  ament_add_gtest(test_teaching_simulation test/test_teaching_simulation.cpp)
  target_link_libraries(test_teaching_simulation lia_teaching_simulation ${PROJECT_NAME})
  ament_target_dependencies(test_teaching_simulation hardware_interface pluginlib)
  target_include_directories(test_shared_primitives PRIVATE src)
  target_compile_definitions(test_shared_primitives PRIVATE EIGEN_RUNTIME_NO_MALLOC)
  target_link_libraries(test_shared_primitives ${PROJECT_NAME})
  ament_add_gtest(test_command_validation test/test_command_validation.cpp)
  target_link_libraries(test_command_validation ${PROJECT_NAME})
  ament_add_gtest(test_base_controllers test/test_base_controllers.cpp)
  target_include_directories(test_base_controllers PRIVATE src)
  target_link_libraries(test_base_controllers ${PROJECT_NAME})
  ament_add_gtest(test_joint_goal_reference test/test_joint_goal_reference.cpp)
  target_compile_definitions(test_joint_goal_reference PRIVATE EIGEN_RUNTIME_NO_MALLOC)
  target_link_libraries(test_joint_goal_reference ${PROJECT_NAME})
  ament_add_gtest(test_plugin_loading test/test_plugin_loading.cpp)
  target_link_libraries(test_plugin_loading ${PROJECT_NAME})
  ament_target_dependencies(
    test_plugin_loading controller_interface controller_manager hardware_interface pluginlib
  )
  ament_add_gtest(test_combined_controller test/test_combined_controller.cpp)
  target_include_directories(test_combined_controller PRIVATE src)
  target_compile_definitions(test_combined_controller PRIVATE EIGEN_RUNTIME_NO_MALLOC)
  target_link_libraries(test_combined_controller ${PROJECT_NAME})
endif()

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME} lia_teaching_simulation)
ament_export_dependencies(${PACKAGE_DEPENDENCIES})
ament_export_dependencies(Franka Eigen3 generate_parameter_library)
ament_export_dependencies(ruckig)
ament_export_dependencies(kdl_parser orocos_kdl urdf)
ament_package()
