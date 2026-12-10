cmake_minimum_required(VERSION 3.16)
project(lia_robot_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch meshes robots ros2_control rviz srdf urdf
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)
install(FILES README.md SHARPA_LICENSE.txt SHARPA_NOTICE.txt DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(description tests/test_description.py)
endif()

ament_package()
