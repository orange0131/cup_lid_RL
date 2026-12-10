cmake_minimum_required(VERSION 3.16)
project(lia_moveit)

find_package(ament_cmake REQUIRED)
install(FILES README.md DESTINATION share/${PROJECT_NAME})

install(
  DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(moveit_tests tests)
endif()

ament_package()
