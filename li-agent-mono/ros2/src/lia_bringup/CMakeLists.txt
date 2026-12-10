cmake_minimum_required(VERSION 3.16)
project(lia_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.yaml")
install(FILES ../../fastdds_camera.xml DESTINATION share/${PROJECT_NAME}/config)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_launch test/test_launch.py)
  ament_add_pytest_test(test_supervision test/test_supervision.py)
  ament_add_pytest_test(test_expo_ft test/test_expo_ft.py)
endif()

ament_package()
