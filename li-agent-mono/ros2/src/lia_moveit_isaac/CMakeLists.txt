cmake_minimum_required(VERSION 3.16)
project(lia_moveit_isaac)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE)
install(FILES README.md DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/initialize-scene scripts/check-ready DESTINATION lib/${PROJECT_NAME})

# The canonical simulator resources moved into its independently packaged module.
# Preserve conf -> ../assets references in the installed compatibility deployment.
set(LIA_SIM "${CMAKE_CURRENT_SOURCE_DIR}/../../../lia-sim/src/lia_sim")
install(DIRECTORY "${LIA_SIM}/conf" "${LIA_SIM}/assets"
  DESTINATION share/${PROJECT_NAME}/lia_sim PATTERN "__pycache__" EXCLUDE)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(isaac_moveit_tests tests)
endif()
ament_package()
