cmake_minimum_required(VERSION 3.16)
project(lia_wuji_description)

find_package(ament_cmake REQUIRED)
set(UPSTREAM "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/wuji_description")
install(DIRECTORY urdf launch rviz DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(FILES README.md "${UPSTREAM}/SOURCE.json" DESTINATION share/${PROJECT_NAME})
install(FILES "${UPSTREAM}/LICENSE" DESTINATION share/${PROJECT_NAME})
install(FILES "${UPSTREAM}/hand2/hand2_beta2/body/urdf/left-ros.urdf" DESTINATION share/${PROJECT_NAME}/upstream RENAME left.urdf)
install(DIRECTORY "${UPSTREAM}/hand2/hand2_beta2/body/meshes/left/" DESTINATION share/${PROJECT_NAME}/meshes/left)
install(FILES "${UPSTREAM}/hand2/hand2_beta2/body/urdf/right-ros.urdf" DESTINATION share/${PROJECT_NAME}/upstream RENAME right.urdf)
install(DIRECTORY "${UPSTREAM}/hand2/hand2_beta2/body/meshes/right/" DESTINATION share/${PROJECT_NAME}/meshes/right)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(description tests/test_wuji_description.py)
endif()
ament_package()
