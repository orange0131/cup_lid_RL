#ifndef LIA_FRANKA_CONTROLLERS__VISIBILITY_CONTROL_HPP_
#define LIA_FRANKA_CONTROLLERS__VISIBILITY_CONTROL_HPP_

#if defined _WIN32 || defined __CYGWIN__
  #ifdef __GNUC__
    #define LIA_FRANKA_CONTROLLERS_EXPORT __attribute__((dllexport))
    #define LIA_FRANKA_CONTROLLERS_IMPORT __attribute__((dllimport))
  #else
    #define LIA_FRANKA_CONTROLLERS_EXPORT __declspec(dllexport)
    #define LIA_FRANKA_CONTROLLERS_IMPORT __declspec(dllimport)
  #endif
  #ifdef LIA_FRANKA_CONTROLLERS_BUILDING_DLL
    #define LIA_FRANKA_CONTROLLERS_PUBLIC LIA_FRANKA_CONTROLLERS_EXPORT
  #else
    #define LIA_FRANKA_CONTROLLERS_PUBLIC LIA_FRANKA_CONTROLLERS_IMPORT
  #endif
#else
  #define LIA_FRANKA_CONTROLLERS_PUBLIC __attribute__((visibility("default")))
#endif

#endif  // LIA_FRANKA_CONTROLLERS__VISIBILITY_CONTROL_HPP_
