// Copyright (c) 2025 Franka Robotics GmbH
// Licensed under the Apache License, Version 2.0.

#ifndef LIA_FRANKA_CONTROLLERS__GELLO_CONTROL_HPP_
#define LIA_FRANKA_CONTROLLERS__GELLO_CONTROL_HPP_

#include "lia_franka_controllers/types.hpp"

namespace lia_franka_controllers {

inline JointVector gello_torque(const JointVector& goal, const JointVector& q,
                               const JointVector& dq, const JointVector& k,
                               const JointVector& d, double alpha,
                               JointVector& dq_filtered) noexcept {
  dq_filtered = (1 - alpha) * dq_filtered + alpha * dq;
  return k.cwiseProduct(goal - q) + d.cwiseProduct(-dq_filtered);
}

}  // namespace lia_franka_controllers
#endif
