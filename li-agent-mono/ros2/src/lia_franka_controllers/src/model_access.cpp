// Copyright 2026 Lia maintainers
// Licensed under the Apache License, Version 2.0.

#include "lia_franka_controllers/model_access.hpp"

#include <franka/model.h>

namespace lia_franka_controllers {

SemanticFrankaModelAccess::SemanticFrankaModelAccess(
    std::string model_interface, std::string state_interface)
    : names_{std::move(model_interface), std::move(state_interface)},
      model_(names_[0], names_[1]) {}

std::array<std::string, 2> SemanticFrankaModelAccess::interface_names() const { return names_; }

void SemanticFrankaModelAccess::assign(
    std::vector<hardware_interface::LoanedStateInterface>& interfaces) {
  model_.assign_loaned_state_interfaces(interfaces);
}

void SemanticFrankaModelAccess::release() noexcept { model_.release_interfaces(); }

std::array<double, kJointCount> SemanticFrankaModelAccess::coriolis() {
  return model_.getCoriolisForceVector();
}

std::array<double, kCartesianDimension * kJointCount>
SemanticFrankaModelAccess::zero_jacobian() {
  return model_.getZeroJacobian(franka::Frame::kEndEffector);
}

}  // namespace lia_franka_controllers
