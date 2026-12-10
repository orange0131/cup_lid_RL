#ifndef LIA_FRANKA_CONTROLLERS__MODEL_ACCESS_HPP_
#define LIA_FRANKA_CONTROLLERS__MODEL_ACCESS_HPP_

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <franka_semantic_components/franka_robot_model.hpp>
#include <hardware_interface/loaned_state_interface.hpp>

#include "lia_franka_controllers/types.hpp"
#include "lia_franka_controllers/visibility_control.hpp"

namespace lia_franka_controllers {

class LIA_FRANKA_CONTROLLERS_PUBLIC FrankaModelAccess {
 public:
  virtual ~FrankaModelAccess() = default;
  virtual std::array<std::string, 2> interface_names() const = 0;
  virtual void assign(std::vector<hardware_interface::LoanedStateInterface>& interfaces) = 0;
  virtual void release() noexcept = 0;
  virtual std::array<double, kJointCount> coriolis() = 0;
  virtual std::array<double, kCartesianDimension * kJointCount> zero_jacobian() = 0;
};

class LIA_FRANKA_CONTROLLERS_PUBLIC SemanticFrankaModelAccess final
    : public FrankaModelAccess {
 public:
  SemanticFrankaModelAccess(std::string model_interface, std::string state_interface);
  std::array<std::string, 2> interface_names() const override;
  void assign(std::vector<hardware_interface::LoanedStateInterface>& interfaces) override;
  void release() noexcept override;
  std::array<double, kJointCount> coriolis() override;
  std::array<double, kCartesianDimension * kJointCount> zero_jacobian() override;

 private:
  std::array<std::string, 2> names_;
  franka_semantic_components::FrankaRobotModel model_;
};

}  // namespace lia_franka_controllers

#endif  // LIA_FRANKA_CONTROLLERS__MODEL_ACCESS_HPP_
