#pragma once

/*
 * ORCA Hand v2.1 driver (16x XC330-T288-T fingers + 1x XC430-T240BB-T wrist),
 * Dynamixel Protocol 2.0. Mirrors config/ORCAHandV2.json.
 *
 * Conventions:
 *  - "Real deg"  = orca_core hardware joint angles in degrees (ROM_DEG frame).
 *  - "Sim rad"   = MuJoCo joint angles in radians. Real = deg(Sim), with the sign
 *                  flipped on index/middle/ring/pinky_abd (vendor/skill/real.py:to_real).
 *  - Fingers run Mode 5 (current-based position), wrist runs Mode 4 (extended
 *    position; the XC430 has no Goal Current register, it is PWM-limited).
 *  - Goal Current is hard-capped at 880 mA; joint goals are clamped to ROM_DEG.
 *  - initialize() refuses to run unless the config is marked calibrated.
 */

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "OrcaHand/IDynamixelBus.hpp"

namespace crf {
namespace actuators {
namespace orcahand {

// Protocol 2.0 control table (XC330 / XC430).
constexpr uint16_t kAddrOperatingMode = 11;
constexpr uint16_t kAddrTorqueEnable = 64;
constexpr uint16_t kAddrGoalCurrent = 102;
constexpr uint16_t kAddrGoalPosition = 116;
constexpr uint16_t kAddrPresentCurrent = 126;
constexpr uint16_t kAddrPresentPosition = 132;

constexpr uint8_t kModeExtendedPosition = 4;
constexpr uint8_t kModeCurrentBasedPosition = 5;

constexpr double kHardMaxCurrentMa = 880.0;
constexpr double kTicksPerRev = 4096.0;

struct JointConfig {
    std::string name;
    uint8_t id;
    double romMinDeg;
    double romMaxDeg;
    double motorTravelDeg;   // motor shaft travel across the full ROM
    int32_t motorZeroTick;   // motor tick at romMinDeg (from calibration)
    int motorDir;            // +1 / -1
    bool flippedAbduction;   // sim -> real sign flip
    double graspOpenDeg;     // setPercentagePos(0)
    double graspClosedDeg;   // setPercentagePos(100)
};

struct OrcaHandConfig {
    bool calibrated = false;
    double maxCurrentMa = kHardMaxCurrentMa;  // can only lower the hard cap
    double defaultCurrentMa = 300.0;
    std::vector<JointConfig> joints;
};

// Compiled-in copy of config/ORCAHandV2.json (calibrated = false).
OrcaHandConfig defaultORCAHandV2Config();

class OrcaHand {
 public:
    OrcaHand(std::shared_ptr<IDynamixelBus> bus, OrcaHandConfig config);
    ~OrcaHand();

    OrcaHand(const OrcaHand&) = delete;
    OrcaHand& operator=(const OrcaHand&) = delete;

    bool initialize();
    bool deinitialize();

    // Finger joints only (wrist has no Goal Current). Values clamped to [0, cap].
    bool setCurrentLimitsMa(const std::map<std::string, double>& currentsMa);

    bool setJointPositionsSimRad(const std::map<std::string, double>& qRad);
    bool setJointPositionsRealDeg(const std::map<std::string, double>& qDeg);

    // IGripper-style grasp: 0 = open, 100 = closed. Wrist is not moved.
    bool setPercentagePos(float percentage);

    std::optional<std::map<std::string, double>> getJointPositionsRealDeg();

    // Hold present position; if that fails, disable torque.
    bool stop();

    double currentCapMa() const;

 private:
    std::shared_ptr<IDynamixelBus> bus_;
    OrcaHandConfig config_;
    bool initialized_;
    std::vector<int32_t> goalTicks_;

    int jointIndex(const std::string& name) const;
    bool isWrist(const JointConfig& joint) const;
    int32_t degToTicks(const JointConfig& joint, double deg) const;
    double ticksToDeg(const JointConfig& joint, int32_t ticks) const;
    bool readPresentTicks(std::vector<int32_t>* ticks);
    bool writeGoals();
    bool torqueOffAll();
};

}  // namespace orcahand
}  // namespace actuators
}  // namespace crf
