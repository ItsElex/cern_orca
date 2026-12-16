#include "OrcaHand/OrcaHand.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace crf {
namespace actuators {
namespace orcahand {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

OrcaHandConfig defaultORCAHandV2Config() {
    OrcaHandConfig c;
    // name, id, ROM min/max deg, motor travel deg, zero tick, dir, flipped, open, closed
    c.joints = {
        {"wrist",      1,  -64.46, 38.51,  156.18, 0, 1, false, 0.0, 0.0},
        {"thumb_cmc",  17, -40.86, 29.43,  59.0,   0, 1, false, 0.0, 0.0},
        {"thumb_abd",  14, -14.72, 53.97,  56.0,   0, 1, false, 0.0, 40.0},
        {"thumb_mcp",  15, -21.26, 103.93, 115.0,  0, 1, false, 0.0, 90.0},
        {"thumb_dip",  16, -12.57, 106.29, 99.0,   0, 1, false, 0.0, 90.0},
        {"index_abd",  4,  -22.07, 28.64,  43.0,   0, 1, true,  0.0, 0.0},
        {"index_mcp",  3,  -22.75, 103.69, 122.0,  0, 1, false, 0.0, 90.0},
        {"index_pip",  2,  -9.01,  106.43, 100.0,  0, 1, false, 0.0, 90.0},
        {"middle_abd", 5,  -28.6,  24.72,  45.0,   0, 1, true,  0.0, 0.0},
        {"middle_mcp", 10, -24.91, 100.0,  129.0,  0, 1, false, 0.0, 90.0},
        {"middle_pip", 9,  -12.5,  106.93, 101.0,  0, 1, false, 0.0, 90.0},
        {"ring_abd",   6,  -27.31, 21.48,  44.0,   0, 1, true,  0.0, 0.0},
        {"ring_mcp",   7,  -23.74, 101.55, 128.0,  0, 1, false, 0.0, 90.0},
        {"ring_pip",   8,  -12.8,  104.21, 101.0,  0, 1, false, 0.0, 90.0},
        {"pinky_abd",  13, -30.86, 27.76,  50.0,   0, 1, true,  0.0, 0.0},
        {"pinky_mcp",  12, -21.4,  100.76, 110.0,  0, 1, false, 0.0, 90.0},
        {"pinky_pip",  11, -12.62, 108.4,  97.0,   0, 1, false, 0.0, 90.0},
    };
    return c;
}

OrcaHand::OrcaHand(std::shared_ptr<IDynamixelBus> bus, OrcaHandConfig config) :
    bus_(std::move(bus)),
    config_(std::move(config)),
    initialized_(false),
    goalTicks_(config_.joints.size(), 0) {
}

OrcaHand::~OrcaHand() {
    deinitialize();
}

double OrcaHand::currentCapMa() const {
    if (!std::isfinite(config_.maxCurrentMa) || config_.maxCurrentMa < 0.0) return kHardMaxCurrentMa;
    return std::min(config_.maxCurrentMa, kHardMaxCurrentMa);
}

int OrcaHand::jointIndex(const std::string& name) const {
    for (size_t i = 0; i < config_.joints.size(); i++) {
        if (config_.joints[i].name == name) return static_cast<int>(i);
    }
    return -1;
}

bool OrcaHand::isWrist(const JointConfig& joint) const {
    return joint.name == "wrist";
}

int32_t OrcaHand::degToTicks(const JointConfig& joint, double deg) const {
    double ticksPerDeg = joint.motorTravelDeg / (joint.romMaxDeg - joint.romMinDeg) * kTicksPerRev / 360.0;
    return joint.motorZeroTick +
        joint.motorDir * static_cast<int32_t>(std::lround((deg - joint.romMinDeg) * ticksPerDeg));
}

double OrcaHand::ticksToDeg(const JointConfig& joint, int32_t ticks) const {
    double ticksPerDeg = joint.motorTravelDeg / (joint.romMaxDeg - joint.romMinDeg) * kTicksPerRev / 360.0;
    return joint.romMinDeg + joint.motorDir * (ticks - joint.motorZeroTick) / ticksPerDeg;
}

bool OrcaHand::readPresentTicks(std::vector<int32_t>* ticks) {
    ticks->assign(config_.joints.size(), 0);
    for (size_t i = 0; i < config_.joints.size(); i++) {
        uint32_t raw = 0;
        if (!bus_->read4Byte(config_.joints[i].id, kAddrPresentPosition, &raw)) return false;
        (*ticks)[i] = static_cast<int32_t>(raw);
    }
    return true;
}

bool OrcaHand::writeGoals() {
    std::vector<std::pair<uint8_t, int32_t>> goals;
    goals.reserve(config_.joints.size());
    for (size_t i = 0; i < config_.joints.size(); i++) {
        goals.emplace_back(config_.joints[i].id, goalTicks_[i]);
    }
    return bus_->syncWriteGoalPosition(goals);
}

bool OrcaHand::torqueOffAll() {
    bool ok = true;
    for (const auto& joint : config_.joints) {
        ok = bus_->write1Byte(joint.id, kAddrTorqueEnable, 0) && ok;
    }
    return ok;
}

bool OrcaHand::initialize() {
    if (initialized_) return true;
    // Safety lock: uncalibrated zero ticks would command arbitrary motor positions.
    if (!bus_ || !config_.calibrated || config_.joints.empty()) return false;
    for (const auto& joint : config_.joints) {
        if (!(joint.romMaxDeg > joint.romMinDeg) || !(joint.motorTravelDeg > 0.0) ||
            (joint.motorDir != 1 && joint.motorDir != -1)) return false;
    }
    if (!bus_->open()) return false;

    double startCurrent = std::clamp(config_.defaultCurrentMa, 0.0, currentCapMa());
    if (!std::isfinite(startCurrent)) startCurrent = 0.0;
    bool ok = true;
    // Operating Mode is EEPROM: torque must be off while writing it.
    for (const auto& joint : config_.joints) {
        ok = ok && bus_->write1Byte(joint.id, kAddrTorqueEnable, 0);
        if (isWrist(joint)) {
            ok = ok && bus_->write1Byte(joint.id, kAddrOperatingMode, kModeExtendedPosition);
        } else {
            ok = ok && bus_->write1Byte(joint.id, kAddrOperatingMode, kModeCurrentBasedPosition);
            ok = ok && bus_->write2Byte(joint.id, kAddrGoalCurrent,
                static_cast<uint16_t>(std::lround(startCurrent)));
        }
    }
    // Hold where the hand is now, so enabling torque causes no jump.
    std::vector<int32_t> present;
    ok = ok && readPresentTicks(&present);
    if (ok) goalTicks_ = present;
    ok = ok && writeGoals();
    for (const auto& joint : config_.joints) {
        ok = ok && bus_->write1Byte(joint.id, kAddrTorqueEnable, 1);
    }
    if (!ok) {
        torqueOffAll();
        bus_->close();
        return false;
    }
    initialized_ = true;
    return true;
}

bool OrcaHand::deinitialize() {
    if (!initialized_) return true;
    bool ok = torqueOffAll();
    ok = bus_->close() && ok;
    initialized_ = false;
    return ok;
}

bool OrcaHand::setCurrentLimitsMa(const std::map<std::string, double>& currentsMa) {
    if (!initialized_) return false;
    std::vector<std::pair<uint8_t, uint16_t>> writes;
    for (const auto& kv : currentsMa) {
        int i = jointIndex(kv.first);
        if (i < 0 || isWrist(config_.joints[i])) return false;
        if (!std::isfinite(kv.second) || kv.second < 0.0) return false;
        double ma = std::min(kv.second, currentCapMa());
        writes.emplace_back(config_.joints[i].id, static_cast<uint16_t>(std::lround(ma)));
    }
    bool ok = true;
    for (const auto& w : writes) {
        ok = bus_->write2Byte(w.first, kAddrGoalCurrent, w.second) && ok;
    }
    return ok;
}

bool OrcaHand::setJointPositionsRealDeg(const std::map<std::string, double>& qDeg) {
    if (!initialized_) return false;
    std::vector<int32_t> next = goalTicks_;
    for (const auto& kv : qDeg) {
        int i = jointIndex(kv.first);
        if (i < 0 || !std::isfinite(kv.second)) return false;
        const JointConfig& joint = config_.joints[i];
        next[i] = degToTicks(joint, std::clamp(kv.second, joint.romMinDeg, joint.romMaxDeg));
    }
    goalTicks_ = next;
    return writeGoals();
}

bool OrcaHand::setJointPositionsSimRad(const std::map<std::string, double>& qRad) {
    std::map<std::string, double> qDeg;
    for (const auto& kv : qRad) {
        int i = jointIndex(kv.first);
        if (i < 0) return false;
        double sign = config_.joints[i].flippedAbduction ? -1.0 : 1.0;
        qDeg[kv.first] = sign * kv.second * 180.0 / kPi;
    }
    return setJointPositionsRealDeg(qDeg);
}

bool OrcaHand::setPercentagePos(float percentage) {
    if (!std::isfinite(percentage) || percentage < 0.0f || percentage > 100.0f) return false;
    std::map<std::string, double> qDeg;
    double t = percentage / 100.0;
    for (const auto& joint : config_.joints) {
        if (isWrist(joint)) continue;
        qDeg[joint.name] = joint.graspOpenDeg + t * (joint.graspClosedDeg - joint.graspOpenDeg);
    }
    return setJointPositionsRealDeg(qDeg);
}

std::optional<std::map<std::string, double>> OrcaHand::getJointPositionsRealDeg() {
    if (!initialized_) return std::nullopt;
    std::vector<int32_t> present;
    if (!readPresentTicks(&present)) return std::nullopt;
    std::map<std::string, double> qDeg;
    for (size_t i = 0; i < config_.joints.size(); i++) {
        qDeg[config_.joints[i].name] = ticksToDeg(config_.joints[i], present[i]);
    }
    return qDeg;
}

bool OrcaHand::stop() {
    if (!initialized_) return false;
    std::vector<int32_t> present;
    if (readPresentTicks(&present)) {
        goalTicks_ = present;
        if (writeGoals()) return true;
    }
    torqueOffAll();
    return false;
}

}  // namespace orcahand
}  // namespace actuators
}  // namespace crf
