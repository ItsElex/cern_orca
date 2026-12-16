// Zero-dependency unit test for OrcaHand using an in-memory Protocol 2.0 mock bus.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "OrcaHand/OrcaHand.hpp"

using crf::actuators::orcahand::IDynamixelBus;
using crf::actuators::orcahand::OrcaHand;
using crf::actuators::orcahand::OrcaHandConfig;
using crf::actuators::orcahand::defaultORCAHandV2Config;
namespace oh = crf::actuators::orcahand;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; } \
} while (0)

class MockDynamixelBus : public IDynamixelBus {
 public:
    struct Op { std::string kind; uint8_t id; uint16_t addr; uint32_t value; };

    bool isOpen = false;
    bool failReads = false;
    std::map<uint32_t, uint32_t> regs;
    std::vector<Op> log;

    static uint32_t key(uint8_t id, uint16_t addr) { return (static_cast<uint32_t>(id) << 16) | addr; }
    uint32_t reg(uint8_t id, uint16_t addr) const {
        auto it = regs.find(key(id, addr));
        return it == regs.end() ? 0xDEADBEEF : it->second;
    }
    int32_t goal(uint8_t id) const { return static_cast<int32_t>(reg(id, oh::kAddrGoalPosition)); }

    bool open() override { isOpen = true; return true; }
    bool close() override { isOpen = false; return true; }
    bool write1Byte(uint8_t id, uint16_t a, uint8_t v) override { return write("w1", id, a, v); }
    bool write2Byte(uint8_t id, uint16_t a, uint16_t v) override { return write("w2", id, a, v); }
    bool write4Byte(uint8_t id, uint16_t a, uint32_t v) override { return write("w4", id, a, v); }
    bool read2Byte(uint8_t id, uint16_t a, uint16_t* v) override {
        if (!isOpen || failReads) return false;
        *v = static_cast<uint16_t>(regs[key(id, a)]);
        return true;
    }
    bool read4Byte(uint8_t id, uint16_t a, uint32_t* v) override {
        if (!isOpen || failReads) return false;
        *v = regs[key(id, a)];
        return true;
    }
    bool syncWriteGoalPosition(const std::vector<std::pair<uint8_t, int32_t>>& goals) override {
        if (!isOpen) return false;
        for (const auto& g : goals) write("sync", g.first, oh::kAddrGoalPosition, static_cast<uint32_t>(g.second));
        return true;
    }

 private:
    bool write(const char* kind, uint8_t id, uint16_t a, uint32_t v) {
        if (!isOpen) return false;
        regs[key(id, a)] = v;
        log.push_back({kind, id, a, v});
        return true;
    }
};

static OrcaHandConfig calibratedConfig() {
    OrcaHandConfig c = defaultORCAHandV2Config();
    c.calibrated = true;
    return c;
}

static const oh::JointConfig& joint(const OrcaHandConfig& c, const char* name) {
    for (const auto& j : c.joints) if (j.name == name) return j;
    std::cerr << "no joint " << name << "\n";
    std::abort();
}

// Independent re-derivation of joint deg -> motor tick (zero tick 0, dir +1).
static int32_t expectedTicks(const oh::JointConfig& j, double deg) {
    const double ticksPerJointDeg = j.motorTravelDeg / (j.romMaxDeg - j.romMinDeg) * 4096.0 / 360.0;
    return static_cast<int32_t>(std::lround((deg - j.romMinDeg) * ticksPerJointDeg));
}

static void testConfigMatchesJson() {
    OrcaHandConfig c = defaultORCAHandV2Config();
    CHECK(c.joints.size() == 17);
    CHECK(!c.calibrated);
    CHECK(c.maxCurrentMa == 880.0);
    CHECK(joint(c, "wrist").id == 1);
    CHECK(joint(c, "thumb_cmc").id == 17);
    CHECK(joint(c, "index_pip").id == 2);
    int flipped = 0;
    for (const auto& j : c.joints) flipped += j.flippedAbduction;
    CHECK(flipped == 4);
    CHECK(joint(c, "index_abd").flippedAbduction && joint(c, "middle_abd").flippedAbduction &&
          joint(c, "ring_abd").flippedAbduction && joint(c, "pinky_abd").flippedAbduction);
    CHECK(!joint(c, "thumb_abd").flippedAbduction);
}

static void testInitialize() {
    auto bus = std::make_shared<MockDynamixelBus>();
    {
        OrcaHand uncal(bus, defaultORCAHandV2Config());
        CHECK(!uncal.initialize());          // safety lock: not calibrated
        CHECK(bus->log.empty());
    }
    OrcaHandConfig c = calibratedConfig();
    for (const auto& j : c.joints) bus->regs[MockDynamixelBus::key(j.id, oh::kAddrPresentPosition)] = 100u + j.id;
    OrcaHand hand(bus, c);
    CHECK(hand.initialize());
    CHECK(bus->isOpen);
    for (const auto& j : c.joints) {
        bool wrist = j.name == "wrist";
        CHECK(bus->reg(j.id, oh::kAddrOperatingMode) == (wrist ? 4u : 5u));
        CHECK(bus->reg(j.id, oh::kAddrTorqueEnable) == 1u);
        CHECK(bus->goal(j.id) == static_cast<int32_t>(100 + j.id));  // holds present: no jump
        if (wrist) CHECK(bus->reg(j.id, oh::kAddrGoalCurrent) == 0xDEADBEEF);
        else CHECK(bus->reg(j.id, oh::kAddrGoalCurrent) == 300u);
    }
    // Every mode write happens before any torque enable.
    size_t lastMode = 0, firstTorqueOn = bus->log.size();
    for (size_t i = 0; i < bus->log.size(); i++) {
        const auto& op = bus->log[i];
        if (op.addr == oh::kAddrOperatingMode) lastMode = i;
        if (op.addr == oh::kAddrTorqueEnable && op.value == 1 && i < firstTorqueOn) firstTorqueOn = i;
    }
    CHECK(lastMode < firstTorqueOn);
}

static void testInitializeFailureTorquesOff() {
    auto bus = std::make_shared<MockDynamixelBus>();
    bus->failReads = true;
    OrcaHandConfig c = calibratedConfig();
    OrcaHand hand(bus, c);
    CHECK(!hand.initialize());
    CHECK(!bus->isOpen);
    for (const auto& j : c.joints) CHECK(bus->reg(j.id, oh::kAddrTorqueEnable) != 1u);
}

static void testCurrentCap() {
    auto bus = std::make_shared<MockDynamixelBus>();
    OrcaHandConfig c = calibratedConfig();
    c.maxCurrentMa = 1000.0;   // config cannot raise the hard cap
    c.defaultCurrentMa = 2000.0;
    OrcaHand hand(bus, c);
    CHECK(hand.currentCapMa() == 880.0);
    CHECK(hand.initialize());
    uint8_t mcp = joint(c, "index_mcp").id, pip = joint(c, "index_pip").id;
    CHECK(bus->reg(mcp, oh::kAddrGoalCurrent) == 880u);
    CHECK(hand.setCurrentLimitsMa({{"index_mcp", 1500.0}, {"index_pip", 500.0}}));
    CHECK(bus->reg(mcp, oh::kAddrGoalCurrent) == 880u);
    CHECK(bus->reg(pip, oh::kAddrGoalCurrent) == 500u);
    CHECK(!hand.setCurrentLimitsMa({{"wrist", 100.0}}));        // XC430: no Goal Current
    CHECK(!hand.setCurrentLimitsMa({{"index_pip", -1.0}}));
    CHECK(!hand.setCurrentLimitsMa({{"index_pip", NAN}}));
    CHECK(!hand.setCurrentLimitsMa({{"index_pip", 100.0}, {"bogus", 1.0}}));
    CHECK(bus->reg(pip, oh::kAddrGoalCurrent) == 500u);         // rejected batches write nothing
}

static void testAbductionFlipAndReadback() {
    auto bus = std::make_shared<MockDynamixelBus>();
    OrcaHandConfig c = calibratedConfig();
    OrcaHand hand(bus, c);
    CHECK(hand.initialize());
    const double q = 0.2;  // rad
    const double qDeg = q * 180.0 / 3.14159265358979323846;
    CHECK(hand.setJointPositionsSimRad({{"index_abd", q}, {"middle_abd", q}, {"ring_abd", q},
                                        {"pinky_abd", q}, {"thumb_abd", q}, {"index_mcp", q}}));
    for (const char* n : {"index_abd", "middle_abd", "ring_abd", "pinky_abd"}) {
        CHECK(bus->goal(joint(c, n).id) == expectedTicks(joint(c, n), -qDeg));
    }
    CHECK(bus->goal(joint(c, "thumb_abd").id) == expectedTicks(joint(c, "thumb_abd"), qDeg));
    CHECK(bus->goal(joint(c, "index_mcp").id) == expectedTicks(joint(c, "index_mcp"), qDeg));

    // Readback is in the real (hardware) frame: feed goals back as present positions.
    for (const auto& j : c.joints) {
        bus->regs[MockDynamixelBus::key(j.id, oh::kAddrPresentPosition)] = bus->reg(j.id, oh::kAddrGoalPosition);
    }
    auto real = hand.getJointPositionsRealDeg();
    CHECK(real.has_value());
    CHECK(real && std::fabs(real->at("index_abd") + qDeg) < 0.1);
    CHECK(real && std::fabs(real->at("index_mcp") - qDeg) < 0.1);
}

static void testRomClamping() {
    auto bus = std::make_shared<MockDynamixelBus>();
    OrcaHandConfig c = calibratedConfig();
    OrcaHand hand(bus, c);
    CHECK(hand.initialize());
    const auto& mcp = joint(c, "index_mcp");
    const auto& abd = joint(c, "pinky_abd");
    CHECK(hand.setJointPositionsRealDeg({{"index_mcp", 500.0}, {"pinky_abd", -500.0}}));
    CHECK(bus->goal(mcp.id) == expectedTicks(mcp, mcp.romMaxDeg));
    CHECK(bus->goal(abd.id) == 0);  // romMin == zero tick
    // Sim input that exceeds ROM after the abduction flip is clamped too.
    CHECK(hand.setJointPositionsSimRad({{"pinky_abd", -3.0}}));  // -> +171.9 deg real
    CHECK(bus->goal(abd.id) == expectedTicks(abd, abd.romMaxDeg));
    int32_t before = bus->goal(mcp.id);
    CHECK(!hand.setJointPositionsRealDeg({{"index_mcp", 10.0}, {"nope", 0.0}}));
    CHECK(!hand.setJointPositionsRealDeg({{"index_mcp", NAN}}));
    CHECK(bus->goal(mcp.id) == before);
}

static void testPercentagePos() {
    auto bus = std::make_shared<MockDynamixelBus>();
    OrcaHandConfig c = calibratedConfig();
    OrcaHand hand(bus, c);
    CHECK(!hand.setPercentagePos(50.0f));  // not initialized
    CHECK(hand.initialize());
    const auto& wrist = joint(c, "wrist");
    const int32_t wristGoal = bus->goal(wrist.id);
    CHECK(hand.setPercentagePos(0.0f));
    for (const auto& j : c.joints) {
        if (j.name != "wrist") CHECK(bus->goal(j.id) == expectedTicks(j, j.graspOpenDeg));
    }
    CHECK(hand.setPercentagePos(100.0f));
    for (const auto& j : c.joints) {
        if (j.name != "wrist") CHECK(bus->goal(j.id) == expectedTicks(j, j.graspClosedDeg));
    }
    CHECK(hand.setPercentagePos(50.0f));
    const auto& mcp = joint(c, "middle_mcp");
    CHECK(bus->goal(mcp.id) == expectedTicks(mcp, 45.0));
    CHECK(bus->goal(wrist.id) == wristGoal);  // wrist never moved by grasp
    CHECK(!hand.setPercentagePos(-0.1f));
    CHECK(!hand.setPercentagePos(100.1f));
    CHECK(!hand.setPercentagePos(NAN));
    CHECK(bus->goal(mcp.id) == expectedTicks(mcp, 45.0));
}

static void testStopAndDeinitialize() {
    auto bus = std::make_shared<MockDynamixelBus>();
    OrcaHandConfig c = calibratedConfig();
    OrcaHand hand(bus, c);
    CHECK(!hand.stop());
    CHECK(hand.initialize());
    CHECK(hand.setPercentagePos(100.0f));
    for (const auto& j : c.joints) bus->regs[MockDynamixelBus::key(j.id, oh::kAddrPresentPosition)] = 7u;
    CHECK(hand.stop());
    for (const auto& j : c.joints) {
        CHECK(bus->goal(j.id) == 7);                               // holds present position
        CHECK(bus->reg(j.id, oh::kAddrTorqueEnable) == 1u);
    }
    bus->failReads = true;                                         // hold impossible -> torque off
    CHECK(!hand.stop());
    for (const auto& j : c.joints) CHECK(bus->reg(j.id, oh::kAddrTorqueEnable) == 0u);
    bus->failReads = false;

    CHECK(hand.deinitialize());
    CHECK(!bus->isOpen);
    for (const auto& j : c.joints) CHECK(bus->reg(j.id, oh::kAddrTorqueEnable) == 0u);
    CHECK(!hand.setPercentagePos(10.0f));
    CHECK(!hand.setJointPositionsRealDeg({{"index_mcp", 10.0}}));
    CHECK(!hand.setCurrentLimitsMa({{"index_mcp", 10.0}}));
    CHECK(!hand.getJointPositionsRealDeg().has_value());
    CHECK(hand.deinitialize());                                    // idempotent
}

int main() {
    testConfigMatchesJson();
    testInitialize();
    testInitializeFailureTorquesOff();
    testCurrentCap();
    testAbductionFlipAndReadback();
    testRomClamping();
    testPercentagePos();
    testStopAndDeinitialize();
    if (g_failures) {
        std::cerr << g_failures << "/" << g_checks << " checks FAILED\n";
        return 1;
    }
    std::cout << "OK: " << g_checks << " checks passed\n";
    return 0;
}
