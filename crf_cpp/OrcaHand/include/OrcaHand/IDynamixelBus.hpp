#pragma once

/*
 * Dynamixel Protocol 2.0 bus abstraction for the ORCA Hand v2.1.
 * Inject a DynamixelSDK-backed implementation for hardware or a mock for tests.
 * All methods return false on any communication or packet error.
 */

#include <cstdint>
#include <utility>
#include <vector>

namespace crf {
namespace actuators {
namespace orcahand {

class IDynamixelBus {
 public:
    virtual ~IDynamixelBus() = default;

    virtual bool open() = 0;
    virtual bool close() = 0;

    virtual bool write1Byte(uint8_t id, uint16_t address, uint8_t value) = 0;
    virtual bool write2Byte(uint8_t id, uint16_t address, uint16_t value) = 0;
    virtual bool write4Byte(uint8_t id, uint16_t address, uint32_t value) = 0;
    virtual bool read2Byte(uint8_t id, uint16_t address, uint16_t* value) = 0;
    virtual bool read4Byte(uint8_t id, uint16_t address, uint32_t* value) = 0;

    // Sync Write of Goal Position (address 116, 4 bytes) as {id, ticks} pairs.
    virtual bool syncWriteGoalPosition(const std::vector<std::pair<uint8_t, int32_t>>& goals) = 0;
};

}  // namespace orcahand
}  // namespace actuators
}  // namespace crf
