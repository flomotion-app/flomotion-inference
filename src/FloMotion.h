#ifndef FLOMOTION_H
#define FLOMOTION_H

#include <Arduino.h>

#include "flomotion_inference.h"

#define FM_ESP32_PARTITION "flomotion"
#define FM_PICO_OFFSET 0x1C0000UL
#define FM_PICO_SIZE 0x40000UL
#define FM_AVR_MEGA_OFFSET 0x20000UL
#define FM_AVR_MEGA_SIZE 0x20000UL
#define FM_AVR_OFFSET 0x4800UL
#define FM_AVR_SIZE 0x3600UL

namespace FloMotion {

class Policy {
public:
    bool load();
    bool load(fm_addr data, uint32_t size);
    int status() const { return _status; }
    uint16_t jointCount() const { return _policy.act_dim; }
    uint16_t jointName(uint16_t index, char* out, uint16_t capacity) const { return fm_joint_name(&_policy, index, out, capacity); }
    float controlDt() const { return _policy.control_dt; }
    void setJoint(uint16_t index, float angleRad, float velocityRadS);
    void setImu(float gravityX, float gravityY, float gravityZ, float gyroX, float gyroY, float gyroZ);
    void setImuRaw(int16_t accelX, int16_t accelY, int16_t accelZ, int16_t gyroX, int16_t gyroY, int16_t gyroZ, float accelLsbPerG, float gyroLsbPerDps);
    uint16_t inputCount() const { return _policy.measured_count; }
    uint16_t outputCount() const { return _policy.act_dim; }
    void setInput(uint16_t index, float value) { fm_set_input(&_policy, index, value); }
    float output(uint16_t index) const { return fm_output(&_policy, index); }
    bool step(uint32_t nowMs) { return fm_step(&_policy, nowMs) != 0; }
    float target(uint16_t index) const { return index < _policy.act_dim ? _policy.target[index] : 0.0f; }
    float targetDeg(uint16_t index) const { return target(index) * 57.29577951308232f; }

private:
    fm_policy _policy;
    int _status = FM_ERR_MAGIC;
};

}

#endif
