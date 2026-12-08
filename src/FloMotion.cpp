#include "FloMotion.h"

#include <math.h>

#if defined(ESP32)
#include "esp_partition.h"
#elif defined(ARDUINO_ARCH_RP2040)
#include <pico.h>
#endif

namespace FloMotion {

bool Policy::load(fm_addr data, uint32_t size) {
    _status = fm_load(&_policy, data, size);
    return _status == FM_OK;
}

bool Policy::load() {
#if defined(ESP32)
    const esp_partition_t* partition = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, FM_ESP32_PARTITION);
    if (partition == nullptr) { _status = FM_ERR_MAGIC; return false; }
    const void* mapped = nullptr;
    esp_partition_mmap_handle_t handle;
    if (esp_partition_mmap(partition, 0, partition->size, ESP_PARTITION_MMAP_DATA, &mapped, &handle) != ESP_OK) { _status = FM_ERR_MAGIC; return false; }
    return load((fm_addr)mapped, partition->size);
#elif defined(ARDUINO_ARCH_RP2040)
    return load((fm_addr)(XIP_BASE + FM_PICO_OFFSET), FM_PICO_SIZE);
#elif defined(__AVR_ATmega2560__)
    return load((fm_addr)FM_AVR_MEGA_OFFSET, FM_AVR_MEGA_SIZE);
#elif defined(__AVR__)
    return load((fm_addr)FM_AVR_OFFSET, FM_AVR_SIZE);
#else
    _status = FM_ERR_MAGIC;
    return false;
#endif
}

void Policy::setJoint(uint16_t index, float angleRad, float velocityRadS) {
    fm_set_joint(&_policy, index, angleRad, velocityRadS);
}

void Policy::setImu(float gravityX, float gravityY, float gravityZ, float gyroX, float gyroY, float gyroZ) {
    const float gravity[3] = { gravityX, gravityY, gravityZ };
    const float gyro[3] = { gyroX, gyroY, gyroZ };
    fm_set_root(&_policy, gravity, gyro);
}

void Policy::setImuRaw(int16_t accelX, int16_t accelY, int16_t accelZ, int16_t gyroX, int16_t gyroY, int16_t gyroZ, float accelLsbPerG, float gyroLsbPerDps) {
    float accel[3] = { (float)accelX / accelLsbPerG, (float)accelY / accelLsbPerG, (float)accelZ / accelLsbPerG };
    float norm = sqrtf(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]);
    if (norm < 1e-3f) norm = 1.0f;
    const float degToRad = 0.017453292519943295f;
    float gyro[3] = { (float)gyroX / gyroLsbPerDps * degToRad, (float)gyroY / gyroLsbPerDps * degToRad, (float)gyroZ / gyroLsbPerDps * degToRad };
    setImu(-accel[0] / norm, -accel[1] / norm, -accel[2] / norm, gyro[0], gyro[1], gyro[2]);
}

}
