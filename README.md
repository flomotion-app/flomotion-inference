# FloMotion

Runs a FloMotion control policy on a microcontroller. The policy is a `flomotion-policy` model file
(safetensors with our metadata schema) written to a fixed place in flash; the library validates it,
reads the weights in place, builds the observation from the joint and IMU readings the sketch gives it,
evaluates the MLP and returns joint targets. It does no I/O of its own.

```cpp
#include <FloMotion.h>
FloMotion::Policy policy;
void setup() { if (!policy.load()) while (true) Serial.println("no policy in flash"); }
void loop() {
  policy.setJoint(i, angleRad, velocityRadS);
  policy.setImu(gx, gy, gz, wx, wy, wz);
  if (policy.step(millis())) servos.write(i, policy.targetDeg(i));
}
```

Where the file lives: ESP32 in the `flomotion` data partition (subtype 0x40, 1 MB); Raspberry Pi
Pico at flash offset `0x1C0000`; ATmega2560 at `0x20000`; ATmega328 at `0x4800`.

The C99 core (`flomotion_inference.h/.c`) builds anywhere: `fm_load(policy, bytes, size)`,
`fm_step(policy, now_ms)`, `policy->target[i]`.

MIT licensed, see `LICENSE`.
