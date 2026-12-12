# FloMotion

Runs a FloMotion control policy on a microcontroller. The policy is a `flomotion-policy` model file
(safetensors with our metadata schema, version 2, or 3 for a model with memory) written to a fixed place in flash; the library validates it,
reads the weights in place, builds the observation from the model's own input list, evaluates the network (an MLP, with a GRU layer and memory slots when the model has them) and
returns one value per output. It does no I/O of its own.

Every model, whether it follows a clip or was trained on a task, is the same description: a list of inputs,
the last `history` steps of them, a network, a list of outputs. The sketch passes the values the board
measures; the library fills in the rest (its own last outputs, the clock, the clip phase) and works out the
joint targets of outputs that follow a clip.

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

`setJoint` and `setImu` fill the model's `joint` and `root` inputs. A model with other inputs (a line
follower's sensors) takes them in input order with `setInput`, in each input's unit; the library applies the
input's scale and keeps the history itself.

```cpp
void loop() {
  for (uint8_t i = 0; i < 6; i++) policy.setInput(i, lineSensor(i));
  if (policy.step(millis())) drive(policy.output(0), policy.output(1));
}
```

`output(i)` is the action of output `i`, −1 to 1 (a duty for a motor). `target(i)` and `targetDeg(i)` are the
joint target of a `target` or `follow` output: its centre (or the clip's angle at the current phase) plus the
action times its range. `inputCount()` and `outputCount()` give the sizes; `jointName(i)` the joint of output `i`.

Where the file lives: ESP32 in the `flomotion` data partition (subtype 0x40, 1 MB); Raspberry Pi
Pico at flash offset `0x1C0000`; ATmega2560 at `0x20000`; ATmega328 at `0x4800`.

`tests/policy_test.c` checks a task model and a model that follows a clip against golden vectors from
`tests/make_vectors.py` on any host compiler.

The C99 core (`flomotion_inference.h/.c`) builds anywhere: `fm_load(policy, bytes, size)`,
`fm_set_input`, `fm_set_joint`, `fm_set_root`, `fm_step(policy, now_ms)`, `fm_output`, `policy->target[i]`.

MIT licensed, see `LICENSE`.
