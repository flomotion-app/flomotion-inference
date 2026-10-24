#include "flomotion_inference.h"

#include <math.h>
#include <string.h>

#define FM_CLIP_UNIT 100.0f
#define FM_DEG_TO_RAD 0.017453292519943295f
#define FM_QVEL_SCALE 0.1f
#define FM_GYRO_SCALE 0.25f
#define FM_TWO_PI 6.283185307179586f
#define FM_MS_PER_S 1000.0f
#define FM_FLOAT_BYTES 4u
#define FM_SAMPLE_BYTES 2u
#define FM_AXES 3

typedef enum {
    FM_TANH,
    FM_LINEAR
} fm_activation;

float fm_reference(const fm_policy* policy, uint32_t frame, uint16_t joint) {
    int16_t sample = FM_RD16(policy->clip + (frame * policy->act_dim + joint) * FM_SAMPLE_BYTES);
    return (float)sample / FM_CLIP_UNIT * FM_DEG_TO_RAD;
}

static float fm_phase(const fm_policy* policy, uint32_t now_ms) {
    float duration = (float)policy->clip_frames / policy->clip_rate_hz;
    float phase = policy->start_phase + ((float)now_ms / FM_MS_PER_S) / duration;
    if (policy->clip_loop) return phase - floorf(phase);
    return phase > 1.0f ? 1.0f : phase;
}

static uint32_t fm_frame(const fm_policy* policy, uint32_t now_ms) {
    uint32_t frame = (uint32_t)(fm_phase(policy, now_ms) * (float)policy->clip_frames);
    return frame >= policy->clip_frames ? policy->clip_frames - 1 : frame;
}

static void fm_observe(const fm_policy* policy, uint32_t now_ms, float* observation) {
    uint16_t count = 0;
    for (uint16_t joint = 0; joint < policy->act_dim; joint++) observation[count++] = policy->joint_angle[joint];
    for (uint16_t joint = 0; joint < policy->act_dim; joint++) observation[count++] = policy->joint_velocity[joint] * FM_QVEL_SCALE;
    for (uint8_t axis = 0; axis < FM_AXES; axis++) observation[count++] = policy->gravity[axis];
    for (uint8_t axis = 0; axis < FM_AXES; axis++) observation[count++] = policy->gyro[axis] * FM_GYRO_SCALE;
    float phase = fm_phase(policy, now_ms);
    observation[count++] = sinf(phase * FM_TWO_PI);
    observation[count++] = cosf(phase * FM_TWO_PI);
    while (count < policy->obs_dim) observation[count++] = 0.0f;
}

static void fm_dense(const fm_layer* layer, const float* input, float* output, fm_activation activation) {
    for (uint16_t row = 0; row < layer->out; row++) {
        float sum = FM_RDF(layer->bias + row * FM_FLOAT_BYTES);
        fm_addr weights = layer->weight + (uint32_t)row * layer->in * FM_FLOAT_BYTES;
        for (uint16_t column = 0; column < layer->in; column++) sum += FM_RDF(weights + column * FM_FLOAT_BYTES) * input[column];
        output[row] = activation == FM_TANH ? tanhf(sum) : sum;
    }
}

static void fm_forward(const fm_policy* policy, float* values, float* scratch) {
    float* input = values;
    float* output = scratch;
    for (uint8_t depth = 0; depth < policy->layer_count; depth++) {
        fm_activation activation = depth + 1 == policy->layer_count ? FM_LINEAR : FM_TANH;
        fm_dense(&policy->layers[depth], input, output, activation);
        float* previous = input;
        input = output;
        output = previous;
    }
    if (input != values) memcpy(values, input, sizeof(float) * policy->act_dim);
}

static float fm_clamp_unit(float value) {
    if (value > 1.0f) return 1.0f;
    return value < -1.0f ? -1.0f : value;
}

static int fm_due(const fm_policy* policy, uint32_t now_ms) {
    return !policy->stepped || (now_ms - policy->last_step_ms) >= (uint32_t)(policy->control_dt * FM_MS_PER_S);
}

int fm_step(fm_policy* policy, uint32_t now_ms) {
    static float values[FM_MAX_HIDDEN > FM_MAX_OBS ? FM_MAX_HIDDEN : FM_MAX_OBS];
    static float scratch[FM_MAX_HIDDEN > FM_MAX_ACT ? FM_MAX_HIDDEN : FM_MAX_ACT];
    if (!fm_due(policy, now_ms)) return 0;
    policy->last_step_ms = now_ms;
    policy->stepped = 1;
    fm_observe(policy, now_ms, values);
    fm_forward(policy, values, scratch);
    uint32_t frame = fm_frame(policy, now_ms);
    for (uint16_t joint = 0; joint < policy->act_dim; joint++) {
        float reference = fm_reference(policy, frame, joint);
        float scale = FM_RDF(policy->action_scale + joint * FM_FLOAT_BYTES);
        int driven = (policy->clip_driven_mask >> joint) & 1u;
        policy->target[joint] = driven ? reference : reference + fm_clamp_unit(values[joint]) * scale;
    }
    return 1;
}
