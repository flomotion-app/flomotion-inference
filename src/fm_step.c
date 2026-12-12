#include "flomotion_inference.h"

#include <math.h>
#include <string.h>

#define FM_CLIP_UNIT 100.0f
#define FM_DEG_TO_RAD 0.017453292519943295f
#define FM_TWO_PI 6.283185307179586f
#define FM_MS_PER_S 1000.0f
#define FM_FLOAT_BYTES 4u
#define FM_SAMPLE_BYTES 2u
#define FM_AXES 3
#define FM_PAIR 2
#define FM_GRU_GATES 3

typedef enum {
    FM_TANH,
    FM_LINEAR
} fm_activation;

float fm_reference(const fm_policy* policy, uint32_t frame, uint16_t joint) {
    if (!policy->clip_frames) return 0.0f;
    int16_t sample = FM_RD16(policy->clip + (frame * policy->act_dim + joint) * FM_SAMPLE_BYTES);
    return (float)sample / FM_CLIP_UNIT * FM_DEG_TO_RAD;
}

static float fm_phase(const fm_policy* policy, uint32_t now_ms) {
    if (!policy->clip_frames) return 0.0f;
    float duration = (float)policy->clip_frames / policy->clip_rate_hz;
    float phase = policy->start_phase + ((float)now_ms / FM_MS_PER_S) / duration;
    if (policy->clip_loop) return phase - floorf(phase);
    return phase > 1.0f ? 1.0f : phase;
}

static uint32_t fm_frame(const fm_policy* policy, uint32_t now_ms) {
    uint32_t frame = (uint32_t)(fm_phase(policy, now_ms) * (float)policy->clip_frames);
    return frame >= policy->clip_frames ? policy->clip_frames - 1 : frame;
}

static uint16_t fm_pair(float* out, float angle) {
    out[0] = sinf(angle);
    out[1] = cosf(angle);
    return FM_PAIR;
}

static uint16_t fm_field_width(uint8_t field) {
    if (field == FM_FIELD_HEIGHT) return 1;
    if (field == FM_FIELD_PHASE || field == FM_FIELD_POSITION) return FM_PAIR;
    return field == FM_FIELD_CLIP ? 0 : FM_AXES;
}

static uint16_t fm_measured(const fm_policy* policy, const fm_input* input, float* out) {
    uint16_t written = 0;
    if (input->kind != FM_IN_ROOT) {
        for (uint16_t index = 0; index < input->count; index++) out[written++] = policy->measured[input->measured_at + index] * input->scales[0];
        return written;
    }
    for (uint8_t field = 0; field < input->field_count && written < input->count; field++) {
        uint16_t width = fm_field_width(input->fields[field]);
        for (uint16_t axis = 0; axis < width; axis++, written++) out[written] = policy->measured[input->measured_at + written] * input->scales[field];
    }
    return written;
}

static uint16_t fm_reference_values(const fm_policy* policy, const fm_input* input, uint32_t now_ms, float* out) {
    uint16_t written = 0;
    for (uint8_t field = 0; field < input->field_count && written < input->count; field++) {
        if (input->fields[field] == FM_FIELD_PHASE) written += fm_pair(out + written, fm_phase(policy, now_ms) * FM_TWO_PI);
        else for (uint16_t axis = 0; axis < fm_field_width(input->fields[field]); axis++) out[written++] = 0.0f;
    }
    return written;
}

static uint16_t fm_input_values(const fm_policy* policy, const fm_input* input, uint32_t now_ms, float* out) {
    switch (input->kind) {
        case FM_IN_SENSOR:
        case FM_IN_JOINT:
        case FM_IN_ROOT:
            return fm_measured(policy, input, out);
        case FM_IN_LAST_ACTION:
            memcpy(out, policy->action, sizeof(float) * input->count);
            return input->count;
        case FM_IN_MEMORY:
            memcpy(out, policy->memory, sizeof(float) * input->count);
            return input->count;
        case FM_IN_CLOCK:
            return fm_pair(out, FM_TWO_PI * ((float)now_ms / FM_MS_PER_S) / input->period_s);
        case FM_IN_REFERENCE:
            return fm_reference_values(policy, input, now_ms, out);
        default:
            return 0;
    }
}

static void fm_observe(const fm_policy* policy, uint32_t now_ms, float* current) {
    uint16_t at = 0;
    for (uint8_t index = 0; index < policy->input_count; index++) {
        const fm_input* input = &policy->inputs[index];
        uint16_t written = fm_input_values(policy, input, now_ms, current + at);
        while (written < input->count) current[at + written++] = 0.0f;
        at += input->count;
    }
    while (at < policy->width) current[at++] = 0.0f;
}

static void fm_stack(fm_policy* policy, const float* current, float* observation) {
    uint16_t width = policy->width;
    if (!policy->stepped) {
        for (uint8_t slot = 0; slot < policy->history; slot++) memcpy(policy->stacked + slot * width, current, sizeof(float) * width);
    } else {
        memmove(policy->stacked + width, policy->stacked, sizeof(float) * (policy->obs_dim - width));
        memcpy(policy->stacked, current, sizeof(float) * width);
    }
    memcpy(observation, policy->stacked, sizeof(float) * policy->obs_dim);
}

static void fm_dense(const fm_layer* layer, const float* input, float* output, fm_activation activation) {
    for (uint16_t row = 0; row < layer->out; row++) {
        float sum = FM_RDF(layer->bias + row * FM_FLOAT_BYTES);
        fm_addr weights = layer->weight + (uint32_t)row * layer->in * FM_FLOAT_BYTES;
        for (uint16_t column = 0; column < layer->in; column++) sum += FM_RDF(weights + column * FM_FLOAT_BYTES) * input[column];
        output[row] = activation == FM_TANH ? tanhf(sum) : sum;
    }
}

static float fm_row(fm_addr weight, fm_addr bias, uint32_t row, uint16_t columns, const float* input) {
    float sum = FM_RDF(bias + row * FM_FLOAT_BYTES);
    fm_addr weights = weight + row * columns * FM_FLOAT_BYTES;
    for (uint16_t column = 0; column < columns; column++) sum += FM_RDF(weights + column * FM_FLOAT_BYTES) * input[column];
    return sum;
}

static float fm_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

static void fm_remember(const fm_layer* layer, const float* input, float* carried, float* output) {
    uint16_t units = layer->out;
    for (uint16_t unit = 0; unit < units; unit++) {
        float gates[FM_GRU_GATES], kept[FM_GRU_GATES];
        for (uint8_t gate = 0; gate < FM_GRU_GATES; gate++) {
            uint32_t row = (uint32_t)gate * units + unit;
            gates[gate] = fm_row(layer->weight, layer->bias, row, layer->in, input);
            kept[gate] = fm_row(layer->carry_weight, layer->carry_bias, row, units, carried);
        }
        float reset = fm_sigmoid(gates[0] + kept[0]);
        float update = fm_sigmoid(gates[1] + kept[1]);
        float candidate = tanhf(gates[2] + reset * kept[2]);
        output[unit] = (1.0f - update) * candidate + update * carried[unit];
    }
    memcpy(carried, output, sizeof(float) * units);
}

static void fm_forward(fm_policy* policy, float* values, float* scratch) {
    float* input = values;
    float* output = scratch;
    for (uint8_t depth = 0; depth < policy->layer_count; depth++) {
        const fm_layer* layer = &policy->layers[depth];
        fm_activation activation = depth + 1 == policy->layer_count ? FM_LINEAR : FM_TANH;
        if (layer->kind == FM_LAYER_GRU) fm_remember(layer, input, policy->carried, output);
        else fm_dense(layer, input, output, activation);
        float* previous = input;
        input = output;
        output = previous;
    }
    uint16_t width = policy->act_dim + policy->memory_slots;
    if (input != values) memcpy(values, input, sizeof(float) * width);
}

static float fm_clamp_unit(float value) {
    if (value > 1.0f) return 1.0f;
    return value < -1.0f ? -1.0f : value;
}

static float fm_target(const fm_policy* policy, uint16_t index, float action, uint32_t frame) {
    const fm_output_spec* output = &policy->outputs[index];
    if (output->kind == FM_OUT_FOLLOW) return fm_reference(policy, frame, index);
    if (output->kind == FM_OUT_REFERENCE_TARGET) return fm_reference(policy, frame, index) + action * output->range_rad;
    if (output->kind == FM_OUT_TARGET) return output->centre_rad + action * output->range_rad;
    return action;
}

static void fm_act(fm_policy* policy, const float* values, uint32_t now_ms) {
    uint32_t frame = policy->clip_frames ? fm_frame(policy, now_ms) : 0;
    for (uint16_t index = 0; index < policy->act_dim; index++) {
        float action = policy->outputs[index].kind == FM_OUT_FOLLOW ? 0.0f : fm_clamp_unit(values[index]);
        policy->action[index] = action;
        policy->target[index] = fm_target(policy, index, action, frame);
    }
    for (uint8_t slot = 0; slot < policy->memory_slots; slot++) policy->memory[slot] = fm_clamp_unit(values[policy->act_dim + slot]);
}

static int fm_due(const fm_policy* policy, uint32_t now_ms) {
    return !policy->stepped || (now_ms - policy->last_step_ms) >= (uint32_t)(policy->control_dt * FM_MS_PER_S);
}

int fm_step(fm_policy* policy, uint32_t now_ms) {
    static float values[FM_MAX_HIDDEN > FM_MAX_OBS ? FM_MAX_HIDDEN : FM_MAX_OBS];
    static float scratch[FM_MAX_HIDDEN > FM_MAX_ACT ? FM_MAX_HIDDEN : FM_MAX_ACT];
    static float current[FM_MAX_OBS];
    if (!fm_due(policy, now_ms)) return 0;
    policy->last_step_ms = now_ms;
    fm_observe(policy, now_ms, current);
    fm_stack(policy, current, values);
    policy->stepped = 1;
    fm_forward(policy, values, scratch);
    fm_act(policy, values, now_ms);
    return 1;
}
