#include "flomotion_inference.h"
#include "fm_header.h"
#include "fm_schema.h"

#include <stdio.h>
#include <string.h>

#define FM_MAX_HEADER 65536u
#define FM_LENGTH_BYTES 4u
#define FM_LAYER_NAME_CAPACITY 24
#define FM_NO_LAYER (-1)
#define FM_SCHEMA_VERSION '2'
#define FM_MEMORY_SCHEMA_VERSION '3'
#define FM_GRU_GATES 3
#define FM_AXES 3

static fm_addr fm_tensor_data(const fm_policy* policy, const fm_tensor_info* tensor) {
    return policy->base + policy->data + tensor->begin;
}

static int fm_load_cell(fm_policy* policy, uint8_t index) {
    static const char* const parts[] = { "weight_ih", "bias_ih", "weight_hh", "bias_hh" };
    char name[FM_LAYER_NAME_CAPACITY];
    fm_tensor_info found[4];
    for (uint8_t part = 0; part < 4; part++) {
        sprintf(name, "layer.%u.%s", (unsigned)index, parts[part]);
        if (!fm_tensor(policy, name, &found[part])) return part == 0 ? FM_NO_LAYER : FM_ERR_TENSOR;
    }
    if (found[0].rank != 2 || found[2].rank != 2 || found[0].shape[0] != found[2].shape[0]) return FM_ERR_TENSOR;
    fm_layer* layer = &policy->layers[index];
    layer->kind = FM_LAYER_GRU;
    layer->out = (uint16_t)found[2].shape[1];
    layer->in = (uint16_t)found[0].shape[1];
    if (found[0].shape[0] != (uint32_t)FM_GRU_GATES * layer->out || layer->out > FM_MAX_CELL) return FM_ERR_SIZE;
    layer->weight = fm_tensor_data(policy, &found[0]);
    layer->bias = fm_tensor_data(policy, &found[1]);
    layer->carry_weight = fm_tensor_data(policy, &found[2]);
    layer->carry_bias = fm_tensor_data(policy, &found[3]);
    return FM_OK;
}

static int fm_load_layer(fm_policy* policy, uint8_t index) {
    char name[FM_LAYER_NAME_CAPACITY];
    fm_tensor_info weight, bias;
    sprintf(name, "layer.%u.weight", (unsigned)index);
    if (!fm_tensor(policy, name, &weight)) return fm_load_cell(policy, index);
    sprintf(name, "layer.%u.bias", (unsigned)index);
    if (!fm_tensor(policy, name, &bias) || weight.rank != 2) return FM_ERR_TENSOR;
    fm_layer* layer = &policy->layers[index];
    layer->out = (uint16_t)weight.shape[0];
    layer->in = (uint16_t)weight.shape[1];
    layer->weight = fm_tensor_data(policy, &weight);
    layer->bias = fm_tensor_data(policy, &bias);
    return FM_OK;
}

static int fm_check_sizes(const fm_policy* policy) {
    for (uint8_t index = 0; index + 1 < policy->layer_count; index++) {
        if (policy->layers[index].out > FM_MAX_HIDDEN) return FM_ERR_SIZE;
    }
    if (policy->obs_dim > FM_MAX_OBS || policy->act_dim > FM_MAX_ACT) return FM_ERR_SIZE;
    return FM_OK;
}

static int fm_load_layers(fm_policy* policy) {
    policy->layer_count = 0;
    for (uint8_t index = 0; index < FM_MAX_LAYERS; index++) {
        int status = fm_load_layer(policy, index);
        if (status == FM_NO_LAYER) break;
        if (status != FM_OK) return status;
        policy->layer_count = (uint8_t)(index + 1);
    }
    if (policy->layer_count == 0) return FM_ERR_TENSOR;
    policy->obs_dim = policy->layers[0].in;
    policy->act_dim = policy->layers[policy->layer_count - 1].out;
    return fm_check_sizes(policy);
}

static int fm_read_header(fm_policy* policy, fm_addr data, uint32_t size) {
    uint32_t length = 0;
    for (uint8_t index = 0; index < FM_LENGTH_BYTES; index++) length |= (uint32_t)FM_RD8(data + index) << (8 * index);
    if (length == 0 || length > FM_MAX_HEADER || length + FM_PREFIX > size) return FM_ERR_MAGIC;
    policy->header_end = FM_PREFIX + length;
    policy->data = policy->header_end;
    if (!fm_find(policy, "\"format\":\"flomotion-policy\"", FM_PREFIX)) return FM_ERR_MAGIC;
    uint32_t schema = fm_string(policy, "schema");
    if (!schema) return FM_ERR_SCHEMA;
    uint8_t version = fm_at(policy, schema);
    if (version != FM_SCHEMA_VERSION && version != FM_MEMORY_SCHEMA_VERSION) return FM_ERR_SCHEMA;
    return FM_OK;
}

static int fm_load_clip(fm_policy* policy) {
    fm_tensor_info clip;
    if (!fm_tensor(policy, "clip", &clip)) return FM_OK;
    if (clip.rank != 2 || clip.shape[1] != policy->act_dim) return FM_ERR_TENSOR;
    policy->clip = fm_tensor_data(policy, &clip);
    policy->clip_frames = clip.shape[0];
    return FM_OK;
}

static int fm_load_history(fm_policy* policy) {
    uint32_t history = fm_string(policy, "history");
    policy->history = history ? (uint8_t)fm_decimal(policy, history) : 1;
    if (policy->history == 0 || policy->obs_dim % policy->history) return FM_ERR_SIZE;
    policy->width = policy->obs_dim / policy->history;
    return FM_OK;
}

static void fm_load_timing(fm_policy* policy) {
    policy->control_dt = fm_decimal(policy, fm_string(policy, "control_dt"));
    uint32_t start = fm_string(policy, "start_phase");
    policy->start_phase = start ? fm_decimal(policy, start) : 0.0f;
    uint32_t rate = fm_string(policy, "clip_rate_hz");
    policy->clip_rate_hz = rate ? fm_decimal(policy, rate) : 1.0f;
    uint32_t loop = fm_string(policy, "clip_loop");
    policy->clip_loop = loop ? (fm_at(policy, loop) == '1') : 1;
}

int fm_load(fm_policy* policy, fm_addr data, uint32_t size) {
    memset(policy, 0, sizeof(*policy));
    policy->base = data;
    int status = fm_read_header(policy, data, size);
    if (status == FM_OK) status = fm_load_layers(policy);
    if (status == FM_OK) status = fm_load_history(policy);
    if (status == FM_OK) status = fm_parse_inputs(policy, fm_string(policy, "inputs"));
    if (status == FM_OK) status = fm_load_clip(policy);
    if (status == FM_OK) status = fm_parse_outputs(policy, fm_string(policy, "outputs"));
    if (status != FM_OK) return status;
    fm_load_timing(policy);
    return FM_OK;
}

void fm_set_input(fm_policy* policy, uint16_t index, float value) {
    if (index < policy->measured_count) policy->measured[index] = value;
}

void fm_set_joint(fm_policy* policy, uint16_t joint, float angle, float speed) {
    for (uint8_t index = 0; index < policy->input_count; index++) {
        const fm_input* input = &policy->inputs[index];
        if (input->kind != FM_IN_JOINT || input->field_count == 0) continue;
        uint16_t slot = input->measured_at + joint * input->field_count;
        if (slot + input->field_count > input->measured_at + input->count) continue;
        for (uint8_t field = 0; field < input->field_count; field++) policy->measured[slot + field] = input->fields[field] == FM_FIELD_ANGLE ? angle : speed;
    }
}

void fm_set_root(fm_policy* policy, const float* gravity, const float* angular) {
    for (uint8_t index = 0; index < policy->input_count; index++) {
        const fm_input* input = &policy->inputs[index];
        if (input->kind != FM_IN_ROOT) continue;
        uint16_t slot = input->measured_at;
        for (uint8_t field = 0; field < input->field_count; field++) {
            uint8_t width = input->fields[field] == FM_FIELD_HEIGHT ? 1 : FM_AXES;
            const float* source = input->fields[field] == FM_FIELD_GRAVITY ? gravity : (input->fields[field] == FM_FIELD_ANG_VEL ? angular : 0);
            for (uint8_t axis = 0; axis < width; axis++) policy->measured[slot + axis] = source ? source[axis] : 0.0f;
            slot += width;
        }
    }
}

float fm_output(const fm_policy* policy, uint16_t index) {
    return index < policy->act_dim ? policy->action[index] : 0.0f;
}

uint16_t fm_joint_name(const fm_policy* policy, uint16_t index, char* out, uint16_t capacity) {
    uint32_t name_end = 0;
    uint32_t name = fm_output_name(policy, index, &name_end);
    uint16_t length = 0;
    while (name && length + 1 < capacity && name + length < name_end) {
        out[length] = (char)fm_at(policy, name + length);
        length++;
    }
    out[length] = 0;
    return length;
}
