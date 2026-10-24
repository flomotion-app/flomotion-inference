#include "flomotion_inference.h"
#include "fm_header.h"

#include <stdio.h>
#include <string.h>

#define FM_MAX_HEADER 65536u
#define FM_LENGTH_BYTES 4u
#define FM_LAYER_NAME_CAPACITY 24
#define FM_NO_LAYER (-1)

static fm_addr fm_tensor_data(const fm_policy* policy, const fm_tensor_info* tensor) {
    return policy->base + policy->data + tensor->begin;
}

static int fm_load_layer(fm_policy* policy, uint8_t index) {
    char name[FM_LAYER_NAME_CAPACITY];
    fm_tensor_info weight, bias;
    sprintf(name, "layer.%u.weight", (unsigned)index);
    if (!fm_tensor(policy, name, &weight)) return FM_NO_LAYER;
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
    if (!schema || fm_at(policy, schema) != '1') return FM_ERR_SCHEMA;
    uint32_t layout = fm_string(policy, "obs_layout");
    if (!layout || fm_at(policy, layout) != 'o') return FM_ERR_LAYOUT;
    return FM_OK;
}

static int fm_load_tensors(fm_policy* policy) {
    int status = fm_load_layers(policy);
    if (status != FM_OK) return status;
    fm_tensor_info scale, clip;
    if (!fm_tensor(policy, "action_scale", &scale)) return FM_ERR_TENSOR;
    policy->action_scale = fm_tensor_data(policy, &scale);
    if (!fm_tensor(policy, "clip", &clip) || clip.rank != 2 || clip.shape[1] != policy->act_dim) return FM_ERR_TENSOR;
    policy->clip = fm_tensor_data(policy, &clip);
    policy->clip_frames = clip.shape[0];
    return FM_OK;
}

static void fm_load_timing(fm_policy* policy) {
    policy->control_dt = fm_decimal(policy, fm_string(policy, "control_dt"));
    policy->start_phase = fm_decimal(policy, fm_string(policy, "start_phase"));
    policy->clip_rate_hz = fm_decimal(policy, fm_string(policy, "clip_rate_hz"));
    uint32_t loop = fm_string(policy, "clip_loop");
    policy->clip_loop = loop ? (fm_at(policy, loop) == '1') : 1;
}

static void fm_load_joints(fm_policy* policy) {
    policy->joint_order_at = fm_string(policy, "joint_order");
    uint32_t end = policy->joint_order_at;
    while (fm_at(policy, end) != '"') end++;
    policy->joint_order_len = end - policy->joint_order_at;
    uint32_t list = fm_string(policy, "clip_driven");
    policy->clip_driven_mask = 0;
    if (!list || fm_at(policy, list) == '"') return;
    uint32_t name = policy->joint_order_at;
    for (uint16_t joint = 0; joint < policy->act_dim; joint++) {
        uint32_t name_end = fm_name_end(policy, name);
        if (fm_list_contains(policy, list, name, name_end)) policy->clip_driven_mask |= (1u << joint);
        name = name_end + 1;
    }
}

int fm_load(fm_policy* policy, fm_addr data, uint32_t size) {
    memset(policy, 0, sizeof(*policy));
    policy->base = data;
    int status = fm_read_header(policy, data, size);
    if (status == FM_OK) status = fm_load_tensors(policy);
    if (status != FM_OK) return status;
    fm_load_timing(policy);
    fm_load_joints(policy);
    return FM_OK;
}

uint16_t fm_joint_name(const fm_policy* policy, uint16_t index, char* out, uint16_t capacity) {
    uint32_t name = policy->joint_order_at;
    for (uint16_t skipped = 0; skipped < index; skipped++) {
        name = fm_name_end(policy, name);
        if (fm_at(policy, name) == '"') { out[0] = 0; return 0; }
        name++;
    }
    uint32_t name_end = fm_name_end(policy, name);
    uint16_t length = 0;
    while (length + 1 < capacity && name + length < name_end) {
        out[length] = (char)fm_at(policy, name + length);
        length++;
    }
    out[length] = 0;
    return length;
}
