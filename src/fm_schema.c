#include "fm_schema.h"
#include "fm_header.h"

#include <stdlib.h>
#include <string.h>

#define FM_TOKEN_CAPACITY 16
#define FM_DEG_TO_RAD 0.017453292519943295f

typedef struct {
    const char* name;
    uint8_t value;
} fm_word;

static const fm_word FM_INPUT_KINDS[] = {
    { "sensor", FM_IN_SENSOR }, { "joint", FM_IN_JOINT }, { "lastAction", FM_IN_LAST_ACTION }, { "clock", FM_IN_CLOCK },
    { "root", FM_IN_ROOT }, { "reference", FM_IN_REFERENCE }, { "memory", FM_IN_MEMORY },
};
static const fm_word FM_FIELDS[] = {
    { "angle", FM_FIELD_ANGLE }, { "speed", FM_FIELD_SPEED }, { "gravity", FM_FIELD_GRAVITY }, { "linVel", FM_FIELD_LIN_VEL },
    { "angVel", FM_FIELD_ANG_VEL }, { "height", FM_FIELD_HEIGHT }, { "phase", FM_FIELD_PHASE }, { "heading", FM_FIELD_HEADING },
    { "position", FM_FIELD_POSITION }, { "clip", FM_FIELD_CLIP },
};

static int fm_delimiter(uint8_t character) {
    return character == ':' || character == ',' || character == '+' || character == '"';
}

static uint32_t fm_token(const fm_policy* policy, uint32_t cursor, char* out) {
    uint8_t length = 0;
    while (cursor < policy->header_end && !fm_delimiter(fm_at(policy, cursor))) {
        if (length + 1 < FM_TOKEN_CAPACITY) out[length++] = (char)fm_at(policy, cursor);
        cursor++;
    }
    out[length] = 0;
    return cursor;
}

static uint8_t fm_lookup(const fm_word* words, uint8_t count, const char* token, uint8_t missing) {
    for (uint8_t index = 0; index < count; index++) {
        if (strcmp(words[index].name, token) == 0) return words[index].value;
    }
    return missing;
}

static uint32_t fm_skip(const fm_policy* policy, uint32_t cursor) {
    uint8_t character = fm_at(policy, cursor);
    return character == ':' || character == '+' ? cursor + 1 : cursor;
}

static uint32_t fm_fields(const fm_policy* policy, uint32_t cursor, fm_input* input) {
    char token[FM_TOKEN_CAPACITY];
    input->field_count = 0;
    do {
        cursor = fm_token(policy, fm_skip(policy, cursor), token);
        if (input->field_count < FM_MAX_FIELDS && strcmp(token, "-") != 0) {
            input->fields[input->field_count++] = fm_lookup(FM_FIELDS, sizeof(FM_FIELDS) / sizeof(FM_FIELDS[0]), token, FM_FIELD_OTHER);
        }
    } while (fm_at(policy, cursor) == '+');
    return cursor;
}

static uint32_t fm_scales(const fm_policy* policy, uint32_t cursor, float* scales) {
    char token[FM_TOKEN_CAPACITY];
    uint8_t count = 0;
    do {
        cursor = fm_token(policy, fm_skip(policy, cursor), token);
        if (count < FM_MAX_FIELDS) scales[count++] = strcmp(token, "-") == 0 ? 1.0f : (float)atof(token);
    } while (fm_at(policy, cursor) == '+');
    for (uint8_t index = count; index < FM_MAX_FIELDS; index++) scales[index] = scales[count - 1];
    return cursor;
}

static uint32_t fm_input_entry(fm_policy* policy, uint32_t cursor, fm_input* input) {
    char token[FM_TOKEN_CAPACITY];
    cursor = fm_token(policy, cursor, token);
    input->kind = fm_lookup(FM_INPUT_KINDS, sizeof(FM_INPUT_KINDS) / sizeof(FM_INPUT_KINDS[0]), token, FM_IN_OFFBOARD);
    uint32_t named = cursor + 1;
    cursor = fm_fields(policy, cursor, input);
    if (input->kind == FM_IN_CLOCK) input->period_s = fm_decimal(policy, named);
    cursor = fm_token(policy, fm_skip(policy, cursor), token);
    input->count = (uint8_t)atoi(token);
    cursor = fm_token(policy, fm_skip(policy, cursor), token);
    return fm_scales(policy, cursor, input->scales);
}

static uint16_t fm_measured_width(const fm_input* input) {
    if (input->kind == FM_IN_SENSOR || input->kind == FM_IN_JOINT || input->kind == FM_IN_ROOT) return input->count;
    return 0;
}

int fm_parse_inputs(fm_policy* policy, uint32_t cursor) {
    policy->input_count = 0;
    policy->measured_count = 0;
    if (!cursor) return FM_ERR_SCHEMA;
    while (fm_at(policy, cursor) != '"') {
        if (policy->input_count >= FM_MAX_INPUTS) return FM_ERR_SIZE;
        fm_input* input = &policy->inputs[policy->input_count++];
        memset(input, 0, sizeof(*input));
        cursor = fm_input_entry(policy, cursor, input);
        input->measured_at = policy->measured_count;
        if (input->kind == FM_IN_MEMORY) policy->memory_slots = input->count;
        policy->measured_count += fm_measured_width(input);
        if (fm_at(policy, cursor) == ',') cursor++;
    }
    if (policy->memory_slots > FM_MAX_MEMORY || policy->memory_slots >= policy->act_dim) return FM_ERR_SIZE;
    policy->act_dim -= policy->memory_slots;
    return policy->measured_count <= FM_MAX_OBS ? FM_OK : FM_ERR_SIZE;
}

static uint32_t fm_field_end(const fm_policy* policy, uint32_t cursor) {
    while (fm_at(policy, cursor) != ':' && fm_at(policy, cursor) != ',' && fm_at(policy, cursor) != '"') cursor++;
    return cursor;
}

static uint8_t fm_output_kind_of(const char* kind, const char* second) {
    if (strcmp(kind, "follow") == 0) return FM_OUT_FOLLOW;
    if (strcmp(kind, "motor") == 0) return FM_OUT_MOTOR;
    if (strcmp(kind, "torque") == 0) return FM_OUT_TORQUE;
    return strcmp(second, "ref") == 0 ? FM_OUT_REFERENCE_TARGET : FM_OUT_TARGET;
}

static uint32_t fm_output_entry(const fm_policy* policy, uint32_t cursor, fm_output_spec* output) {
    char kind[FM_TOKEN_CAPACITY], first[FM_TOKEN_CAPACITY], second[FM_TOKEN_CAPACITY];
    cursor = fm_token(policy, cursor, kind);
    cursor = fm_field_end(policy, cursor + 1);
    cursor = fm_token(policy, fm_skip(policy, cursor), first);
    cursor = fm_token(policy, fm_skip(policy, cursor), second);
    while (fm_at(policy, cursor) != ',' && fm_at(policy, cursor) != '"') cursor++;
    output->kind = fm_output_kind_of(kind, second);
    output->range_rad = (float)atof(first) * FM_DEG_TO_RAD;
    output->centre_rad = output->kind == FM_OUT_TARGET ? (float)atof(second) * FM_DEG_TO_RAD : 0.0f;
    return cursor;
}

int fm_parse_outputs(fm_policy* policy, uint32_t cursor) {
    if (!cursor) return FM_ERR_SCHEMA;
    policy->outputs_at = cursor;
    uint16_t count = 0;
    while (fm_at(policy, cursor) != '"') {
        if (count >= FM_MAX_ACT) return FM_ERR_SIZE;
        cursor = fm_output_entry(policy, cursor, &policy->outputs[count++]);
        if (fm_at(policy, cursor) == ',') cursor++;
    }
    return count == policy->act_dim ? FM_OK : FM_ERR_SIZE;
}

uint32_t fm_output_name(const fm_policy* policy, uint16_t index, uint32_t* name_end) {
    uint32_t cursor = policy->outputs_at;
    for (uint16_t skipped = 0; skipped < index; skipped++) {
        while (fm_at(policy, cursor) != ',' && fm_at(policy, cursor) != '"') cursor++;
        if (fm_at(policy, cursor) == '"') return 0;
        cursor++;
    }
    while (fm_at(policy, cursor) != ':' && fm_at(policy, cursor) != '"') cursor++;
    uint32_t name = cursor + 1;
    *name_end = fm_field_end(policy, name);
    return name;
}
