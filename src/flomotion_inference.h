#ifndef FLOMOTION_INFERENCE_H
#define FLOMOTION_INFERENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__AVR__)
#include <avr/pgmspace.h>
typedef uint32_t fm_addr;
#if defined(__AVR_HAVE_ELPM__)
#define FM_RD8(a) pgm_read_byte_far(a)
#define FM_RD16(a) ((int16_t)pgm_read_word_far(a))
#define FM_RDF(a) pgm_read_float_far(a)
#else
#define FM_RD8(a) pgm_read_byte_near((uint16_t)(a))
#define FM_RD16(a) ((int16_t)pgm_read_word_near((uint16_t)(a)))
#define FM_RDF(a) pgm_read_float_near((uint16_t)(a))
#endif
#ifndef FM_MAX_OBS
#define FM_MAX_OBS 48
#endif
#ifndef FM_MAX_HIDDEN
#define FM_MAX_HIDDEN 64
#endif
#ifndef FM_MAX_ACT
#define FM_MAX_ACT 16
#endif
#ifndef FM_MAX_CELL
#define FM_MAX_CELL 32
#endif
#else
typedef const uint8_t* fm_addr;
#define FM_RD8(a) (*(const uint8_t*)(a))
#define FM_RD16(a) (*(const int16_t*)(a))
#define FM_RDF(a) (*(const float*)(a))
#ifndef FM_MAX_OBS
#define FM_MAX_OBS 128
#endif
#ifndef FM_MAX_HIDDEN
#define FM_MAX_HIDDEN 512
#endif
#ifndef FM_MAX_ACT
#define FM_MAX_ACT 64
#endif
#ifndef FM_MAX_CELL
#define FM_MAX_CELL 512
#endif
#endif

#define FM_MAX_LAYERS 4
#define FM_MAX_JOINT_NAME 48

#define FM_MAX_INPUTS 8
#define FM_MAX_FIELDS 4
#define FM_MAX_MEMORY 8

enum fm_status {
    FM_OK = 0,
    FM_ERR_MAGIC = 1,
    FM_ERR_SCHEMA = 2,
    FM_ERR_LAYOUT = 3,
    FM_ERR_TENSOR = 4,
    FM_ERR_SIZE = 5
};

typedef enum {
    FM_IN_SENSOR = 0,
    FM_IN_JOINT = 1,
    FM_IN_LAST_ACTION = 2,
    FM_IN_CLOCK = 3,
    FM_IN_ROOT = 4,
    FM_IN_REFERENCE = 5,
    FM_IN_OFFBOARD = 6,
    FM_IN_MEMORY = 7
} fm_input_kind;

typedef enum {
    FM_LAYER_DENSE = 0,
    FM_LAYER_GRU = 1
} fm_layer_kind;

typedef enum {
    FM_FIELD_ANGLE = 0,
    FM_FIELD_SPEED = 1,
    FM_FIELD_GRAVITY = 2,
    FM_FIELD_LIN_VEL = 3,
    FM_FIELD_ANG_VEL = 4,
    FM_FIELD_HEIGHT = 5,
    FM_FIELD_PHASE = 6,
    FM_FIELD_HEADING = 7,
    FM_FIELD_POSITION = 8,
    FM_FIELD_CLIP = 9,
    FM_FIELD_OTHER = 10
} fm_field;

typedef enum {
    FM_OUT_TARGET = 0,
    FM_OUT_REFERENCE_TARGET = 1,
    FM_OUT_FOLLOW = 2,
    FM_OUT_MOTOR = 3,
    FM_OUT_TORQUE = 4
} fm_output_kind;

typedef struct {
    uint8_t kind;
    uint8_t count;
    uint8_t field_count;
    uint8_t fields[FM_MAX_FIELDS];
    float scales[FM_MAX_FIELDS];
    float period_s;
    uint16_t measured_at;
} fm_input;

typedef struct {
    uint8_t kind;
    float range_rad;
    float centre_rad;
} fm_output_spec;

typedef struct {
    fm_addr weight;
    fm_addr bias;
    fm_addr carry_weight;
    fm_addr carry_bias;
    uint16_t in;
    uint16_t out;
    uint8_t kind;
} fm_layer;

typedef struct {
    fm_addr base;
    uint32_t header_end;
    uint32_t data;
    fm_layer layers[FM_MAX_LAYERS];
    uint8_t layer_count;
    fm_addr clip;
    uint32_t clip_frames;
    uint16_t obs_dim;
    uint16_t act_dim;
    uint8_t memory_slots;
    float control_dt;
    float start_phase;
    float clip_rate_hz;
    uint8_t clip_loop;
    uint8_t history;
    uint16_t width;
    uint16_t measured_count;
    uint8_t input_count;
    fm_input inputs[FM_MAX_INPUTS];
    fm_output_spec outputs[FM_MAX_ACT];
    uint32_t outputs_at;
    float measured[FM_MAX_OBS];
    float stacked[FM_MAX_OBS];
    float action[FM_MAX_ACT];
    float target[FM_MAX_ACT];
    float memory[FM_MAX_MEMORY];
    float carried[FM_MAX_CELL];
    uint32_t last_step_ms;
    uint8_t stepped;
} fm_policy;

int fm_load(fm_policy* policy, fm_addr data, uint32_t size);
int fm_step(fm_policy* policy, uint32_t now_ms);
void fm_set_input(fm_policy* policy, uint16_t index, float value);
void fm_set_joint(fm_policy* policy, uint16_t joint, float angle, float speed);
void fm_set_root(fm_policy* policy, const float* gravity, const float* angular);
float fm_output(const fm_policy* policy, uint16_t index);
uint16_t fm_joint_name(const fm_policy* policy, uint16_t index, char* out, uint16_t capacity);
float fm_reference(const fm_policy* policy, uint32_t frame, uint16_t joint);

#ifdef __cplusplus
}
#endif

#endif
