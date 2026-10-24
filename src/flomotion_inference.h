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
#endif

#define FM_MAX_LAYERS 4
#define FM_MAX_JOINT_NAME 48

enum fm_status {
    FM_OK = 0,
    FM_ERR_MAGIC = 1,
    FM_ERR_SCHEMA = 2,
    FM_ERR_LAYOUT = 3,
    FM_ERR_TENSOR = 4,
    FM_ERR_SIZE = 5
};

typedef struct {
    fm_addr weight;
    fm_addr bias;
    uint16_t in;
    uint16_t out;
} fm_layer;

typedef struct {
    fm_addr base;
    uint32_t header_end;
    uint32_t data;
    fm_layer layers[FM_MAX_LAYERS];
    uint8_t layer_count;
    fm_addr action_scale;
    fm_addr clip;
    uint32_t clip_frames;
    uint16_t obs_dim;
    uint16_t act_dim;
    float control_dt;
    float start_phase;
    float clip_rate_hz;
    uint8_t clip_loop;
    uint32_t joint_order_at;
    uint32_t joint_order_len;
    uint32_t clip_driven_mask;
    float joint_angle[FM_MAX_ACT];
    float joint_velocity[FM_MAX_ACT];
    float gravity[3];
    float gyro[3];
    float target[FM_MAX_ACT];
    uint32_t last_step_ms;
    uint8_t stepped;
} fm_policy;

int fm_load(fm_policy* policy, fm_addr data, uint32_t size);
int fm_step(fm_policy* policy, uint32_t now_ms);
uint16_t fm_joint_name(const fm_policy* policy, uint16_t index, char* out, uint16_t capacity);
float fm_reference(const fm_policy* policy, uint32_t frame, uint16_t joint);

#ifdef __cplusplus
}
#endif

#endif
