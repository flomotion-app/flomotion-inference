#ifndef FM_HEADER_H
#define FM_HEADER_H

#include "flomotion_inference.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FM_PREFIX 8u
#define FM_MAX_RANK 2

typedef struct {
    uint32_t shape[FM_MAX_RANK];
    uint8_t rank;
    uint32_t begin;
    uint32_t end;
} fm_tensor_info;

uint8_t fm_at(const fm_policy* policy, uint32_t offset);
uint32_t fm_find(const fm_policy* policy, const char* needle, uint32_t from);
float fm_decimal(const fm_policy* policy, uint32_t cursor);
uint32_t fm_string(const fm_policy* policy, const char* key);
int fm_tensor(const fm_policy* policy, const char* name, fm_tensor_info* tensor);
uint32_t fm_name_end(const fm_policy* policy, uint32_t cursor);
int fm_list_contains(const fm_policy* policy, uint32_t list, uint32_t name, uint32_t name_end);

#ifdef __cplusplus
}
#endif

#endif
