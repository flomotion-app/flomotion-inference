#ifndef FM_SCHEMA_H
#define FM_SCHEMA_H

#include "flomotion_inference.h"

#ifdef __cplusplus
extern "C" {
#endif

int fm_parse_inputs(fm_policy* policy, uint32_t cursor);
int fm_parse_outputs(fm_policy* policy, uint32_t cursor);
uint32_t fm_output_name(const fm_policy* policy, uint16_t index, uint32_t* name_end);

#ifdef __cplusplus
}
#endif

#endif
