#include "fm_header.h"

#include <stdlib.h>
#include <string.h>

#define FM_NEEDLE_CAPACITY 40
#define FM_DECIMAL_CAPACITY 24

uint8_t fm_at(const fm_policy* policy, uint32_t offset) {
    return FM_RD8(policy->base + offset);
}

uint32_t fm_find(const fm_policy* policy, const char* needle, uint32_t from) {
    uint32_t length = (uint32_t)strlen(needle);
    for (uint32_t start = from; start + length <= policy->header_end; start++) {
        uint32_t matched = 0;
        while (matched < length && fm_at(policy, start + matched) == (uint8_t)needle[matched]) matched++;
        if (matched == length) return start + length;
    }
    return 0;
}

static uint32_t fm_number(const fm_policy* policy, uint32_t* cursor) {
    uint32_t value = 0;
    while (*cursor < policy->header_end) {
        uint8_t digit = fm_at(policy, *cursor);
        if (digit < '0' || digit > '9') break;
        value = value * 10 + (uint32_t)(digit - '0');
        (*cursor)++;
    }
    return value;
}

float fm_decimal(const fm_policy* policy, uint32_t cursor) {
    char text[FM_DECIMAL_CAPACITY];
    uint16_t length = 0;
    while (length < sizeof(text) - 1 && cursor < policy->header_end) {
        uint8_t character = fm_at(policy, cursor++);
        if (character == '"') break;
        text[length++] = (char)character;
    }
    text[length] = 0;
    return (float)atof(text);
}

static uint32_t fm_find_key(const fm_policy* policy, const char* key, const char* suffix) {
    char needle[FM_NEEDLE_CAPACITY];
    strcpy(needle, "\"");
    strcat(needle, key);
    strcat(needle, suffix);
    return fm_find(policy, needle, FM_PREFIX);
}

uint32_t fm_string(const fm_policy* policy, const char* key) {
    return fm_find_key(policy, key, "\":\"");
}

static void fm_read_shape(const fm_policy* policy, uint32_t cursor, fm_tensor_info* tensor) {
    tensor->rank = 0;
    while (tensor->rank < FM_MAX_RANK) {
        tensor->shape[tensor->rank++] = fm_number(policy, &cursor);
        if (fm_at(policy, cursor) != ',') return;
        cursor++;
    }
}

int fm_tensor(const fm_policy* policy, const char* name, fm_tensor_info* tensor) {
    uint32_t entry = fm_find_key(policy, name, "\":{");
    if (!entry) return 0;
    fm_read_shape(policy, fm_find(policy, "\"shape\":[", entry), tensor);
    uint32_t offsets = fm_find(policy, "\"data_offsets\":[", entry);
    tensor->begin = fm_number(policy, &offsets);
    offsets++;
    tensor->end = fm_number(policy, &offsets);
    return 1;
}

uint32_t fm_name_end(const fm_policy* policy, uint32_t cursor) {
    while (fm_at(policy, cursor) != ',' && fm_at(policy, cursor) != '"') cursor++;
    return cursor;
}

static int fm_same_name(const fm_policy* policy, uint32_t candidate, uint32_t name, uint32_t name_end) {
    uint32_t matched = 0;
    while (name + matched < name_end && fm_at(policy, candidate + matched) == fm_at(policy, name + matched)) matched++;
    uint8_t after = fm_at(policy, candidate + matched);
    return name + matched == name_end && (after == ',' || after == '"');
}

int fm_list_contains(const fm_policy* policy, uint32_t list, uint32_t name, uint32_t name_end) {
    uint32_t candidate = list;
    while (!fm_same_name(policy, candidate, name, name_end)) {
        candidate = fm_name_end(policy, candidate);
        if (fm_at(policy, candidate) == '"') return 0;
        candidate++;
    }
    return 1;
}
