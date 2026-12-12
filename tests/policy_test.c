#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/flomotion_inference.h"

#define STEP_MS 20u
#define TOLERANCE 1e-4f
#define MIMIC_JOINTS 2
#define AXES 3

typedef int (*fm_check)(fm_policy* policy, FILE* expected, uint32_t now_ms);

static unsigned char* read_file(const char* path, long* size) {
    FILE* file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    *size = ftell(file);
    fseek(file, 0, SEEK_SET);
    unsigned char* bytes = malloc((size_t)*size);
    fread(bytes, 1, (size_t)*size, file);
    fclose(file);
    return bytes;
}

static int read_values(FILE* expected, float* values, int count) {
    for (int index = 0; index < count; index++) {
        if (fscanf(expected, "%f", &values[index]) != 1) return 0;
    }
    return 1;
}

static int compare(const char* what, uint32_t now_ms, const float* got, const float* want, uint16_t count) {
    for (uint16_t index = 0; index < count; index++) {
        if (fabsf(got[index] - want[index]) > TOLERANCE) {
            printf("%s at %u ms, output %u: got %f, want %f\n", what, (unsigned)now_ms, (unsigned)index, got[index], want[index]);
            return -1;
        }
    }
    return 1;
}

static int check_task(fm_policy* policy, FILE* expected, uint32_t now_ms) {
    float values[FM_MAX_OBS + FM_MAX_ACT];
    if (!read_values(expected, values, policy->measured_count + policy->act_dim)) return 0;
    for (uint16_t index = 0; index < policy->measured_count; index++) fm_set_input(policy, index, values[index]);
    if (!fm_step(policy, now_ms)) return -1;
    float got[FM_MAX_ACT];
    for (uint16_t output = 0; output < policy->act_dim; output++) got[output] = fm_output(policy, output);
    return compare("task", now_ms, got, values + policy->measured_count, policy->act_dim);
}

static int check_mimic(fm_policy* policy, FILE* expected, uint32_t now_ms) {
    float values[2 * MIMIC_JOINTS + 2 * AXES + MIMIC_JOINTS];
    if (!read_values(expected, values, sizeof(values) / sizeof(values[0]))) return 0;
    for (uint16_t joint = 0; joint < MIMIC_JOINTS; joint++) fm_set_joint(policy, joint, values[joint], values[MIMIC_JOINTS + joint]);
    fm_set_root(policy, values + 2 * MIMIC_JOINTS, values + 2 * MIMIC_JOINTS + AXES);
    if (!fm_step(policy, now_ms)) return -1;
    return compare("mimic", now_ms, policy->target, values + 2 * MIMIC_JOINTS + 2 * AXES, MIMIC_JOINTS);
}

static int run(const char* folder, const char* name, fm_check check) {
    char path[512];
    long size = 0;
    snprintf(path, sizeof(path), "%s/%s_model.safetensors", folder, name);
    unsigned char* bytes = read_file(path, &size);
    fm_policy policy;
    int status = bytes ? fm_load(&policy, bytes, (uint32_t)size) : -1;
    if (status != FM_OK) {
        printf("%s model did not load: %d\n", name, status);
        return 1;
    }
    snprintf(path, sizeof(path), "%s/%s_expected.txt", folder, name);
    FILE* expected = fopen(path, "r");
    int steps = 0, result;
    while ((result = check(&policy, expected, (uint32_t)steps * STEP_MS)) == 1) steps++;
    fclose(expected);
    free(bytes);
    if (result < 0 || steps == 0) return 1;
    printf("%s: %d steps match, %u inputs measured, %u outputs\n", name, steps, (unsigned)policy.measured_count, (unsigned)policy.act_dim);
    return 0;
}

int main(int argc, char** argv) {
    const char* folder = argc > 1 ? argv[1] : "tests";
    return run(folder, "task", check_task) | run(folder, "mimic", check_mimic) | run(folder, "memory", check_task);
}
