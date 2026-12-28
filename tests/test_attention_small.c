#include <math.h>
#include <stdio.h>
#include "kernels.h"

// Day 9's two hand-worked examples: 3 tokens, head size 2.
// Each array is [3, 2], row-major (one row per token).
static const float Q1[6] = {1, 0,  0, 1,  1, 1};
static const float K1[6] = {0, 1,  1, 0,  1, 1};
static const float V1[6] = {1, 2,  3, 4,  4, 6};
static const float WANT1[6] = {1.0f, 2.0f,  1.660477f, 2.660477f,  3.006980f, 4.510470f};

static const float Q2[6] = {3, 1,  4, 3,  1, 1};
static const float K2[6] = {2, 3,  1, 4,  0, 1};
static const float V2[6] = {2, 2,  1, 6,  0, 2};
static const float WANT2[6] = {2.0f, 2.0f,  1.669762f, 3.320954f,  1.456943f, 3.942591f};

// Fill an output with junk before each test, so code that forgets to
// write some entries can't pass by luck.
static void poison(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = 999.0f;
    }
}

// Compare got with want, R rows of C numbers (a difference up to 1e-5 counts as equal).
// Prints PASS or FAIL with the rows. Returns 1 on FAIL, 0 on PASS.
static int check(const char *name, const float *got, const float *want, int R, int C) {
    int bad = 0;
    for (int i = 0; i < R * C; i++) {
        if (!(fabsf(got[i] - want[i]) <= 1e-5f)) {   // written this way so NaN counts as a failure
            bad = 1;
        }
    }
    printf("%-44s %s\n", name, bad ? "FAIL" : "PASS");
    for (int r = 0; r < R; r++) {
        printf("    row %d got: ", r);
        for (int c = 0; c < C; c++) {
            printf("%9.6f ", got[r*C + c]);
        }
        if (bad) {
            printf("  want: ");
            for (int c = 0; c < C; c++) {
                printf("%9.6f ", want[r*C + c]);
            }
        }
        printf("\n");
    }
    return bad;
}

int main(void) {
    int failures = 0;
    float out[12];

    // ---- attention_head on its own ----
    poison(out, 6);
    attention_head(out, Q1, K1, V1, 3, 2);
    failures += check("attention_head: worked example", out, WANT1, 3, 2);

    poison(out, 6);
    attention_head(out, Q2, K2, V2, 3, 2);
    failures += check("attention_head: your-turn example", out, WANT2, 3, 2);

    // ---- attention with 1 head (C = 2) ----
    // qkv rows are [ q | k | v ], so each row is 6 numbers. Same answer as attention_head.
    float qkv1[18];
    for (int t = 0; t < 3; t++) {
        for (int d = 0; d < 2; d++) {
            qkv1[t*6 + 0 + d] = Q1[t*2 + d];
            qkv1[t*6 + 2 + d] = K1[t*2 + d];
            qkv1[t*6 + 4 + d] = V1[t*2 + d];
        }
    }
    poison(out, 6);
    attention(out, qkv1, 3, 2, 1);
    failures += check("attention, 1 head (C = 2)", out, WANT1, 3, 2);

    // ---- attention with 2 heads (C = 4, head size 2) ----
    // Head 0 gets the worked example, head 1 gets the your-turn example.
    // Each qkv row is [ q(head 0) q(head 1) | k(head 0) k(head 1) | v(head 0) v(head 1) ],
    // 12 numbers. Each out row should be [ head 0's row | head 1's row ].
    // If this fails but the 1-head test passes, your head offsets are wrong.
    float qkv2[36];
    float want_2h[12];
    for (int t = 0; t < 3; t++) {
        for (int d = 0; d < 2; d++) {
            qkv2[t*12 + 0 + 0 + d] = Q1[t*2 + d];   // q, head 0
            qkv2[t*12 + 0 + 2 + d] = Q2[t*2 + d];   // q, head 1
            qkv2[t*12 + 4 + 0 + d] = K1[t*2 + d];   // k, head 0
            qkv2[t*12 + 4 + 2 + d] = K2[t*2 + d];   // k, head 1
            qkv2[t*12 + 8 + 0 + d] = V1[t*2 + d];   // v, head 0
            qkv2[t*12 + 8 + 2 + d] = V2[t*2 + d];   // v, head 1
            want_2h[t*4 + 0 + d] = WANT1[t*2 + d];
            want_2h[t*4 + 2 + d] = WANT2[t*2 + d];
        }
    }
    poison(out, 12);
    attention(out, qkv2, 3, 4, 2);
    failures += check("attention, 2 heads (C = 4)", out, want_2h, 3, 4);

    if (failures > 0) {
        printf("%d case(s) failed\n", failures);
    }
    return failures;   // 0 = all passed; anything else makes `make test` stop
}
