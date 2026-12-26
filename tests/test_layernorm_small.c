#include <math.h>
#include <stdio.h>
#include "kernels.h"

// Fill an output with junk before each test, so a layer norm that forgets to
// write some entries can't pass by luck.
static void poison(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = 999.0f;
    }
}

// Compare got with want (a difference up to 1e-5 counts as equal).
// Prints PASS or FAIL with the values. Returns 1 on FAIL, 0 on PASS.
static int check(const char *name, const float *got, const float *want, int R, int C) {
    int bad = 0;
    for (int i = 0; i < R * C; i++) {
        if (!(fabsf(got[i] - want[i]) <= 1e-5f)) {   // written this way so NaN counts as a failure
            bad = 1;
        }
    }

    printf("%-36s %s\n", name, bad ? "FAIL" : "PASS");
    for (int r = 0; r < R; r++) {
        printf("    row %d got: ", r);
        for (int c = 0; c < C; c++) {
            printf("%.6f ", got[r*C + c]);
        }
        printf("\n");
    }
    if (bad) {
        printf("    want:      ");
        for (int i = 0; i < R * C; i++) {
            printf("%.6f ", want[i]);
        }
        printf("\n");
    }
    return bad;
}

int main(void) {
    int failures = 0;
    const float eps = 1e-5f;

    float ones[4]  = {1, 1, 1, 1};
    float zeros[4] = {0, 0, 0, 0};
    float want1[4] = {-1.341635f, -0.447212f, 0.447212f, 1.341635f};   // layer norm of [1, 2, 3, 4]

    // Case 1: the worked example, gamma all 1, beta all 0.
    float x1[4] = {1, 2, 3, 4};
    float out1[4];
    poison(out1, 4);
    layernorm_rows(out1, x1, ones, zeros, 1, 4, eps);
    failures += check("case 1  [1, 2, 3, 4]", out1, want1, 1, 4);

    // Case 2: same input, gamma all 2, beta all 1.
    float twos[4] = {2, 2, 2, 2};
    float out2[4];
    float want2[4] = {-1.683271f, 0.105576f, 1.894424f, 3.683271f};
    poison(out2, 4);
    layernorm_rows(out2, x1, twos, ones, 1, 4, eps);
    failures += check("case 2  [1, 2, 3, 4], gamma 2, beta 1", out2, want2, 1, 4);

    // Case 3: all equal, so the variance is 0. eps stops a divide by zero,
    // and the output is exactly beta.
    float x3[4] = {5, 5, 5, 5};
    float beta3[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    float out3[4];
    poison(out3, 4);
    layernorm_rows(out3, x3, ones, beta3, 1, 4, eps);
    failures += check("case 3  [5, 5, 5, 5], beta 0.1..0.4", out3, beta3, 1, 4);

    // Case 4: values near 1000. Same answer as case 1, since shifting every
    // value by the same amount doesn't change layer norm.
    float x4[4] = {1001, 1002, 1003, 1004};
    float out4[4];
    poison(out4, 4);
    layernorm_rows(out4, x4, ones, zeros, 1, 4, eps);
    failures += check("case 4  [1001, 1002, 1003, 1004]", out4, want1, 1, 4);

    // Case 5: two rows (cases 1 and 4). Each row is normalized on its own,
    // and gamma/beta are the same 4 values for both rows.
    float x5[8] = {1, 2, 3, 4, 1001, 1002, 1003, 1004};
    float out5[8];
    float want5[8];
    for (int i = 0; i < 8; i++) {
        want5[i] = want1[i % 4];
    }
    poison(out5, 8);
    layernorm_rows(out5, x5, ones, zeros, 2, 4, eps);
    failures += check("case 5  two rows", out5, want5, 2, 4);

    // Case 6 (extra): in place, out and x are the same array.
    float x6[4] = {1, 2, 3, 4};
    layernorm_rows(x6, x6, ones, zeros, 1, 4, eps);
    failures += check("case 6  in place", x6, want1, 1, 4);

    // Case 7 (extra): values near 10000. Also the same answer as case 1.
    // This is the one that catches the one-pass variance shortcut (average of
    // x^2 minus mean^2): the squares are near 100 million, where float32 can
    // only store every 8th whole number, so the difference gets lost.
    float x7[4] = {10001, 10002, 10003, 10004};
    float out7[4];
    poison(out7, 4);
    layernorm_rows(out7, x7, ones, zeros, 1, 4, eps);
    failures += check("case 7  [10001, 10002, 10003, 10004]", out7, want1, 1, 4);

    if (failures > 0) {
        printf("%d case(s) failed\n", failures);
    }
    return failures;   // 0 = all passed; anything else makes `make test` stop
}
