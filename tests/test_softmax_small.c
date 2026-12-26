#include <math.h>
#include <stdio.h>
#include "kernels.h"

// Fill an output with junk before each test, so a softmax that forgets to
// write some entries can't pass by luck.
static void poison(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = 999.0f;
    }
}

// Compare got with want (a difference up to 1e-6 counts as equal), then check
// that every row of got sums to 1 within 1e-5. Prints PASS or FAIL.
// Returns 1 on FAIL, 0 on PASS.
static int check(const char *name, const float *got, const float *want, int R, int C) {
    int n = R * C;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        if (!(fabsf(got[i] - want[i]) <= 1e-6f)) {   // written this way so NaN counts as a failure
            bad = 1;
        }
    }
    for (int r = 0; r < R; r++) {
        float total = 0.0f;
        for (int c = 0; c < C; c++) {
            total += got[r*C + c];
        }
        if (!(fabsf(total - 1.0f) <= 1e-5f)) {
            bad = 1;
        }
    }

    printf("%-34s %s\n", name, bad ? "FAIL" : "PASS");
    for (int r = 0; r < R; r++) {
        float total = 0.0f;
        printf("    row %d got: ", r);
        for (int c = 0; c < C; c++) {
            printf("%.6f ", got[r*C + c]);
            total += got[r*C + c];
        }
        printf("  (sum %.6f)\n", total);
    }
    if (bad) {
        printf("    want:      ");
        for (int i = 0; i < n; i++) {
            printf("%.6f ", want[i]);
        }
        printf("\n");
    }
    return bad;
}

int main(void) {
    int failures = 0;
    float want123[3] = {0.090031f, 0.244728f, 0.665241f};   // softmax of [1, 2, 3]

    // Case 1: the worked example.
    float x1[3] = {1, 2, 3};
    float out1[3];
    poison(out1, 3);
    softmax_rows(out1, x1, 1, 3);
    failures += check("case 1  [1, 2, 3]", out1, want123, 1, 3);

    // Case 2: huge values. Without the max trick, expf overflows and this prints nan.
    float x2[3] = {1000, 1001, 1002};
    float out2[3];
    poison(out2, 3);
    softmax_rows(out2, x2, 1, 3);
    failures += check("case 2  [1000, 1001, 1002]", out2, want123, 1, 3);

    // Case 3: all equal, so every output is 1/4.
    float x3[4] = {5, 5, 5, 5};
    float out3[4];
    float want3[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    poison(out3, 4);
    softmax_rows(out3, x3, 1, 4);
    failures += check("case 3  [5, 5, 5, 5]", out3, want3, 1, 4);

    // Case 4: a masked position. The middle must come out exactly 0, not just close.
    float x4[3] = {2, -INFINITY, 1};
    float out4[3];
    float want4[3] = {0.731059f, 0.0f, 0.268941f};
    poison(out4, 3);
    softmax_rows(out4, x4, 1, 3);
    failures += check("case 4  [2, -inf, 1]", out4, want4, 1, 3);
    if (out4[1] != 0.0f) {
        printf("    masked entry is %g, must be exactly 0\n", out4[1]);
        failures += 1;
    }

    // Case 5: two rows. Each row is its own softmax, so both match case 1.
    float x5[6] = {1, 2, 3, 1000, 1001, 1002};
    float out5[6];
    float want5[6] = {0.090031f, 0.244728f, 0.665241f, 0.090031f, 0.244728f, 0.665241f};
    poison(out5, 6);
    softmax_rows(out5, x5, 2, 3);
    failures += check("case 5  two rows", out5, want5, 2, 3);

    // Case 6: in place (out and x are the same array).
    float x6[3] = {1, 2, 3};
    softmax_rows(x6, x6, 1, 3);
    failures += check("case 6  in place", x6, want123, 1, 3);

    if (failures > 0) {
        printf("%d case(s) failed\n", failures);
    }
    return failures;   // 0 = all passed; anything else makes `make test` stop
}
