#include <math.h>
#include <stdio.h>
#include "kernels.h"

// Fill an output with junk before each test, so a matmul that forgets to
// reset its output can't pass by luck. ("static" = only used in this file.)
static void poison(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = 999.0f;
    }
}

// Compare got with want (a difference up to 1e-6 counts as equal).
// Prints PASS or FAIL with both arrays. Returns 1 on FAIL, 0 on PASS.
static int check(const char *name, const float *got, const float *want, int n) {
    for (int i = 0; i < n; i++) {
        if (fabsf(got[i] - want[i]) > 1e-6f) {
            printf("%-28s FAIL\n", name);
            printf("    got: ");
            for (int j = 0; j < n; j++) printf("%g ", got[j]);
            printf("\n    want:");
            for (int j = 0; j < n; j++) printf(" %g", want[j]);
            printf("\n");
            return 1;
        }
    }
    printf("%-28s PASS\n", name);
    return 0;
}

int main(void) {
    int failures = 0;

    // Shared inputs for cases 1 and 2: A is 2x3, B is 3x2.
    float A1[6] = {1, 2, 3, 4, 5, 6};
    float B1[6] = {7, 8, 9, 10, 11, 12};

    // Case 1: the worked example, no bias.
    float out1[4];
    float want1[4] = {58, 64, 139, 154};
    poison(out1, 4);
    matmul(out1, A1, B1, NULL, 2, 3, 2);
    failures += check("case 1  2x3 @ 3x2", out1, want1, 4);

    // Case 2: same, plus one bias value per output column.
    float bias2[2] = {0.5f, -1.0f};
    float out2[4];
    float want2[4] = {58.5f, 63.0f, 139.5f, 153.0f};
    poison(out2, 4);
    matmul(out2, A1, B1, bias2, 2, 3, 2);
    failures += check("case 2  2x3 @ 3x2 + bias", out2, want2, 4);

    // Case 3: 1x1 times 1x1.
    float A3[1] = {2};
    float B3[1] = {3};
    float out3[1];
    float want3[1] = {6};
    poison(out3, 1);
    matmul(out3, A3, B3, NULL, 1, 1, 1);
    failures += check("case 3  1x1 @ 1x1", out3, want3, 1);

    // Case 4: every size different, so mixing up K and N fails.
    // A is 2x5 of all ones; B is 5x3 with B[k][j] = k + j.
    float A4[10];
    for (int i = 0; i < 10; i++) {
        A4[i] = 1.0f;
    }
    float B4[15];
    for (int k = 0; k < 5; k++) {
        for (int j = 0; j < 3; j++) {
            B4[k*3 + j] = (float)(k + j);
        }
    }
    float out4[6];
    float want4[6] = {10, 15, 20, 10, 15, 20};
    poison(out4, 6);
    matmul(out4, A4, B4, NULL, 2, 5, 3);
    failures += check("case 4  2x5 @ 5x3", out4, want4, 6);

    if (failures > 0) {
        printf("%d case(s) failed\n", failures);
    }
    return failures;   // 0 = all passed; anything else makes `make test` stop
}
