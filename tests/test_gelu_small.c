#include <math.h>
#include <stdio.h>
#include "kernels.h"

// Fill an output with junk before each test, so a gelu that forgets to
// write some entries can't pass by luck.
static void poison(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = 999.0f;
    }
}

// Compare got with want (a difference up to 1e-6 counts as equal).
// Prints PASS or FAIL with every input, output and expected value.
// Returns 1 on FAIL, 0 on PASS.
static int check(const char *name, const float *x, const float *got, const float *want, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++) {
        if (!(fabsf(got[i] - want[i]) <= 1e-6f)) {   // written this way so NaN counts as a failure
            bad = 1;
        }
    }
    printf("%-28s %s\n", name, bad ? "FAIL" : "PASS");
    for (int i = 0; i < n; i++) {
        printf("    gelu(%5.1f) = %10.6f   want %10.6f%s\n",
               x[i], got[i], want[i], (fabsf(got[i] - want[i]) <= 1e-6f) ? "" : "   <-- wrong");
    }
    return bad;
}

int main(void) {
    int failures = 0;

    // Case 1: the six values from the table, with extra digits so rounding
    // the table to 6 places doesn't eat into the 1e-6 tolerance.
    // The textbook (erf) GELU fails here: at x = -3 it gives -0.004050.
    float x1[6]    = {-3.0f, -1.0f, 0.0f, 0.5f, 1.0f, 3.0f};
    float want1[6] = {-0.003637392f, -0.158808009f, 0.0f, 0.345714010f, 0.841191991f, 2.996362608f};
    float out1[6];
    poison(out1, 6);
    gelu(out1, x1, 6);
    failures += check("case 1  table values", x1, out1, want1, 6);

    // Case 2 (extra): big inputs. Big positive passes straight through,
    // big negative becomes 0, and neither turns into nan or inf.
    float x2[2]    = {10.0f, -10.0f};
    float want2[2] = {10.0f, 0.0f};
    float out2[2];
    poison(out2, 2);
    gelu(out2, x2, 2);
    failures += check("case 2  big inputs", x2, out2, want2, 2);

    // Case 3 (extra): in place, out and x are the same array.
    float x3[6] = {-3.0f, -1.0f, 0.0f, 0.5f, 1.0f, 3.0f};
    gelu(x3, x3, 6);
    failures += check("case 3  in place", x1, x3, want1, 6);

    if (failures > 0) {
        printf("%d case(s) failed\n", failures);
    }
    return failures;   // 0 = all passed; anything else makes `make test` stop
}
