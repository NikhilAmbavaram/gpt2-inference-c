/**
 * @file arrays.c
 * @brief Array helper tools
 */

#include <stdio.h>
#include <stdlib.h>

void  fill(float *a, int n, float value);
float sum(const float *a, int n);
float max(const float *a, int n);
void  scale(float *a, int n, float factor);
void  copy(float *dst, const float *src, int n);

int main(void) {
    float a[5] = {3, 1, 4, 1, 5};
    float b[5];
    int length = sizeof(a) / sizeof(a[0]);

    printf("a: ");
    for (int i = 0; i < length; i++) {
        printf("%f ", a[i]);
    }
    printf("\n");
    printf("sum: %f", sum(a, 5));
    printf("max: %f", max(a, 5));

    copy(b, a, 5);
    scale(b, 5, 2);

    printf("b: ");
    for (int i = 0; i < length; i++) {
        printf("%f ", b[i]);
    }
    printf("\n");

    printf("a: ");
    for (int i = 0; i < length; i++) {
        printf("%f ", a[i]);
    }
    printf("\n");

    fill(a, 5, 7);
    printf("a: ");
    for (int i = 0; i < length; i++) {
        printf("%f ", a[i]);
    }
    printf("\n");
    printf("sum: %f", sum(a, 5));

    //fill(a, 6, 0.0f);

    return EXIT_SUCCESS;
}

// set every element to value
void fill(float *a, int n, float value){ 
    for (int i = 0; i < n; i++){
        a[i] = value;
    }
}

// add all elements, return the total
float sum(const float *a, int n){
    float s = 0;
    for (int i = 0; i < n; i++){
        s += a[i];
    }
    return s;
}

// return the largest element (n is at least 1)
float max(const float *a, int n){
    float m = a[0];
    for (int i = 0; i < n; i++){
        if (a[i] > m){
            m = a[i];
        }
    }
    return m;
}

// multiply every element by factor
void  scale(float *a, int n, float factor){
    for (int i = 0; i < n; i++){
        a[i] = a[i] * factor;
    }
}

// copy n elements from src into dst
void  copy(float *dst, const float *src, int n){
    for (int i = 0; i < n; i++){
        dst[i] = src[i];
    }
}
