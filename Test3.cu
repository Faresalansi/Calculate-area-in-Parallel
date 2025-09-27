#include <iostream>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

__device__ float f(float x) {
    return x * x;
}

__global__ void kernel(float a, float b, float m, float larea, float rarea, float* res) {
    int tid = threadIdx.x;

    float xl = a *(1-tid)+m*tid;
    float xr = m *(1-tid)+b*tid;
    float area = larea *(1-tid)+rarea*tid;

    float new_m = (xl + xr) / 2.0f;
    float new_larea = (f(xl) + f(new_m)) * (new_m - xl) / 2.0f;
    float new_rarea = (f(xr) + f(new_m)) * (xr - new_m) / 2.0f;

     float local_res=0;

    if (fabsf((new_larea + new_rarea) - area) <= 0.0001f) {
        local_res = new_larea + new_rarea;
    } else {
        kernel<<<1, 2>>>(xl, xr, new_m, new_larea, new_rarea,&local_res);
        cudaDeviceSynchronize();
    }
    atomicAdd(res, local_res);
}

int main() {
    float a, b;
    
    // Keep asking until valid input is received
    do {
        printf("Enter interval a and b (a < b): ");
        scanf("%f %f", &a, &b);

        if (a >= b) {
            printf("Invalid input: a must be less than b.\n");
        }
    } while (a >= b);

    float m = (a + b) / 2.0f;
    
    float fa = a * a;
    float fb = b * b;
    float fm = m * m;

    float larea = (fa + fm) * (m - a) / 2.0f;
    float rarea = (fm + fb) * (b - m) / 2.0f;
    float full_area = (fa + fb) * (b - a) / 2.0f;
    

    float* d_local_res;
    float h_result = 0.0f;
    cudaMalloc(&d_local_res, sizeof(float));
    cudaMemset(d_local_res, 0, sizeof(float));

    if (fabsf((larea + rarea) - full_area) > 0.0001f) {
        kernel<<<1, 2>>>(a, b, m, larea, rarea, d_local_res);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_result, d_local_res, sizeof(float), cudaMemcpyDeviceToHost);
    } else {
        h_result = larea + rarea;
    }

    cudaFree(d_local_res);

    printf("Approximate integral of f(x)=x^2 from %.2f to %.2f is: %.6f\n", a, b, h_result);
    return 0;
