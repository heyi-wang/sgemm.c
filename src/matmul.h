#pragma once

void matmul(float* A, float* B, float* C, const int m, const int n, const int k);
void matmul_naive(float* A, float* B, float* C, const int m, const int n, const int k);
void kernel_init_accum(float* blockA_packed,
                       float* blockB_packed,
                       float* C,
                       int mr,
                       int nr,
                       int kc,
                       int N);
void kernel_accum(float* blockA_packed,
                  float* blockB_packed,
                  float* C,
                  int mr,
                  int nr,
                  int kc,
                  int N);