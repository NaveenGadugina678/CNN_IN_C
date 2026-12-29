#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "mat/mat.h"
#include "rng/rng.h"
#include "plt/plt.h"

#define BYTE 8
#define MAX_DIM 3
#define BATCH 32
#define KERNELS 32

#define DEBUG 0

uint8_t *read_idx(char *filename, size_t *n, size_t *dims) {
    // Read the Data
    FILE *fp = fopen(filename, "rb");

    if (fp == NULL) {
        perror("file doesn't exist\n");
    }   

    uint8_t magic[4]; // Headr: 1 integer := 32 bits := 4 bytes
    fread(magic, sizeof *magic, 4, fp);

    // read in the dimensions
    *n = magic[3];
    uint32_t dims_msb[*n];
    fread(dims_msb, sizeof *dims_msb, *n, fp);
    size_t buf_len = 1;
    for (size_t i = 0 ; i < *n ; ++i) {

        // conversion from big endian to little endian.
        // big endian    : 1 in 2 byte will look like 000000000 00000001 MSB
        // little endian : 1 in 2 byte will look like 000000001 00000000 LSB
        uint8_t *bytes = (uint8_t*)(&dims_msb[i]);

        dims[i] = 0;
        dims[i] |= bytes[0] << 3 * BYTE;
        dims[i] |= bytes[1] << 2 * BYTE;
        dims[i] |= bytes[2] << 1 * BYTE;
        dims[i] |= bytes[3] << 0 * BYTE;

        buf_len *= dims[i];
    }

    uint8_t *buf = malloc(buf_len * sizeof *buf); // use arena for better memory management
    size_t buf_bytes_read = fread(buf, sizeof *buf, buf_len, fp);
    printf("buf bytes read: %zu\n", buf_bytes_read);

    fclose(fp);

    return buf;
}

void create_image(uint8_t *buf, size_t HEIGHT, size_t WIDTH, size_t idx) {
    FILE *fp = fopen("image.pgm","wb");
    if (fp == NULL) {
        fprintf(stderr, "Nothin happened :/");
        exit(1);
    }

    fprintf(fp, "P5\n");
    fprintf(fp, "%zu %zu\n", WIDTH, HEIGHT);
    fprintf(fp, "255\n");

    size_t pixels_written = fwrite(buf + 784 * idx, 1, HEIGHT * WIDTH, fp);
    printf("Wrote %zu pixels image.\n", pixels_written);

    fclose(fp);
}

Mat mat_alloc(size_t rows, size_t cols) {
    float *data = malloc(rows * cols * sizeof *data);
    Mat m = mat_new(rows, cols, data);

    return m;
}

void data_copy(Mat to, Mat from, size_t st_row, size_t st_col) {
    for (size_t i = 0 ; i < to.rows ; ++i) {
        for (size_t j = 0 ; j < to.cols ; ++j) {
            to.data[j + to.cols * i] = from.data[(j + st_col) + from.cols * (i + st_row)];       
        }
    }
}

float max_pool(Mat m, uint32_t row_sz, uint32_t col_sz, uint32_t st_row, uint32_t st_col) {
    float max_ele = -INFINITY;
    for (size_t i = 0 ; i < row_sz ; ++i) {
        for (size_t j = 0 ; j < col_sz ; ++j) {
           max_ele = max_ele < m.data[(j + st_row) + (st_col + i) * m.cols] ? m.data[(j + st_row) + (st_col + i) * m.cols] : max_ele; 
        }
    }

    return max_ele;
}

int main(void) {

    printf("==== MNIST ====\n");

    // DEBUG Write an image
    size_t xs_n, xs_dims[MAX_DIM];
    uint8_t *xs_buf = read_idx("data/train-images-idx3-ubyte", &xs_n, xs_dims);
    size_t ys_n, ys_dims[MAX_DIM];
    uint8_t *ys_buf = read_idx("data/train-labels-idx1-ubyte", &ys_n, ys_dims);

    // create_image(xs_buf, xs_dims[1], xs_dims[2], 30);

    // Convert the Data
    Mat xs = mat_alloc(xs_dims[0], xs_dims[1] * xs_dims[2]);
    for (size_t i = 0 ; i < xs_dims[0] * 784 ; ++i) {
        xs.data[i] = xs_buf[i] / 255.0f;
    }

    // size_t idx = 9;
    // Mat img = mat_new(xs_dims[1], xs_dims[2], xs.data + 784 * idx);
    

    Mat ys = mat_alloc(1, ys_dims[0]);
    for (size_t i = 0 ; i < ys_dims[0] ; ++i) {
        ys.data[i] = (float)ys_buf[i];
    }

#if DEBUG
    plt_mat(img);
    printf("%.2f\n", ys.data[idx]);
#endif

    // Setup convolution neural network
    // First - convolution layer 

    Mat kernels = mat_alloc(32, 3 * 3);
    mat_gen(kernels, rng_norm);
    Mat mac1 = mat_alloc(BATCH * KERNELS, 26 * 26); // matrix after convolution
    
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    for (size_t i = 0 ; i < BATCH ; ++i) {
        Mat img = mat_new(xs_dims[1], xs_dims[2], xs.data + xs.rstrd * i);
        for (size_t j = 0 ; j < KERNELS ; ++j) {
            Mat kernel = mat_new(3, 3, kernels.data + kernels.rstrd * j);
            for (size_t row = 0 ; row < 26 ; ++row){
                for (size_t col = 0 ; col < 26 ; ++col) {
                    Mat prod = {.rows = 3, .cols = 3, .data = (float[3 * 3]){}};
                    Mat img_part = {.rows = 3, .cols = 3, .data = (float[3 * 3]){}};
                    data_copy(img_part, img, row, col);
                    mat_hdmrd_mul(prod, img_part, kernel);
                    mac1.data[col + (row * 26) + (j * 26 * 26) + (i * 26 * 26 * KERNELS)] = mat_tot(prod);
                }
            }
        }
    }

    uint64_t dur_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) - start;
    float dur_s = dur_ns / 1e9;
    printf("layer 1 dur: %.4fs\n", dur_s);
    
    // Second - Max pooling layer
    // Third - convolution layer 
    // Fourth - Max pooling layer
    // Fifth - Dense layer
    // Training loop
    // Test
    return 0;
}
