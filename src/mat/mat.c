#include "mat.h"
#include <assert.h>
#include <stdio.h>
#include <stddef.h>
#include <string.h>

Mat mat_new(uint32_t rows, uint32_t cols, float *data) {
    Mat m = {.rows = rows, .cols = cols, .rstrd = cols, .cstrd = 1, .data = data};
    return m;
}

void mat_set(Mat dst, float val) {
    for (size_t i = 0 ; i < dst.rows * dst.cols ; i++) {
        dst.data[i] = val;
    }
}

void mat_cpy(Mat dst, Mat src) {
    assert(dst.rows >= src.rows);
    assert(dst.cols >= src.cols);

    for (size_t i = 0 ; i < src.rows ; ++i) {
        for (size_t j = 0 ; j < src.cols ; ++j) {
            dst.data[i * dst.cols + j] = src.data[i * src.cols + j];
        }
    }
}

Mat mat_trp(Mat m) {
    m.rows += m.cols;
    m.cols =  m.rows - m.cols;
    m.rows -= m.cols;

    m.rstrd += m.cstrd;
    m.cstrd =  m.rstrd - m.cstrd;
    m.rstrd -= m.cstrd;

    return m;
}

float mat_tot(Mat m) {
    float sum = 0.0f;
    for (size_t i = 0 ; i < m.rows * m.cols ; ++i) {
        sum += m.data[i];
    } 

    return sum;
}

void mat_gen(Mat dst, float f(void)) {
    for (size_t i = 0 ; i < dst.rows * dst.cols ; i++) {
        dst.data[i] = f();
    }
}

void mat_fun(Mat dst, Mat src, float f(float)) {
    assert(dst.rows >= src.rows);
    assert(dst.cols >= src.cols);

    for (size_t i = 0 ; i < src.rows ; ++i) {
        for (size_t j = 0 ; j < src.cols ; ++j) {
            dst.data[i * dst.cols + j] = f(src.data[i * src.cols + j]);
        }
    } 
}

void mat_sub(Mat dst, Mat a, Mat b) {
    assert(dst.rows == a.rows);
    assert(dst.rows == b.rows);
    assert(dst.cols == a.cols);
    assert(dst.cols == b.cols);

    for (size_t i = 0 ; i < a.rows ; ++i) {
        for (size_t j = 0 ; j < a.cols ; ++j) {
            size_t idx = i * a.cols + j;
            dst.data[idx] = a.data[idx] - b.data[idx];
        }
    }
}

void mat_mul(Mat dst, Mat a, Mat b) {
    assert(dst.rows == a.rows);
    assert(dst.cols == b.cols);
    assert(a.cols == b.rows);

    memset(dst.data, 0, dst.rows * dst.cols * sizeof(*dst.data));

    for (size_t i = 0 ; i < a.rows ; i++) {
        for (size_t k = 0 ; k < a.cols ; k++) {
            for (size_t j = 0 ; j < b.cols ; j++) {
                dst.data[i * dst.rstrd + j * dst.cstrd] += a.data[i * a.rstrd + k * a.cstrd] * b.data[k * b.rstrd + j * b.cstrd];
            }
        }
    }
}

void mat_hdmrd_mul(Mat dst, Mat a, Mat b) {
    assert(dst.rows == a.rows);
    assert(dst.cols == a.cols);
    assert(dst.rows == b.rows);
    assert(dst.cols == b.cols);

    for (size_t i = 0 ; i < a.rows * a.cols ; ++i) {
        dst.data[i] = a.data[i] * b.data[i]; 
    }
}

void mat_mse(float* mse, Mat y_hat, Mat y) {
    assert(y_hat.rows == y.rows);
    assert(y_hat.cols == y.cols);

    float se = 0.0f;

    for(size_t i = 0 ; i < y.rows ; ++i) {
        for (size_t j = 0 ; j < y.cols ; ++j) {
            float diff = (y_hat.data[i * y.cols + j] - y.data[i * y.cols + j]);
            se +=  diff * diff;
        }
    }

    *mse = se / (float)(y.rows * y.cols);
}

void mat_print(Mat m) {
   for (size_t i = 0 ; i < m.rows ; i++) {
       for (size_t j = 0 ; j < m.cols ; j++) {
            printf(" %6.2f", m.data[i * m.cols + j]);
       }
       printf("\n");
   }
}
