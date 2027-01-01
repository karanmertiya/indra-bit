// Each int32 stores eight consecutive weights, least significant nibble first.
#include <immintrin.h>
#include <cstdint>

extern "C" void gemv(const int32_t* codes, const uint16_t* scales,
                     const uint16_t* offsets, const float* x, float* y,
                     int rows, int cols, int group) {
    const auto shifts = _mm256_setr_epi32(0,4,8,12,16,20,24,28);
    for (int r = 0; r < rows; ++r) {
        auto acc = _mm256_setzero_ps();
        for (int start = 0; start < cols; start += group) {
            float s = _cvtsh_ss(*scales++);
            auto scale = _mm256_set1_ps(s);
            auto bias = _mm256_set1_ps(offsets ? _cvtsh_ss(*offsets++) : -8*s);
            for (int j = start; j < start + group; j += 8) {
                auto word = _mm256_set1_epi32(*codes++);
                auto q = _mm256_and_si256(_mm256_srlv_epi32(word, shifts),
                                          _mm256_set1_epi32(15));
                auto w = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), scale, bias);
                acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x+j), acc);
            }
        }
        auto sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc,1));
        sum = _mm_hadd_ps(sum, sum);
        y[r] = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
    }
}
