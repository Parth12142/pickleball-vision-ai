#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define PICKVIZ_X86_SIMD
#endif

namespace {
void pack_tail(const std::uint8_t* input, float* red, float* green, float* blue,
               int start, int width, const float* values) {
    for (int x = start; x < width; ++x) {
        blue[x] = values[input[3 * x]];
        green[x] = values[input[3 * x + 1]];
        red[x] = values[input[3 * x + 2]];
    }
}

#ifdef PICKVIZ_X86_SIMD
__attribute__((target("avx512f,avx512bw,avx512vbmi")))
void pack_avx512(const std::uint8_t* input, std::ptrdiff_t pitch, int width, int height,
                 float* output, const float* values) {
    // The first 16 shuffle bytes select offsets 0, 3, 6, ..., 45 from 16 BGR pixels.
    const __m512i blue_indices = _mm512_setr_epi32(
        0x09060300, 0x15120f0c, 0x211e1b18, 0x2d2a2724, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i green_indices = _mm512_add_epi8(blue_indices, _mm512_set1_epi8(1));
    const __m512i red_indices = _mm512_add_epi8(blue_indices, _mm512_set1_epi8(2));
    constexpr __mmask64 first_48_bytes = (std::uint64_t{1} << 48) - 1;
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    for (int y = 0; y < height; ++y) {
        const auto* row = input + y * pitch;
        auto* red = output + static_cast<std::size_t>(y) * width;
        auto* green = red + plane;
        auto* blue = green + plane;
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            const __m512i pixels = _mm512_maskz_loadu_epi8(first_48_bytes, row + 3 * x);
            const __m512i r = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi8(red_indices, pixels)));
            const __m512i g = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi8(green_indices, pixels)));
            const __m512i b = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi8(blue_indices, pixels)));
            _mm512_storeu_ps(red + x, _mm512_i32gather_ps(r, values, 4));
            _mm512_storeu_ps(green + x, _mm512_i32gather_ps(g, values, 4));
            _mm512_storeu_ps(blue + x, _mm512_i32gather_ps(b, values, 4));
        }
        pack_tail(row, red, green, blue, x, width, values);
    }
}
#endif
}  // namespace

extern "C" void pickviz_pack_bgr8_to_rgb_f32(const std::uint8_t* input, std::ptrdiff_t pitch,
                                              int width, int height, float* output,
                                              const float* values) {
#ifdef PICKVIZ_X86_SIMD
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vbmi")) {
        pack_avx512(input, pitch, width, height, output, values);
        return;
    }
#endif
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    for (int y = 0; y < height; ++y) {
        auto* red = output + static_cast<std::size_t>(y) * width;
        pack_tail(input + y * pitch, red, red + plane, red + 2 * plane, 0, width, values);
    }
}
