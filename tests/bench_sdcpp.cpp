// Standalone benchmark against stable-diffusion.cpp. See FINAL_REPORT.md for build and replay.
#include "stable-diffusion.h"
#include "core/rng_mt19937.hpp"
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

static int positive_int(const char *arg) {
    int value = 0;
    const char *end = arg + std::strlen(arg);
    const auto result = std::from_chars(arg, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 1) {
        std::fprintf(stderr, "expected a positive integer, got '%s'\n", arg);
        std::exit(2);
    }
    return value;
}

static void check(sd_status_t rc) {
    if (rc != SD_STATUS_OK) {
        std::fprintf(stderr, "error: %s\n", sd_get_last_error());
        std::exit(1);
    }
}
static void log_msg(sd_log_level_t level, const char *msg, void *) {
    if (level >= SD_LOG_INFO) std::fprintf(stderr, "%s\n", msg);
}
using Clock = std::chrono::steady_clock;

static void capture(const sd_tensor_t *rgb, int size, Clock::time_point start, int i,
                    const char *filename, std::vector<unsigned char> &first) {
    if (!rgb || sd_tensor_type(rgb) != SD_TENSOR_U8 || sd_tensor_rank(rgb) != 3 ||
        sd_tensor_dim(rgb, 0) != 3 || sd_tensor_dim(rgb, 1) != size || sd_tensor_dim(rgb, 2) != size ||
        sd_tensor_byte_size(rgb) != 3 * size_t(size) * size) std::exit(3);
    auto *bytes = static_cast<const unsigned char *>(sd_tensor_data(rgb));
    size_t n = sd_tensor_byte_size(rgb);
    const double sec = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("BENCH run=%d seconds=%.6f\n", i + 1, sec);
    std::fflush(stdout);
    if (i == 0) {
        first.assign(bytes, bytes + n);
        FILE *fp = std::fopen(filename, "wb");
        if (!fp) std::exit(4);
        std::fprintf(fp, "P6\n%d %d\n255\n", size, size);
        if (std::fwrite(bytes, 1, n, fp) != n || std::fclose(fp) != 0) std::exit(4);
    } else if (std::memcmp(first.data(), bytes, n) != 0) {
        std::fprintf(stderr, "RGB differs on run %d\n", i + 1);
    }
}

static int replay(const char *path, int size, int runs, const char *output) {
    std::ifstream file(path);
    if (!file) return 4;
    std::ostringstream contents;
    contents << file.rdbuf();
    const auto source = contents.str();
    auto *ctx = sd_dgl_ctx_create();
    const char *threads = std::getenv("SDZIG_THREADS");
    if (!ctx || !sd_dgl_ctx_set(ctx, "n_threads", threads ? threads : "12")) return 1;
    std::vector<unsigned char> first;
    for (int i = 0; i < runs; ++i) {
        const auto start = Clock::now();
        sd_dgl_result_t *result = nullptr;
        check(sd_dgl_run(ctx, source.c_str(), nullptr, 0, &result));
        capture(sd_dgl_result_tensor(result, "image"), size, start, i, output, first);
        sd_dgl_result_free(result);
    }
    sd_dgl_ctx_free(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && std::strcmp(argv[1], "--write-noise") == 0) {
        const int size = positive_int(argv[2]);
        if (size > 4096 || size % 8) return 2;
        auto noise = MT19937RNG(42).randn(4 * (size / 8) * (size / 8));
        FILE *fp = std::fopen(argv[3], "wb");
        if (!fp) return 4;
        const bool ok = std::fwrite(noise.data(), sizeof(float), noise.size(), fp) == noise.size();
        return std::fclose(fp) == 0 && ok ? 0 : 4;
    }
    if (argc == 6 && std::strcmp(argv[1], "--graph") == 0) {
        return replay(argv[2], positive_int(argv[3]), positive_int(argv[4]), argv[5]);
    }
    if (argc != 8) {
        std::fprintf(stderr, "usage: bench_sdcpp <model-dir> <device> <f32|native> <size> <steps> <runs> <output.ppm>\n"
                             "       bench_sdcpp --write-noise <size> <output.f32>\n"
                             "       bench_sdcpp --graph <program.dgl> <size> <runs> <output.ppm>\n");
        return 2;
    }

    if (std::strcmp(argv[3], "f32") != 0 && std::strcmp(argv[3], "native") != 0) {
        std::fprintf(stderr, "weight type must be f32 or native\n");
        return 2;
    }
    const int size = positive_int(argv[4]);
    const int steps = positive_int(argv[5]);
    const int runs = positive_int(argv[6]);
    if (steps > 999 || size > 4096 || size % 8) return 2;
    sd_set_log_callback(log_msg, nullptr, false);
    char devices[4096] = {};
    sd_list_devices(devices, sizeof(devices));
    std::fprintf(stderr, "Devices: %s\n", devices);
    auto *config = sd_ctx_opt_create();
    check(sd_opt_set_string(config, "model_path", argv[1]));
    check(sd_opt_set_string(config, "backend", argv[2]));
    check(sd_opt_set_string(config, "params_backend", argv[2]));
    const char *threads = std::getenv("SDZIG_THREADS");
    check(sd_opt_set_int(config, "n_threads", threads ? positive_int(threads) : 12));
    if (std::strcmp(argv[3], "native") != 0) check(sd_opt_set_string(config, "wtype", argv[3]));
    check(sd_opt_set_string(config, "rng_type", "cpu"));
    sd_ctx_t *ctx = nullptr;
    check(sd_ctx_create(config, &ctx));
    sd_opt_free(config);
    auto *image = sd_img_gen_opt_create();
    check(sd_opt_set_string(image, "prompt", "a photo of an astronaut riding a horse on mars"));
    check(sd_opt_set_int(image, "width", size));
    check(sd_opt_set_int(image, "height", size));
    check(sd_opt_set_int(image, "seed", 42));
    check(sd_opt_set_int(image, "clip_skip", 1));
    check(sd_opt_set_float(image, "sample.guidance.txt_cfg", 7.5));
    check(sd_opt_set_int(image, "sample.steps", steps));
    check(sd_opt_set_string(image, "sample.method", "ddim_trailing"));
    check(sd_opt_set_float(image, "sample.eta", 0.0));
    // Match the SD1.5 leading timestep indices in sdzig. The public C API
    // requires a terminal zero sigma. sdzig's final alpha is alpha_bar[0].
    float sigmas_by_t[1000];
    float ac = 1.0f;
    for (int t = 0; t < 1000; ++t) {
        const float root = std::sqrt(0.00085f) + float(t) / 999 * (std::sqrt(0.012f) - std::sqrt(0.00085f));
        ac *= 1.f - root * root;
        sigmas_by_t[t] = std::sqrt((1.f - ac) / ac);
    }
    std::vector<float> sigmas(steps + 1);
    for (int i = 0; i < steps; ++i) sigmas[i] = sigmas_by_t[1 + (steps - 1 - i) * (1000 / steps)];
    check(sd_opt_set_floats(image, "sample.sigmas", sigmas.data(), sigmas.size()));
    std::vector<unsigned char> first;
    for (int i = 0; i < runs; ++i) {
        auto start = Clock::now();
        sd_result_t *result = nullptr;
        check(sd_generate_image(ctx, image, &result));
        const sd_tensor_t *rgb = sd_result_get_image(result, 0);
        capture(rgb, size, start, i, argv[7], first);
        if (i == 0) std::fprintf(stderr, "program:\n%s\n", sd_result_get_generation_info(result, 0));
        sd_result_free(result);
    }
    sd_opt_free(image);
    sd_ctx_free(ctx);
}
