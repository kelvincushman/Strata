// Run in an idle guest. No device reset or persistent configuration changes.
#include <cuda_runtime_api.h>
#include <cstdio>
#include <vector>

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(err)); \
    return 1; } } while (0)

int main() {
    int n = 0;
    CHECK(cudaGetDeviceCount(&n));
    if (n != 2) {
        std::fprintf(stderr, "Expected two visible GPUs, got %d. Select the pair with CUDA_VISIBLE_DEVICES.\n", n);
        return 1;
    }
    constexpr size_t bytes = 8 * 1024 * 1024;
    void* buf[2] = {};
    std::vector<unsigned char> data(bytes), result(bytes);
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp prop{};
        CHECK(cudaSetDevice(i));
        CHECK(cudaGetDeviceProperties(&prop, i));
        size_t free_bytes, total;
        CHECK(cudaMemGetInfo(&free_bytes, &total));
        int peer = 0;
        CHECK(cudaDeviceCanAccessPeer(&peer, i, 1-i));
        std::printf("GPU %d %s SM%d%d %d SMs, %zu/%zu MiB free, peer capable %d\n",
                    i, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    free_bytes >> 20, total >> 20, peer);
        if (prop.major != 8 || prop.minor != 0 || total < (75ULL << 30)) {
            std::fprintf(stderr, "Expected SM80 and at least 75 GiB per device.\n");
            return 1;
        }
        CHECK(cudaMalloc(&buf[i], bytes));
    }
    for (int src = 0; src < n; ++src) {
        int dst = 1-src;
        for (size_t j = 0; j < bytes; ++j)
            data[j] = static_cast<unsigned char>((j * 31) ^ (j >> 12) ^ (src * 137));
        CHECK(cudaSetDevice(src));
        CHECK(cudaMemcpy(buf[src], data.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpyPeer(buf[dst], dst, buf[src], src, bytes));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaSetDevice(dst));
        CHECK(cudaMemcpy(result.data(), buf[dst], bytes, cudaMemcpyDeviceToHost));
        if (data != result) {
            std::fprintf(stderr, "Data mismatch from GPU %d to %d\n", src, dst);
            return 1;
        }
        std::printf("GPU %d to %d copy verified\n", src, dst);
    }
    for (int i = 0; i < n; ++i) {
        CHECK(cudaSetDevice(i));
        CHECK(cudaFree(buf[i]));
    }
}
