#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

class ForwardProfile {
    using Clock = std::chrono::steady_clock;
    static constexpr int event_count = 8;
    std::array<cudaEvent_t, event_count> events{};
    bool enabled = false;
    unsigned call = 0;
    int count = 0;
    double readback_wall_ms = 0.0;
    double allocation_wall_ms = 0.0;

    static void check(cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }

public:
    ForwardProfile() {
        const char* setting = std::getenv("DTU_FORWARD_PROFILE_EVERY");
        const long stride = setting ? std::strtol(setting, nullptr, 10) : 0;
        if (stride <= 0) return;
        static std::atomic<unsigned> calls{0};
        call = ++calls;
        enabled = call % stride == 0;
    }
    ForwardProfile(const ForwardProfile&) = delete;
    ForwardProfile& operator=(const ForwardProfile&) = delete;

    ~ForwardProfile() {
        for (auto event : events)
            if (event) cudaEventDestroy(event);
    }

    void mark() {
        if (!enabled) return;
        auto& event = events.at(count++);
        check(cudaEventCreate(&event));
        check(cudaEventRecord(event));
    }

    template<class Function>
    void measureHost(double& milliseconds, Function&& function) {
        if (!enabled) {
            function();
            return;
        }
        const auto begin = Clock::now();
        function();
        milliseconds = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }

    template<class Function> void readback(Function&& f) { measureHost(readback_wall_ms, f); }
    template<class Function> void allocate(Function&& f) { measureHost(allocation_wall_ms, f); }

    void emit(int surfels, int pairs, int width, int height) {
        if (!enabled) return;
        check(cudaEventSynchronize(events.back()));
        float ms[event_count - 1] = {};
        for (int i = 0; i < event_count - 1; ++i)
            check(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]));
        std::fprintf(stderr,
            "DTU_FORWARD_PROFILE {\"call\":%u,\"surfels\":%d,\"pairs\":%d,"
            "\"width\":%d,\"height\":%d,\"preprocess_gpu_ms\":%.6f,\"scan_gpu_ms\":%.6f,"
            "\"readback_allocation_span_ms\":%.6f,\"emit_keys_gpu_ms\":%.6f,"
            "\"sort_gpu_ms\":%.6f,\"tile_ranges_gpu_ms\":%.6f,\"blend_gpu_ms\":%.6f,"
            "\"readback_host_ms\":%.6f,\"allocation_host_ms\":%.6f}\n",
            call,surfels,pairs,width,height,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6],
            readback_wall_ms,allocation_wall_ms);
    }
};
