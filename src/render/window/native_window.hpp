#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace turbolbm::render {

inline constexpr int kKeyLeft = 0x101, kKeyRight = 0x102, kKeyUp = 0x103, kKeyDown = 0x104, kKeyPageUp = 0x105, kKeyPageDown = 0x106;
inline constexpr int kKeyQUp = 0x107, kKeyQDown = 0x108, kKeyQUpFine = 0x109, kKeyQDownFine = 0x10A;

struct NativeWindowEvents {
    std::function<void(int button, int dx, int dy)> drag;
    std::function<void(int notches)> wheel;
    std::function<bool(int notches)> ctrl_wheel;
    std::function<void(int key)> key;
    std::function<bool(std::vector<std::uint32_t>& pixels, std::uint32_t& w, std::uint32_t& h, std::string& title)> picture;
    std::function<void()> closed;
};

class NativeWindow {
public:
    NativeWindow(std::uint32_t width, std::uint32_t height, const std::string& title, NativeWindowEvents events);
    ~NativeWindow();
    NativeWindow(const NativeWindow&) = delete;
    NativeWindow& operator=(const NativeWindow&) = delete;

    void notify();

    struct State;

private:
    std::unique_ptr<State> s_;
};

}
