#include "render/window/native_window.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "base/error.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace turbolbm::render {

#ifdef _WIN32

namespace {

constexpr UINT kMsgPicture = WM_APP + 1;
constexpr const wchar_t* kClassName = L"turbolbm_live_window";

std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

LRESULT CALLBACK window_proc(HWND, UINT, WPARAM, LPARAM);

}

struct NativeWindow::State {
    NativeWindowEvents ev;
    std::thread thread;
    std::atomic<HWND> hwnd{nullptr};
    std::mutex m;
    std::condition_variable cv;
    bool started = false;
    std::string error;
    std::vector<std::uint32_t> pixels;
    std::uint32_t w = 0, h = 0;
    bool held[2] = {false, false};
    POINT last[2]{};
    int wheel_rest = 0;

    void run(std::uint32_t width, std::uint32_t height, const std::wstring& title) {
        HINSTANCE inst = GetModuleHandleW(nullptr);
        static std::once_flag registered;
        std::call_once(registered, [inst] {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof wc;
            wc.style = CS_HREDRAW | CS_VREDRAW;
            wc.lpfnWndProc = window_proc;
            wc.hInstance = inst;
            wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
            wc.lpszClassName = kClassName;
            RegisterClassExW(&wc);
        });
        RECT r{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        HWND h0 = CreateWindowExW(0, kClassName, title.c_str(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr, inst, this);
        if (h0 != nullptr) {
            ShowWindow(h0, SW_SHOWNOACTIVATE);
            UpdateWindow(h0);
        }
        {
            std::lock_guard<std::mutex> lk(m);
            started = true;
            if (h0 == nullptr) error = "CreateWindowExW failed (error " + std::to_string(GetLastError()) + ")";
            hwnd = h0;
        }
        cv.notify_all();
        if (h0 == nullptr) return;
        MSG msg;
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    LRESULT handle(HWND h0, UINT msg, WPARAM wp, LPARAM lp) {
        try {
            switch (msg) {
                case kMsgPicture: {
                    std::string title;
                    if (ev.picture && ev.picture(pixels, w, h, title)) {
                        SetWindowTextW(h0, widen(title).c_str());
                        InvalidateRect(h0, nullptr, FALSE);
                    }
                    return 0;
                }
                case WM_PAINT: {
                    PAINTSTRUCT ps;
                    HDC dc = BeginPaint(h0, &ps);
                    RECT cr;
                    GetClientRect(h0, &cr);
                    if (!pixels.empty() && w > 0 && h > 0) {
                        BITMAPINFO bi{};
                        bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                        bi.bmiHeader.biWidth = static_cast<LONG>(w);
                        bi.bmiHeader.biHeight = -static_cast<LONG>(h);
                        bi.bmiHeader.biPlanes = 1;
                        bi.bmiHeader.biBitCount = 32;
                        bi.bmiHeader.biCompression = BI_RGB;
                        SetStretchBltMode(dc, COLORONCOLOR);
                        StretchDIBits(dc, 0, 0, cr.right - cr.left, cr.bottom - cr.top, 0, 0, static_cast<int>(w), static_cast<int>(h), pixels.data(), &bi, DIB_RGB_COLORS, SRCCOPY);
                    } else {
                        FillRect(dc, &cr, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
                    }
                    EndPaint(h0, &ps);
                    return 0;
                }
                case WM_ERASEBKGND:
                    return 1;
                case WM_LBUTTONDOWN:
                case WM_RBUTTONDOWN: {
                    const int b = msg == WM_LBUTTONDOWN ? 0 : 1;
                    held[b] = true;
                    last[b] = POINT{static_cast<short>(LOWORD(lp)), static_cast<short>(HIWORD(lp))};
                    SetCapture(h0);
                    return 0;
                }
                case WM_LBUTTONUP:
                case WM_RBUTTONUP:
                    held[msg == WM_LBUTTONUP ? 0 : 1] = false;
                    if (!held[0] && !held[1]) ReleaseCapture();
                    return 0;
                case WM_CAPTURECHANGED:
                    if (reinterpret_cast<HWND>(lp) == h0) return 0;
                    held[0] = held[1] = false;
                    return 0;
                case WM_MOUSEMOVE: {
                    const POINT p{static_cast<short>(LOWORD(lp)), static_cast<short>(HIWORD(lp))};
                    for (int b = 0; b < 2; ++b) {
                        if (!held[b]) continue;
                        if (ev.drag && (p.x != last[b].x || p.y != last[b].y)) ev.drag(b, p.x - last[b].x, p.y - last[b].y);
                        last[b] = p;
                    }
                    return 0;
                }
                case WM_MOUSEWHEEL: {
                    wheel_rest += static_cast<short>(HIWORD(wp));
                    const int notches = wheel_rest / WHEEL_DELTA;
                    wheel_rest -= notches * WHEEL_DELTA;
                    if (notches != 0 && (GET_KEYSTATE_WPARAM(wp) & MK_CONTROL) != 0 && ev.ctrl_wheel && ev.ctrl_wheel(notches)) {
                        PostMessageW(h0, kMsgPicture, 0, 0);
                    } else if (notches != 0 && ev.wheel) {
                        ev.wheel(notches);
                    }
                    return 0;
                }
                case WM_KEYDOWN: {
                    int k = 0;
                    switch (wp) {
                        case VK_LEFT: k = kKeyLeft; break;
                        case VK_RIGHT: k = kKeyRight; break;
                        case VK_UP: k = kKeyUp; break;
                        case VK_DOWN: k = kKeyDown; break;
                        case VK_PRIOR: k = kKeyPageUp; break;
                        case VK_NEXT: k = kKeyPageDown; break;
                        case VK_SPACE: k = ' '; break;
                        case VK_ADD:
                        case VK_OEM_PLUS: k = GetKeyState(VK_SHIFT) < 0 ? kKeyQUpFine : kKeyQUp; break;
                        case VK_SUBTRACT:
                        case VK_OEM_MINUS: k = GetKeyState(VK_SHIFT) < 0 ? kKeyQDownFine : kKeyQDown; break;
                        case VK_OEM_6: k = kKeyQUpFine; break;
                        case VK_OEM_4: k = kKeyQDownFine; break;
                        default:
                            if (wp >= 'A' && wp <= 'Z') k = static_cast<int>(wp);
                    }
                    if (k != 0 && ev.key) ev.key(k);
                    if (k != 0) PostMessageW(h0, kMsgPicture, 0, 0);
                    return 0;
                }
                case WM_CLOSE:
                    DestroyWindow(h0);
                    return 0;
                case WM_DESTROY:
                    hwnd = nullptr;
                    if (ev.closed) ev.closed();
                    PostQuitMessage(0);
                    return 0;
                default:
                    break;
            }
        } catch (...) {
            return 0;
        }
        return DefWindowProcW(h0, msg, wp, lp);
    }
};

namespace {

LRESULT CALLBACK window_proc(HWND h0, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCCREATE) {
        const CREATESTRUCTW* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
        SetWindowLongPtrW(h0, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
    }
    auto* s = reinterpret_cast<NativeWindow::State*>(GetWindowLongPtrW(h0, GWLP_USERDATA));
    return s != nullptr ? s->handle(h0, msg, wp, lp) : DefWindowProcW(h0, msg, wp, lp);
}

}

NativeWindow::NativeWindow(const std::uint32_t width, const std::uint32_t height, const std::string& title, NativeWindowEvents events) : s_(std::make_unique<State>()) {
    s_->ev = std::move(events);
    State* s = s_.get();
    const std::wstring wt = widen(title);
    s->thread = std::thread([s, width, height, wt] { s->run(width, height, wt); });
    std::unique_lock<std::mutex> lk(s->m);
    s->cv.wait(lk, [s] { return s->started; });
    if (!s->error.empty()) {
        const std::string e = s->error;
        lk.unlock();
        s->thread.join();
        throw Error(ErrorKind::Configuration, "GFX-35: the live window cannot be made: " + e);
    }
}

NativeWindow::~NativeWindow() {
    if (HWND h0 = s_->hwnd.load()) PostMessageW(h0, WM_CLOSE, 0, 0);
    if (s_->thread.joinable()) s_->thread.join();
}

void NativeWindow::notify() {
    if (HWND h0 = s_->hwnd.load()) PostMessageW(h0, kMsgPicture, 0, 0);
}

#else

struct NativeWindow::State {};

NativeWindow::NativeWindow(std::uint32_t, std::uint32_t, const std::string&, NativeWindowEvents) { throw Error(ErrorKind::Configuration, "GFX-35: the live window exists on Windows only"); }
NativeWindow::~NativeWindow() = default;
void NativeWindow::notify() {}

#endif

}
