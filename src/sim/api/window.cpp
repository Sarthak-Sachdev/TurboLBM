#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>

#include "base/error.hpp"
#include "sim/api/image_decls.hpp"
#if TURBOLBM_GRAPHICS
#include "render/raster/composite.hpp"
#include "render/slices/slices.hpp"
#include "render/window/native_window.hpp"
#include "render/window/overlay.hpp"
#include "sim/api/images.hpp"
#endif

namespace turbolbm::sim::api {

#if TURBOLBM_GRAPHICS

namespace {

using V3 = std::array<double, 3>;
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 mul(const V3& a, const double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V3 unit(const V3& a) {
    const double l = std::sqrt(dot(a, a));
    return l > 0.0 ? mul(a, 1.0 / l) : V3{0.0, 0.0, 1.0};
}

constexpr double kMaxElevation = 1.48;
const char* const kAxisName = "xyz";

const char* kHelp =
    "TurboLBM live window (GFX-35):\n"
    "  left drag      orbit            wheel        zoom\n"
    "  right drag     pan              arrow keys   pan\n"
    "  P              pause / resume stepping\n"
    "  Space          slices on / off\n"
    "  X, Y, Z        axis of the first slice\n"
    "  PageUp/PageDn  move the first slice by one cell\n"
    "  F              next field of the first slice\n"
    "  R              raster / raytrace\n"
    "  Q              Q-criterion surface on / off\n"
    "  = or numpad +  Q value x 2      - : Q value / 2\n"
    "  Shift (+ or -), ] [, Ctrl+wheel: Q value x or / 1.25\n"
    "  H              this help on / off\n"
    "Closing the window ends the live view; the run goes on.\n";

std::optional<render::OverlayBar> bar_of(const std::vector<render::SliceScene>& slices) {
    if (slices.empty()) return std::nullopt;
    const render::SliceScene& s = slices.front();
    return render::OverlayBar{s.source == 0 ? std::string("|u|") : std::string(render::kSliceSourceNames[s.source]), s.map, s.range_min, s.range_max};
}

class LiveWindow final : public WindowRuntime, public LiveView {
public:
    LiveWindow(Engine& engine, const turbolbm::Window& w, const bool free_surface, BodyField bodies) : headless_(window_headless(w)), every_(w.view.every) {
        const turbolbm::Images view = window_view(w);
        shape_ = engine.render_block(0, {"celltype"}).global;
        cells_ = static_cast<double>(shape_[0]) * shape_[1] * shape_[2];
        ProbeFrameOptions o = image_options(engine, with_camera(view), free_surface);
        o.bodies = std::move(bodies);
        base_ = o.files->scenes.front();
        base_.slices.clear();
        if (base_.q) {
            q_ = *base_.q;
            q_avail_ = q_on_ = true;
            base_.q.reset();
        }
        raytrace_ = view.mode == "raytrace";
        const model::FieldRegistry& reg = engine.registry();
        for (std::uint32_t code = 0; code < render::kSliceSourceNames.size(); ++code) {
            const model::FieldSpec* f = reg.find(std::string(render::slice_registry_field(static_cast<render::SliceSource>(code))));
            if (f == nullptr || (code >= 1 && code <= 3 && code > f->components)) continue;
            codes_.push_back(code);
            const std::string reg_name(render::slice_registry_field(static_cast<render::SliceSource>(code)));
            if (std::find(o.slice_fields.begin(), o.slice_fields.end(), reg_name) == o.slice_fields.end()) o.slice_fields.push_back(reg_name);
            const std::array<double, 2> r = slice_default_range(std::string(render::kSliceSourceNames[code]));
            ranges_[code] = {static_cast<float>(r[0]), static_cast<float>(r[1])};
        }
        for (const turbolbm::Slice& s : view.slices) {
            slices_.push_back(slice_scene_of(s, shape_));
            if (s.range) ranges_[slices_.back().source] = {slices_.back().range_min, slices_.back().range_max};
        }
        slices_on_ = !slices_.empty();
        if (slices_.empty() && !codes_.empty()) {
            render::SliceScene s;
            s.axis = 2u;
            s.cell = shape_[2] / 2;
            s.source = codes_.front();
            s.range_min = ranges_[s.source][0];
            s.range_max = ranges_[s.source][1];
            slices_.push_back(s);
        }
        if (codes_.empty()) o.slice_fields.clear();
        for (std::string f : o.slice_fields) {
            const model::FieldSpec* spec = reg.find(f);
            if (spec != nullptr && spec->persistence == model::Persistence::derived) derived_.push_back(std::move(f));
        }
        if (view.tracers && view.colour_by && std::find(derived_.begin(), derived_.end(), *view.colour_by) == derived_.end()) derived_.push_back(*view.colour_by);
        if (q_avail_ && std::find(derived_.begin(), derived_.end(), "u") == derived_.end()) {
            const model::FieldSpec* spec = reg.find("u");
            if (spec != nullptr && spec->persistence == model::Persistence::derived) derived_.push_back("u");
        }
        init_orbit(view);
        o.live = this;
        out_ = std::make_unique<ImageOutputs>(engine, o);
        if (!headless_) {
            render::NativeWindowEvents ev;
            ev.drag = [this](int b, int dx, int dy) { input_drag(b, dx, dy); };
            ev.wheel = [this](int n) { input_wheel(n); };
            ev.ctrl_wheel = [this](int n) {
                if (!q_avail_) return false;
                for (int i = 0; i < (n > 0 ? n : -n); ++i) input_key(n > 0 ? render::kKeyQUpFine : render::kKeyQDownFine);
                return true;
            };
            ev.key = [this](int k) { input_key(k); };
            ev.picture = [this](std::vector<std::uint32_t>& px, std::uint32_t& pw, std::uint32_t& ph, std::string& title) { return picture(px, pw, ph, title); };
            ev.closed = [this] { closed(); };
            native_ = std::make_unique<render::NativeWindow>(view.size[0], view.size[1], "TurboLBM live window", std::move(ev));
        }
    }
    ~LiveWindow() override {
        out_.reset();
        native_.reset();
    }

    std::string describe() const override {
        std::lock_guard<std::mutex> lk(m_);
        std::string o = "live window: " + std::to_string(base_.camera.width) + " x " + std::to_string(base_.camera.height) + ", every " + std::to_string(every_) + " steps, " + (raytrace_ ? "raytrace" : "raster") + ", " +
                        std::to_string(frames_shown_) + " frames shown" + (headless_ ? " (headless: no window)" : (closed_ ? " (closed by the user)" : "")) + "\n";
        return o + out_->describe();
    }
    bool open() const override {
        std::lock_guard<std::mutex> lk(m_);
        return headless_ || !closed_;
    }
    std::uint64_t every() const override { return every_; }
    void frame(const std::uint64_t t) override { out_->live_due(t); }
    void show(const std::uint64_t t, std::function<bool()> stop) override {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (closed_) return;
            showing_ = true;
            paused_ = false;
            stop_ = std::move(stop);
        }
        struct Reset {
            LiveWindow* w;
            ~Reset() {
                std::lock_guard<std::mutex> lk(w->m_);
                w->showing_ = false;
                w->stop_ = nullptr;
            }
        } reset{this};
        out_->live_due(t);
    }
    std::vector<std::string> derived_fields() const override { return derived_; }

    bool next(std::uint64_t, View& out) override {
        std::lock_guard<std::mutex> lk(m_);
        if (closed_) return false;
        seen_ = changed_;
        out.scene = base_;
        out.scene.camera.position = to_f(add(target_, mul(offset(), dist_)));
        out.scene.camera.look_at = to_f(target_);
        out.scene.camera.up = to_f(e3_);
        if (slices_on_) out.scene.slices = slices_;
        if (q_on_) out.scene.q = q_;
        out.raytrace = raytrace_;
        return true;
    }
    void present(const std::uint64_t t, std::vector<render::Frame>&& blocks, const render::RasterScene& scene) override {
        const auto now = std::chrono::steady_clock::now();
        if (have_last_ && t > last_t_) {
            const double s = std::chrono::duration<double>(now - last_clock_).count();
            if (s > 0.0) mlups_ = cells_ * static_cast<double>(t - last_t_) / s * 1e-6;
        }
        if (!have_last_ || t != last_t_) {
            have_last_ = true;
            last_t_ = t;
            last_clock_ = now;
        }
        std::string title;
        {
            std::lock_guard<std::mutex> lk(m_);
            title = title_of(t);
        }
        if (headless_) {
            const render::Composite c = render::composite_blocks(blocks, scene.camera, scene.sky);
            {
                std::lock_guard<std::mutex> lk(pm_);
                set_frame(c, scene, std::move(title));
                pending_ = true;
            }
            std::lock_guard<std::mutex> lk(m_);
            last_colour_ = c.colour;
            ++frames_shown_;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mb_);
            box_blocks_ = std::move(blocks);
            box_scene_ = scene;
            box_title_ = std::move(title);
            box_fresh_ = true;
        }
        native_->notify();
    }
    bool hold(std::uint64_t) override {
        std::unique_lock<std::mutex> lk(m_);
        if (showing_) {
            for (;;) {
                if (stop_) {
                    lk.unlock();
                    const bool stop = stop_();
                    lk.lock();
                    if (stop) return false;
                }
                if (closed_) return false;
                if (changed_ != seen_) return true;
                cv_.wait_for(lk, std::chrono::milliseconds(100));
            }
        }
        if (!paused_ || closed_) return false;
        cv_.wait(lk, [&] { return closed_ || !paused_ || changed_ != seen_; });
        return paused_ && !closed_;
    }

    void input_key(const int k) override {
        if (k == 'H') {
            std::lock_guard<std::mutex> lk(m_);
            help_ = !help_;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            render::SliceScene* s = slices_.empty() ? nullptr : &slices_.front();
            switch (k) {
                case 'P':
                    if (showing_) return;
                    paused_ = !paused_;
                    break;
                case ' ': slices_on_ = !slices_on_ && s != nullptr; break;
                case 'X':
                case 'Y':
                case 'Z':
                    if (s != nullptr) {
                        const std::uint32_t a = static_cast<std::uint32_t>(k - 'X');
                        const std::uint32_t n0 = shape_[s->axis], n1 = shape_[a];
                        s->cell = n0 > 1 ? static_cast<std::uint32_t>(std::lround(static_cast<double>(s->cell) * (n1 - 1) / (n0 - 1))) : n1 / 2;
                        s->axis = a;
                    }
                    break;
                case render::kKeyPageUp:
                    if (s != nullptr && s->cell + 1 < shape_[s->axis]) ++s->cell;
                    break;
                case render::kKeyPageDown:
                    if (s != nullptr && s->cell > 0) --s->cell;
                    break;
                case 'F':
                    if (s != nullptr && !codes_.empty()) {
                        auto it = std::find(codes_.begin(), codes_.end(), s->source);
                        s->source = (it == codes_.end() || it + 1 == codes_.end()) ? codes_.front() : *(it + 1);
                        s->range_min = ranges_[s->source][0];
                        s->range_max = ranges_[s->source][1];
                    }
                    break;
                case 'R': raytrace_ = !raytrace_; break;
                case 'Q':
                    if (!q_avail_) return;
                    q_on_ = !q_on_;
                    break;
                case render::kKeyQUp:
                case render::kKeyQDown:
                case render::kKeyQUpFine:
                case render::kKeyQDownFine:
                    if (!q_avail_) return;
                    q_.value = k == render::kKeyQUp ? q_.value * 2.0f : k == render::kKeyQDown ? q_.value * 0.5f : k == render::kKeyQUpFine ? q_.value * 1.25f : q_.value / 1.25f;
                    q_.value = std::clamp(q_.value, static_cast<float>(kQMin), static_cast<float>(kQMax));
                    break;
                case render::kKeyLeft: pan(-40, 0); break;
                case render::kKeyRight: pan(40, 0); break;
                case render::kKeyUp: pan(0, -40); break;
                case render::kKeyDown: pan(0, 40); break;
                default: return;
            }
            ++changed_;
        }
        cv_.notify_all();
    }
    void input_drag(const int button, const int dx, const int dy) override {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (button == 0) {
                az_ -= 0.008 * dx;
                el_ = std::clamp(el_ + 0.008 * dy, -kMaxElevation, kMaxElevation);
            } else {
                pan(dx, dy);
            }
            ++changed_;
        }
        cv_.notify_all();
    }
    void input_wheel(const int notches) override {
        if (notches == 0) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            dist_ = std::max(dist_ * std::pow(0.85, notches), 4.0 * static_cast<double>(base_.camera.near_distance));
            ++changed_;
        }
        cv_.notify_all();
    }
    std::uint64_t frames_shown() const override {
        std::lock_guard<std::mutex> lk(m_);
        return frames_shown_;
    }
    std::vector<std::uint32_t> last_colour() const override {
        std::lock_guard<std::mutex> lk(m_);
        return last_colour_;
    }
    std::vector<std::uint32_t> last_picture() override {
        std::lock_guard<std::mutex> lk(pm_);
        if (headless_) {
            (void)compose(pending_);
            pending_ = false;
        }
        return picture_;
    }

private:
    turbolbm::Images with_camera(turbolbm::Images v) const {
        if (!v.cameras.empty()) return v;
        turbolbm::Camera c;
        c.name = "view";
        c.fov = 50.0;
        const V3 centre{0.5 * (shape_[0] - 1.0), 0.5 * (shape_[1] - 1.0), 0.5 * (shape_[2] - 1.0)};
        const double diag = std::sqrt(static_cast<double>(shape_[0]) * shape_[0] + static_cast<double>(shape_[1]) * shape_[1] + static_cast<double>(shape_[2]) * shape_[2]);
        const double aspect = static_cast<double>(std::max<std::uint32_t>(v.size[0], 1)) / static_cast<double>(std::max<std::uint32_t>(v.size[1], 1));
        const double extent = shape_[2] > 1 ? 0.75 * diag : 0.6 * std::max(shape_[0] / aspect, static_cast<double>(shape_[1]));
        const double d = extent / std::tan(0.5 * c.fov * 3.14159265358979323846 / 180.0);
        const V3 dir = shape_[2] > 1 ? unit(V3{0.45, -0.78, 0.42}) : V3{0.0, 0.0, 1.0};
        c.look_at = centre;
        c.position = add(centre, mul(dir, d));
        c.up = shape_[2] > 1 ? V3{0.0, 0.0, 1.0} : V3{0.0, 1.0, 0.0};
        v.cameras.push_back(c);
        return v;
    }
    void init_orbit(const turbolbm::Images& v) {
        const turbolbm::Camera c = with_camera(v).cameras.front();
        target_ = c.look_at;
        const V3 off = sub(c.position, c.look_at);
        dist_ = std::sqrt(dot(off, off));
        e3_ = unit(c.up);
        V3 hor = sub(off, mul(e3_, dot(off, e3_)));
        if (dot(hor, hor) < 1e-12 * dist_ * dist_) hor = std::fabs(e3_[0]) < 0.9 ? cross(e3_, V3{1.0, 0.0, 0.0}) : cross(e3_, V3{0.0, 1.0, 0.0});
        e1_ = unit(hor);
        e2_ = cross(e3_, e1_);
        az_ = 0.0;
        el_ = std::clamp(std::asin(std::clamp(dot(off, e3_) / dist_, -1.0, 1.0)), -kMaxElevation, kMaxElevation);
    }
    V3 offset() const { return add(mul(add(mul(e1_, std::cos(az_)), mul(e2_, std::sin(az_))), std::cos(el_)), mul(e3_, std::sin(el_))); }
    static std::array<float, 3> to_f(const V3& v) { return {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])}; }
    void pan(const int dx, const int dy) {
        const V3 f = mul(offset(), -1.0);
        const V3 r = unit(cross(f, e3_));
        const V3 u = cross(r, f);
        const double scale = 2.0 * dist_ * std::tan(0.5 * static_cast<double>(base_.camera.fov_y)) / static_cast<double>(std::max<std::uint32_t>(base_.camera.height, 1));
        target_ = add(target_, add(mul(r, -dx * scale), mul(u, dy * scale)));
    }
    std::string title_of(const std::uint64_t t) const {
        char buf[256];
        std::string slice = "slices off";
        if (slices_on_ && !slices_.empty()) {
            const render::SliceScene& s = slices_.front();
            char sb[120];
            std::snprintf(sb, sizeof sb, "slice %c = %u: %s [%g, %g]", kAxisName[s.axis], s.cell, std::string(render::kSliceSourceNames[s.source]).c_str(), static_cast<double>(s.range_min), static_cast<double>(s.range_max));
            slice = sb;
        }
        char qb[48] = "";
        if (q_avail_) std::snprintf(qb, sizeof qb, q_on_ ? "  Q = %.3g" : "  Q off (%.3g)", static_cast<double>(q_.value));
        std::snprintf(buf, sizeof buf, "TurboLBM  step %llu  %.1f MLUPS  %s  %s%s%s", static_cast<unsigned long long>(t), mlups_, raytrace_ ? "raytrace" : "raster", slice.c_str(), qb, paused_ ? "  PAUSED (P)" : "");
        return buf;
    }
    render::Overlay overlay_of(const std::optional<render::OverlayBar>& bar, const std::string& title) const {
        render::Overlay o;
        o.bar = bar;
        o.help = help_;
        o.help_text = kHelp;
        o.status = title.rfind("TurboLBM  ", 0) == 0 ? title.substr(10) : title;
        return o;
    }
    void set_frame(const render::Composite& c, const render::RasterScene& scene, std::string title) {
        frame_px_.resize(c.colour.size());
        for (std::size_t i = 0; i < c.colour.size(); ++i) frame_px_[i] = render::dib_of(c.colour[i]);
        frame_w_ = c.w;
        frame_h_ = c.h;
        shown_bar_ = bar_of(scene.slices);
        shown_title_ = std::move(title);
    }
    bool compose(const bool fresh) {
        if (frame_px_.empty()) return false;
        render::Overlay ov;
        {
            std::lock_guard<std::mutex> lk(m_);
            ov = overlay_of(shown_bar_, shown_title_);
        }
        if (!fresh && ov == drawn_) return false;
        std::vector<std::uint32_t> px = frame_px_;
        render::draw_overlay(px, frame_w_, frame_h_, ov);
        drawn_ = std::move(ov);
        picture_ = std::move(px);
        return true;
    }
    bool picture(std::vector<std::uint32_t>& px, std::uint32_t& w, std::uint32_t& h, std::string& title) {
        std::vector<render::Frame> blocks;
        render::RasterScene scene;
        std::string box_title;
        bool fresh = false;
        {
            std::lock_guard<std::mutex> lk(mb_);
            if (box_fresh_) {
                fresh = true;
                blocks = std::move(box_blocks_);
                scene = box_scene_;
                box_title = box_title_;
                box_fresh_ = false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(pm_);
            if (fresh) set_frame(render::composite_blocks(blocks, scene.camera, scene.sky), scene, std::move(box_title));
            if (!compose(fresh)) return false;
            px = picture_;
            w = frame_w_;
            h = frame_h_;
            title = shown_title_;
        }
        if (fresh) {
            std::lock_guard<std::mutex> lk(m_);
            ++frames_shown_;
        }
        return true;
    }
    void input_close() override { closed(); }
    void closed() {
        {
            std::lock_guard<std::mutex> lk(m_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    const bool headless_;
    const std::uint64_t every_;
    std::array<std::uint32_t, 3> shape_{};
    double cells_ = 0.0;
    render::RasterScene base_;
    std::vector<std::uint32_t> codes_;
    std::vector<std::string> derived_;
    std::map<std::uint32_t, std::array<float, 2>> ranges_;

    mutable std::mutex m_;
    std::condition_variable cv_;
    V3 target_{}, e1_{}, e2_{}, e3_{};
    double dist_ = 1.0, az_ = 0.0, el_ = 0.0;
    std::vector<render::SliceScene> slices_;
    render::QScene q_{};
    bool q_avail_ = false, q_on_ = false;
    bool slices_on_ = false, raytrace_ = false, paused_ = false, closed_ = false, help_ = false, showing_ = false;
    std::function<bool()> stop_;
    std::uint64_t changed_ = 0, seen_ = 0, frames_shown_ = 0;
    std::vector<std::uint32_t> last_colour_;

    std::mutex mb_;
    std::vector<render::Frame> box_blocks_;
    render::RasterScene box_scene_;
    std::string box_title_;
    bool box_fresh_ = false;

    bool have_last_ = false;
    std::uint64_t last_t_ = 0;
    std::chrono::steady_clock::time_point last_clock_{};
    double mlups_ = 0.0;

    std::mutex pm_;
    std::vector<std::uint32_t> frame_px_, picture_;
    std::uint32_t frame_w_ = 0, frame_h_ = 0;
    std::optional<render::OverlayBar> shown_bar_;
    std::string shown_title_;
    render::Overlay drawn_;
    bool pending_ = false;

    std::unique_ptr<ImageOutputs> out_;
    std::unique_ptr<render::NativeWindow> native_;
};

}

std::unique_ptr<WindowRuntime> open_window_runtime(Engine& engine, const turbolbm::Window& w, const bool free_surface, BodyField bodies) {
    return std::make_unique<LiveWindow>(engine, w, free_surface, w.view.smooth_bodies ? std::move(bodies) : BodyField{});
}

#else

std::unique_ptr<WindowRuntime> open_window_runtime(Engine&, const turbolbm::Window&, bool, BodyField) {
    require_graphics();
    return nullptr;
}

#endif

}
