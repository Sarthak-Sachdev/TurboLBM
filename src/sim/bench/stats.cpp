#include <algorithm>
#include <vector>

#include "base/error.hpp"
#include "sim/bench/internal.hpp"

namespace turbolbm::sim::bench {

namespace {

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}

Stats stats(std::span<const double> x) {
    if (x.empty()) throw Error(ErrorKind::InvalidArgument, "stats: no values");
    const std::vector<double> v(x.begin(), x.end());
    Stats s{};
    s.n = v.size();
    s.median = median_of(v);
    s.min = *std::min_element(v.begin(), v.end());
    s.max = *std::max_element(v.begin(), v.end());
    s.spread_pct = s.median != 0.0 ? 100.0 * (s.max - s.min) / s.median : 0.0;
    return s;
}

std::uint32_t traffic_bytes(model::Elem storage, bool writing, std::uint32_t q) {
    std::uint32_t b = 0;
    if (storage == model::Elem::f32) b = 8 * q + 1;
    else if (storage == model::Elem::f16s || storage == model::Elem::f16c) b = 4 * q + 1;
    else throw Error(ErrorKind::InvalidArgument, "traffic_bytes: storage must be f32, f16s or f16c");
    return writing ? b + 16 : b;
}

double roofline_mlups(double gbs, std::uint32_t bytes) { return 1.0e3 * gbs / static_cast<double>(bytes); }

double efficiency(double mlups, double gbs, std::uint32_t bytes) { return mlups / roofline_mlups(gbs, bytes); }

std::string device_slug(std::string_view name) {
    std::string out;
    bool pending = false;
    for (const char ch : name) {
        char c = ch;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (pending && !out.empty()) out += '-';
            pending = false;
            out += c;
        } else {
            pending = true;
        }
    }
    return out;
}

bool regression(std::span<const HistoryRow> rows, const HistoryRow& now) {
    const std::int64_t t_now = detail::utc_seconds(now.utc);
    const std::int64_t t_from = t_now - 7 * 86400;
    std::vector<double> window;
    for (const HistoryRow& r : rows) {
        if (r.case_name != now.case_name || r.device != now.device || r.driver != now.driver || r.size != now.size) continue;
        const std::int64_t t = detail::utc_seconds(r.utc);
        if (t >= t_from && t <= t_now) window.push_back(r.median_mlups);
    }
    if (window.empty()) return false;
    return now.median_mlups < 0.97 * median_of(window);
}

}
