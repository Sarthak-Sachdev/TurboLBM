// Implements brief M3-12 (docs/briefs/M3.md, driver change 2; spec chapter 01 ARCH-24, chapter 08 IO-13): the raw force samples of a series on a block of a group.
// The member needs the private part of the driver, which driver.cpp defines; driver.cpp includes this file textually at its end (not a translation unit of its own).

// Driver change 2: the pending samples of series `id` as the ring holds them, in sampling order, after one blocking read; the flags (word 26) are carried in `errors`, the group reports them.
std::vector<RawForceSample> Driver::take_force_series_raw(std::size_t id) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("take_force_series_raw", "IO-14");
    if (!m.opts.segments) throw Error(ErrorKind::InvalidArgument, "IO-13: take_force_series_raw needs DriverOptions::segments");
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: take_force_series_raw: no force series with id " + std::to_string(id));
    Impl::SeriesState& s = it->second;
    std::vector<std::uint64_t> raw;
    (void)m.read_series(s, raw);   // the first flagged sample is not raised here
    const std::size_t K = s.plans.size(), n = s.pending.size(), words = 2 * model::kForceComponents;
    std::vector<RawForceSample> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i].step = s.pending[i];
        out[i].bodies.resize(K);
        for (std::size_t j = 0; j < K; ++j) {
            const std::uint64_t* w = raw.data() + (i * K + j) * words;
            RawForceSample::Body& b = out[i].bodies[j];
            for (std::size_t c = 0; c < 12; ++c) b.raw[c] = Fixed128::from_limbs(w[2 * c], w[2 * c + 1]);
            b.links = w[2 * 12];
            b.errors = w[2 * 13];
            b.R = s.pending_plans[i][j].R;
            b.s_t = s.pending_plans[i][j].s_t;
        }
    }
    s.clear_pending();
    return out;
}

// M3-11b ruling 96: a new torque point for the samples taken from now on; cfg and plan are updated, the scale follows the formula of the plans (decision 9 of M1-9b with the extent of the whole grid).
void Driver::set_force_series_point(std::size_t id, std::size_t body, const std::array<double, 3>& R) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_force_series_point", "IO-14");
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: set_force_series_point: no force series with id " + std::to_string(id));
    Impl::SeriesState& s = it->second;
    if (body >= s.plans.size() || body >= s.cfg.bodies.size()) throw Error(ErrorKind::InvalidArgument, "IO-13: set_force_series_point: body " + std::to_string(body) + " is not in the series");
    for (const double r : R)
        if (!std::isfinite(r)) throw Error(ErrorKind::InvalidArgument, "CORE-24: set_force_series_point: R is not finite");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    double L = 0.0;
    for (std::size_t a = 0; a < 3; ++a) L = std::max(L, static_cast<double>(m.force_extent[a] != 0 ? m.force_extent[a] : block.owned[a]) + 1.0 + std::ceil(std::fabs(R[a])));
    s.cfg.bodies[body].R = R;
    s.plans[body].R = R;
    s.plans[body].s_t = exact_scale(8.0 * L);
    m.upload_series_params(s);   // PERF-FWALL: the samples enqueued before keep their point
}
