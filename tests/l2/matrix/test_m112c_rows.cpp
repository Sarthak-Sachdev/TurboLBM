#include <doctest/doctest.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "matrix/row_rig.hpp"

using namespace turbolbm_l2;

namespace {

void run_rows(const std::vector<MatrixRow>& all, Checks checks, bool geometry, const char* csv_name) {
    const std::vector<MatrixRow> selected = select_rows(all, rows_selector());
    std::ofstream csv(turbolbm_m08::output_dir("m112_matrix") / csv_name);
    csv << "id,label,checks,assertions,failures,build_s,check_s,notes\n";
    std::vector<std::string> failing;
    std::size_t asserts = 0, rows = 0;
    double build_total = 0.0, check_total = 0.0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const MatrixRow& row = all[i];
        bool wanted = false;
        for (const MatrixRow& s : selected) wanted = wanted || s.id == row.id;
        if (!wanted) continue;
        checks.geometry = geometry;
        const auto t0 = std::chrono::steady_clock::now();
        double build_s = 0.0;
        const Tally t = run_row(row, i, checks, &build_s);
        const double total = seconds_since(t0);
        build_total += build_s;
        check_total += total - build_s;
        asserts += t.asserts;
        ++rows;
        csv << row.id << ",\"" << label(row) << "\",\"" << t.checks << "\"," << t.asserts << "," << t.failures << "," << build_s << "," << total - build_s << ",\"" << t.notes << "\"\n";
        if (t.failures != 0) failing.push_back(row.id + " (" + std::to_string(t.failures) + ")");
    }
    std::printf("[m112c] %s: %zu rows, %zu assertions, build %.1f s, checks %.1f s, %zu failing rows\n", csv_name, rows, asserts, build_total, check_total, failing.size());
    for (const std::string& f : failing) {
        std::printf("[m112c] failing row %s\n", f.c_str());
        MESSAGE("failing row " << f);
    }
    CHECK(rows > 0);
    CHECK(rows == selected.size());
    CHECK(failing.empty());
}

}

TEST_CASE("covering rows: P01 to P21 with R1 to R5 and the work-group sums") {
    Checks c;
    c.views_sums_flavours_rest = true;
    c.work_groups = true;
    run_rows(covering_rows(), c, false, "rows_l2.csv");
}

TEST_CASE("full matrix: M001 to M264 with R1 to R9" * doctest::test_suite("matrix")) {
    Checks c;
    c.views_sums_flavours_rest = true;
    c.work_groups = true;
    c.restarts = true;
    run_rows(matrix_rows(), c, true, "rows_matrix.csv");
}
