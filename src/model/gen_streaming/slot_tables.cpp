#include "model/gen_streaming/slot_tables.hpp"

#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model {

int s_p(int k, unsigned parity) noexcept {
    if (k == 0) return 0;
    return parity == 1 ? k : opposite(k);
}

SlotTables slot_tables(const Lattice& lat) {
    check_pairing(lat);
    SlotTables t;
    t.q = lat.q;
    const auto q = static_cast<std::size_t>(lat.q);
    t.redirect_test.assign(q, -1);
    for (unsigned p = 0; p < 2; ++p) {
        t.load[p].assign(q, SlotRef{0, 0});
        t.store[p].assign(q, SlotRef{0, 0});
        t.redirect_slot[p].assign(q, -1);
        for (int i = 1; i < lat.q; i += 2) {
            const int a = s_p(i, p), b = s_p(i + 1, p);
            const auto ui = static_cast<std::size_t>(i);
            t.load[p][ui] = {0, a};
            t.load[p][ui + 1] = {i, b};
            t.store[p][ui] = {i, b};
            t.store[p][ui + 1] = {0, a};
            t.redirect_slot[p][ui] = a;
            t.redirect_slot[p][ui + 1] = b;
        }
    }
    for (int k = 1; k < lat.q; ++k) t.redirect_test[static_cast<std::size_t>(k)] = k;
    return t;
}

SlotRef store_target(const SlotTables& t, WallMode mode, unsigned parity, int k, bool target_wall_like) {
    if (parity > 1) throw Error(ErrorKind::InvalidArgument, "store_target: parity must be 0 or 1, got " + std::to_string(parity));
    if (k < 0 || k >= t.q) throw Error(ErrorKind::InvalidArgument, "store_target: direction " + std::to_string(k) + " outside the lattice");
    const auto uk = static_cast<std::size_t>(k);
    const SlotRef regular = t.store[parity][uk];
    if (mode == WallMode::implicit || k == 0 || !target_wall_like) return regular;
    return SlotRef{regular.dir, t.redirect_slot[parity][uk]};
}

}
