#include "model/gen_streaming/calls.hpp"

#include "base/error.hpp"

namespace turbolbm::model {

std::string primitive_call(std::string_view generator, const SetContext& ctx, Primitive p, const CallArgs& a) {
    bool two_array = false;
    if (generator == "streaming.two_array") two_array = true;
    else if (generator != "streaming.inplace")
        throw Error(ErrorKind::Configuration, "ARCH-40: primitive_call: '" + std::string(generator) + "' is not a streaming generator (streaming.inplace or streaming.two_array)");
    const std::string& s = ctx.set.name;
    const std::string pop = "pop_" + s;
    const std::string ct = ", fld_celltype";
    const std::string common = a.n + ", " + a.xyz + ", ";
    switch (p) {
        case Primitive::load_in: return s + "_load_in(" + common + a.parity + ", " + pop + (two_array ? ct : "") + ", " + a.pop + ");";
        case Primitive::load_out: return s + "_load_out(" + common + a.parity + ", " + pop + ct + ", " + a.pop + ");";
        case Primitive::write_in: return s + "_write_in(" + common + a.k + ", " + a.parity + ", " + a.value + ", " + pop + (two_array ? ct : "") + ");";
        case Primitive::store_out: return s + "_store_out(" + common + a.parity + ", " + pop + ct + ", " + a.pop + ");";
        case Primitive::refile: return s + "_refile(" + common + a.k + ", " + a.parity + ", " + a.change + ", " + pop + ");";
    }
    throw Error(ErrorKind::InvalidArgument, "primitive_call: unknown primitive");
}

}
