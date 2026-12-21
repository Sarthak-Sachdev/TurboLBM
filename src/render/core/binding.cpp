#include "render/core/binding.hpp"

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"

namespace turbolbm::render {

model::KernelArg sim_arg(const model::FieldSpec& f) {
    model::KernelArg a;
    a.type = ArgType::buffer_const;
    a.elem = f.elem;
    a.src.name = f.name;
    if (f.kind == model::FieldKind::ddf) {
        a.name = "pop_" + f.name;
        a.src.kind = model::ArgSource::Kind::population;
    } else {
        a.name = "fld_" + f.name;
        a.src.kind = model::ArgSource::Kind::field;
    }
    return a;
}

model::KernelArg own_arg(const std::string& name, model::Elem elem, bool read_only) {
    model::KernelArg a;
    a.name = name;
    a.type = read_only ? ArgType::buffer_const : ArgType::buffer;
    a.elem = elem;
    a.src.kind = model::ArgSource::Kind::output;
    a.src.name = name;
    return a;
}

model::KernelArg particle_arg(const model::FieldSpec& f, const bool read_only, const model::Elem view) {
    if (f.kind != model::FieldKind::lagrangian) throw Error(ErrorKind::Internal, "GFX-25: '" + f.name + "' is not a lagrangian field");
    if (!read_only) throw Error(ErrorKind::Internal, "GFX-25: the particle buffer '" + f.name + "' is not bound const");
    return own_arg(view == model::Elem::i32 ? "pbi" : view == model::Elem::u32 ? "pbu" : "pb", view, true);
}

namespace {

const char* c_type(model::Elem e) {
    switch (e) {
        case model::Elem::f32: return "float";
        case model::Elem::u32: return "uint";
        case model::Elem::i32: return "int";
        case model::Elem::u16: return "ushort";
        case model::Elem::u8: return "uchar";
        default: break;
    }
    throw Error(ErrorKind::Internal, "GFX-25: no OpenCL type for the element of a component buffer");
}

}

std::string arg_decl(const model::KernelArg& a) {
    if (a.type != ArgType::buffer && a.type != ArgType::buffer_const) throw Error(ErrorKind::Internal, "GFX-25: argument '" + a.name + "' is not a buffer");
    if (a.src.kind == model::ArgSource::Kind::output) return std::string(a.type == ArgType::buffer_const ? "const " : "") + "GLOBAL " + c_type(a.elem) + "* restrict " + a.name;
    if (a.type != ArgType::buffer_const) throw Error(ErrorKind::Internal, "GFX-25: the simulation buffer '" + a.name + "' is not bound const");
    return model::kernel_arg_text(a);
}

}
