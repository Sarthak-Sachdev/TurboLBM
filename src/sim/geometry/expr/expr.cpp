#include "sim/geometry/expr/expr.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "base/error.hpp"

namespace turbolbm::sim::expr {

namespace {

using turbolbm::Error;
using turbolbm::ErrorKind;

enum class Code : std::uint8_t {
    Const, X, Y, Z, T, Nx, Ny, Nz,
    Neg, Add, Sub, Mul, Div, Pow,
    Lt, Le, Gt, Ge, Eq, Ne,
    Call1, Call2, Where
};

using Fn1 = double (*)(double);
using Fn2 = double (*)(double, double);

struct Op {
    Code code = Code::Const;
    double value = 0.0;
    Fn1 f1 = nullptr;
    Fn2 f2 = nullptr;
};

constexpr std::size_t kMaxStack = 256;
constexpr int kMaxNesting = 200;

}

struct Program {
    std::vector<Op> ops;
    std::vector<std::size_t> begin;
};

namespace {

struct Function {
    const char* name;
    int nargs;
    Fn1 f1;
    Fn2 f2;
};

const Function kFunctions[] = {
    {"sin", 1, [](double v) { return std::sin(v); }, nullptr},
    {"cos", 1, [](double v) { return std::cos(v); }, nullptr},
    {"tan", 1, [](double v) { return std::tan(v); }, nullptr},
    {"asin", 1, [](double v) { return std::asin(v); }, nullptr},
    {"acos", 1, [](double v) { return std::acos(v); }, nullptr},
    {"atan", 1, [](double v) { return std::atan(v); }, nullptr},
    {"sinh", 1, [](double v) { return std::sinh(v); }, nullptr},
    {"cosh", 1, [](double v) { return std::cosh(v); }, nullptr},
    {"tanh", 1, [](double v) { return std::tanh(v); }, nullptr},
    {"exp", 1, [](double v) { return std::exp(v); }, nullptr},
    {"log", 1, [](double v) { return std::log(v); }, nullptr},
    {"log10", 1, [](double v) { return std::log10(v); }, nullptr},
    {"sqrt", 1, [](double v) { return std::sqrt(v); }, nullptr},
    {"abs", 1, [](double v) { return std::fabs(v); }, nullptr},
    {"floor", 1, [](double v) { return std::floor(v); }, nullptr},
    {"ceil", 1, [](double v) { return std::ceil(v); }, nullptr},
    {"atan2", 2, nullptr, [](double a, double b) { return std::atan2(a, b); }},
    {"pow", 2, nullptr, [](double a, double b) { return std::pow(a, b); }},
    {"min", 2, nullptr, [](double a, double b) { return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : std::fmin(a, b); }},
    {"max", 2, nullptr, [](double a, double b) { return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : std::fmax(a, b); }},
    {"where", 3, nullptr, nullptr},
};

const Function* find_function(std::string_view name) {
    for (const Function& f : kFunctions)
        if (name == f.name) return &f;
    return nullptr;
}

bool is_reserved_variable(std::string_view n) {
    return n == "x" || n == "y" || n == "z" || n == "t" || n == "Nx" || n == "Ny" || n == "Nz" || n == "pi" || n == "e";
}

[[noreturn]] void fail_at(std::size_t column, const std::string& what) {
    throw Error(ErrorKind::InvalidArgument, "IO-28: column " + std::to_string(column) + ": " + what);
}

enum class Tok { End, Number, Name, Plus, Minus, Star, StarStar, Slash, LParen, RParen, Comma, Lt, Le, Gt, Ge, Eq, Ne, Invalid };

struct Token {
    Tok kind = Tok::End;
    std::size_t column = 1;
    std::string_view text;
    double number = 0.0;
    bool range_error = false;
};

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

long long decimal_order(std::string_view s) {
    std::size_t i = 0;
    long long int_digits = 0;
    long long lead_zeros = 0;
    bool significant = false;
    for (; i < s.size() && is_digit(s[i]); ++i) {
        if (s[i] != '0') significant = true;
        if (significant) ++int_digits;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        for (; i < s.size() && is_digit(s[i]); ++i) {
            if (s[i] != '0') significant = true;
            if (!significant) ++lead_zeros;
        }
    }
    long long exp = 0;
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        bool neg = false;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
        for (; i < s.size() && is_digit(s[i]); ++i) exp = std::min<long long>(exp * 10 + (s[i] - '0'), 1000000000LL);
        if (neg) exp = -exp;
    }
    if (!significant) return 0;
    return (int_digits > 0 ? int_digits - 1 : -(lead_zeros + 1)) + exp;
}

std::vector<Token> lex(std::string_view s) {
    std::vector<Token> out;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') {
            ++i;
            continue;
        }
        Token tk;
        tk.column = i + 1;
        const std::size_t start = i;
        auto simple = [&](Tok k, std::size_t len) {
            tk.kind = k;
            i += len;
        };
        const char nx = i + 1 < n ? s[i + 1] : '\0';
        if (is_digit(c) || (c == '.' && is_digit(nx))) {
            while (i < n && is_digit(s[i])) ++i;
            if (i < n && s[i] == '.') {
                ++i;
                while (i < n && is_digit(s[i])) ++i;
            }
            if (i < n && (s[i] == 'e' || s[i] == 'E')) {
                std::size_t j = i + 1;
                if (j < n && (s[j] == '+' || s[j] == '-')) ++j;
                if (j < n && is_digit(s[j])) {
                    while (j < n && is_digit(s[j])) ++j;
                    i = j;
                }
            }
            tk.kind = Tok::Number;
            tk.text = s.substr(start, i - start);
            const auto r = std::from_chars(tk.text.data(), tk.text.data() + tk.text.size(), tk.number);
            if (r.ec == std::errc::result_out_of_range) {
                if (decimal_order(tk.text) > 0) tk.range_error = true;
                else tk.number = 0.0;
            } else if (r.ec != std::errc()) {
                tk.range_error = true;
            }
        } else if (is_letter(c)) {
            while (i < n && (is_letter(s[i]) || is_digit(s[i]))) ++i;
            tk.kind = Tok::Name;
            tk.text = s.substr(start, i - start);
        } else {
            switch (c) {
                case '+': simple(Tok::Plus, 1); break;
                case '-': simple(Tok::Minus, 1); break;
                case '*': nx == '*' ? simple(Tok::StarStar, 2) : simple(Tok::Star, 1); break;
                case '/': simple(Tok::Slash, 1); break;
                case '(': simple(Tok::LParen, 1); break;
                case ')': simple(Tok::RParen, 1); break;
                case ',': simple(Tok::Comma, 1); break;
                case '<': nx == '=' ? simple(Tok::Le, 2) : simple(Tok::Lt, 1); break;
                case '>': nx == '=' ? simple(Tok::Ge, 2) : simple(Tok::Gt, 1); break;
                case '=': nx == '=' ? simple(Tok::Eq, 2) : simple(Tok::Invalid, 1); break;
                case '!': nx == '=' ? simple(Tok::Ne, 2) : simple(Tok::Invalid, 1); break;
                default: simple(Tok::Invalid, 1); break;
            }
            tk.text = s.substr(start, i - start);
        }
        out.push_back(tk);
    }
    Token end;
    end.kind = Tok::End;
    end.column = n + 1;
    out.push_back(end);
    return out;
}

std::string describe(const Token& t) {
    switch (t.kind) {
        case Tok::End: return "the text ends here";
        case Tok::Invalid: {
            const unsigned char b = static_cast<unsigned char>(t.text[0]);
            if (b < 0x20 || b > 0x7E) {
                static const char* digits = "0123456789ABCDEF";
                return std::string("unexpected byte 0x") + digits[b >> 4] + digits[b & 15];
            }
            return "unexpected character '" + std::string(t.text) + "'";
        }
        default: return "unexpected '" + std::string(t.text) + "'";
    }
}

class Parser {
public:
    Parser(std::string_view text, const std::map<std::string, double>& constants, bool allow_xyz)
        : toks_(lex(text)), constants_(constants), allow_xyz_(allow_xyz) {}

    std::shared_ptr<Program> run(std::size_t& components) {
        prog_ = std::make_shared<Program>();
        for (;;) {
            prog_->begin.push_back(prog_->ops.size());
            cur_ = 0;
            expr();
            ++components;
            if (peek().kind == Tok::Comma) {
                ++pos_;
                continue;
            }
            break;
        }
        if (peek().kind != Tok::End) fail_at(peek().column, describe(peek()) + " (an operator or the end was expected)");
        prog_->begin.push_back(prog_->ops.size());
        return std::move(prog_);
    }

private:
    const Token& peek() const { return toks_[pos_]; }

    void emit(Code c, int delta, double v = 0.0, Fn1 f1 = nullptr, Fn2 f2 = nullptr) {
        Op op;
        op.code = c;
        op.value = v;
        op.f1 = f1;
        op.f2 = f2;
        prog_->ops.push_back(op);
        cur_ += delta;
        if (cur_ > kMaxStack - 1) fail_at(peek().column, "expression too complex");
    }

    struct Depth {
        Parser& p;
        explicit Depth(Parser& pp) : p(pp) {
            if (++p.nest_ > kMaxNesting) fail_at(p.peek().column, "expression nested too deeply");
        }
        ~Depth() { --p.nest_; }
    };

    void expr() {
        sum();
        Code c;
        switch (peek().kind) {
            case Tok::Lt: c = Code::Lt; break;
            case Tok::Le: c = Code::Le; break;
            case Tok::Gt: c = Code::Gt; break;
            case Tok::Ge: c = Code::Ge; break;
            case Tok::Eq: c = Code::Eq; break;
            case Tok::Ne: c = Code::Ne; break;
            default: return;
        }
        ++pos_;
        sum();
        emit(c, -1);
    }

    void sum() {
        term();
        for (;;) {
            const Tok k = peek().kind;
            if (k != Tok::Plus && k != Tok::Minus) return;
            ++pos_;
            term();
            emit(k == Tok::Plus ? Code::Add : Code::Sub, -1);
        }
    }

    void term() {
        unary();
        for (;;) {
            const Tok k = peek().kind;
            if (k != Tok::Star && k != Tok::Slash) return;
            ++pos_;
            unary();
            emit(k == Tok::Star ? Code::Mul : Code::Div, -1);
        }
    }

    void unary() {
        Depth d(*this);
        const Tok k = peek().kind;
        if (k == Tok::Minus) {
            ++pos_;
            unary();
            emit(Code::Neg, 0);
        } else if (k == Tok::Plus) {
            ++pos_;
            unary();
        } else {
            power();
        }
    }

    void power() {
        primary();
        if (peek().kind == Tok::StarStar) {
            ++pos_;
            unary();
            emit(Code::Pow, -1);
        }
    }

    void primary() {
        const Token t = peek();
        switch (t.kind) {
            case Tok::Number:
                if (t.range_error) fail_at(t.column, "number '" + std::string(t.text) + "' is out of range");
                ++pos_;
                emit(Code::Const, 1, t.number);
                return;
            case Tok::LParen: {
                Depth d(*this);
                ++pos_;
                expr();
                if (peek().kind != Tok::RParen) fail_at(peek().column, describe(peek()) + " (')' was expected)");
                ++pos_;
                return;
            }
            case Tok::Name: name(t); return;
            default: fail_at(t.column, describe(t) + " (a number, a name or '(' was expected)");
        }
    }

    void name(const Token& t) {
        const std::string nm(t.text);
        ++pos_;
        if (peek().kind == Tok::LParen) {
            const Function* f = find_function(t.text);
            if (!f) fail_at(t.column, is_reserved_variable(t.text) || constants_.count(nm) ? "'" + nm + "' is not a function" : "unknown function '" + nm + "'");
            Depth d(*this);
            ++pos_;
            int count = 0;
            if (peek().kind != Tok::RParen) {
                for (;;) {
                    if (count >= f->nargs) fail_at(t.column, "function '" + nm + "' takes " + std::to_string(f->nargs) + " argument" + (f->nargs == 1 ? "" : "s") + ", got more");
                    expr();
                    ++count;
                    if (peek().kind == Tok::Comma) {
                        ++pos_;
                        continue;
                    }
                    break;
                }
            }
            if (peek().kind != Tok::RParen) fail_at(peek().column, describe(peek()) + " (')' or ',' was expected)");
            ++pos_;
            if (count != f->nargs)
                fail_at(t.column, "function '" + nm + "' takes " + std::to_string(f->nargs) + " argument" + (f->nargs == 1 ? "" : "s") + ", got " + std::to_string(count));
            if (f->nargs == 1) emit(Code::Call1, 0, 0.0, f->f1);
            else if (f->nargs == 2) emit(Code::Call2, -1, 0.0, nullptr, f->f2);
            else emit(Code::Where, -2);
            return;
        }
        if (find_function(t.text)) fail_at(t.column, "function '" + nm + "' needs an argument list");
        auto spatial = [&](Code c) {
            if (!allow_xyz_) fail_at(t.column, "'" + nm + "' is not allowed here (only t and constants)");
            emit(c, 1);
        };
        if (nm == "x") return spatial(Code::X);
        if (nm == "y") return spatial(Code::Y);
        if (nm == "z") return spatial(Code::Z);
        if (nm == "Nx") return spatial(Code::Nx);
        if (nm == "Ny") return spatial(Code::Ny);
        if (nm == "Nz") return spatial(Code::Nz);
        if (nm == "t") return emit(Code::T, 1);
        if (nm == "pi") return emit(Code::Const, 1, 3.14159265358979323846);
        if (nm == "e") return emit(Code::Const, 1, 2.71828182845904523536);
        const auto it = constants_.find(nm);
        if (it == constants_.end()) fail_at(t.column, "unknown name '" + nm + "'");
        emit(Code::Const, 1, it->second);
    }

    std::vector<Token> toks_;
    const std::map<std::string, double>& constants_;
    bool allow_xyz_;
    std::size_t pos_ = 0;
    int nest_ = 0;
    std::size_t cur_ = 0;
    std::shared_ptr<Program> prog_;
};

struct Extents {
    double nx = 0, ny = 0, nz = 0;
};

void eval_all(const Program& p, double x, double y, double z, double t, const Extents& e, double* out) {
    double st[kMaxStack];
    const std::size_t comps = p.begin.size() - 1;
    for (std::size_t c = 0; c < comps; ++c) {
        std::size_t sp = 0;
        for (std::size_t k = p.begin[c]; k < p.begin[c + 1]; ++k) {
            const Op& op = p.ops[k];
            switch (op.code) {
                case Code::Const: st[sp++] = op.value; break;
                case Code::X: st[sp++] = x; break;
                case Code::Y: st[sp++] = y; break;
                case Code::Z: st[sp++] = z; break;
                case Code::T: st[sp++] = t; break;
                case Code::Nx: st[sp++] = e.nx; break;
                case Code::Ny: st[sp++] = e.ny; break;
                case Code::Nz: st[sp++] = e.nz; break;
                case Code::Neg: st[sp - 1] = -st[sp - 1]; break;
                case Code::Add: --sp; st[sp - 1] = st[sp - 1] + st[sp]; break;
                case Code::Sub: --sp; st[sp - 1] = st[sp - 1] - st[sp]; break;
                case Code::Mul: --sp; st[sp - 1] = st[sp - 1] * st[sp]; break;
                case Code::Div: --sp; st[sp - 1] = st[sp - 1] / st[sp]; break;
                case Code::Pow: --sp; st[sp - 1] = std::pow(st[sp - 1], st[sp]); break;
                case Code::Lt: --sp; st[sp - 1] = st[sp - 1] < st[sp] ? 1.0 : 0.0; break;
                case Code::Le: --sp; st[sp - 1] = st[sp - 1] <= st[sp] ? 1.0 : 0.0; break;
                case Code::Gt: --sp; st[sp - 1] = st[sp - 1] > st[sp] ? 1.0 : 0.0; break;
                case Code::Ge: --sp; st[sp - 1] = st[sp - 1] >= st[sp] ? 1.0 : 0.0; break;
                case Code::Eq: --sp; st[sp - 1] = st[sp - 1] == st[sp] ? 1.0 : 0.0; break;
                case Code::Ne: --sp; st[sp - 1] = st[sp - 1] != st[sp] ? 1.0 : 0.0; break;
                case Code::Call1: st[sp - 1] = op.f1(st[sp - 1]); break;
                case Code::Call2: --sp; st[sp - 1] = op.f2(st[sp - 1], st[sp]); break;
                case Code::Where: sp -= 2; st[sp - 1] = st[sp - 1] != 0.0 ? st[sp] : st[sp + 1]; break;
            }
        }
        out[c] = st[0];
    }
}

}

Compiled compile(std::string_view text, const std::map<std::string, double>& constants, bool allow_xyz) {
    for (const auto& kv : constants) {
        const std::string& n = kv.first;
        bool valid = !n.empty() && is_letter(n[0]);
        for (const char ch : n) valid = valid && (is_letter(ch) || is_digit(ch));
        if (!valid) throw Error(ErrorKind::InvalidArgument, "IO-28: constant '" + n + "' is not a valid name (letter, then letters, digits or _)");
        if (!std::isfinite(kv.second)) throw Error(ErrorKind::InvalidArgument, "IO-28: constant '" + n + "' is not finite");
    }
    for (const auto& kv : constants)
        if (is_reserved_variable(kv.first) || find_function(kv.first))
            throw Error(ErrorKind::InvalidArgument, "IO-28: constant '" + kv.first + "' uses a reserved name");
    Parser parser(text, constants, allow_xyz);
    Compiled out;
    out.p = parser.run(out.components);
    return out;
}

void evaluate(const Compiled& c, const Point& pt, std::span<double> out) {
    if (!c.p) throw Error(ErrorKind::InvalidArgument, "IO-28: empty compiled expression");
    if (out.size() != c.components)
        throw Error(ErrorKind::InvalidArgument,
                    "IO-28: the expression has " + std::to_string(c.components) + " components but the output has " + std::to_string(out.size()));
    eval_all(*c.p, pt.x, pt.y, pt.z, pt.t, Extents{}, out.data());
}

void fill(const Compiled& c, std::array<std::uint32_t, 3> shape, double t_steps, std::span<float> out, std::optional<std::array<double, 3>> si,
          unsigned threads) {
    fill_mapped(c, shape, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, shape, t_steps, out, si, threads);
}

void fill_mapped(const Compiled& c, std::array<std::uint32_t, 3> shape,
                 std::array<double, 3> origin, std::array<double, 3> step,
                 std::array<std::uint32_t, 3> root_extents,
                 double t_steps, std::span<float> out,
                 std::optional<std::array<double, 3>> si, unsigned threads) {
    if (!c.p) throw Error(ErrorKind::InvalidArgument, "IO-28: empty compiled expression");
    const std::size_t nx = shape[0], ny = shape[1], nz = shape[2];
    const std::size_t cells = nx * ny * nz;
    if (out.size() != c.components * cells)
        throw Error(ErrorKind::InvalidArgument, "IO-28: the expression has " + std::to_string(c.components) + " components on " + std::to_string(cells) +
                                                    " cells, which needs " + std::to_string(c.components * cells) + " values, but the output has " +
                                                    std::to_string(out.size()));
    if (cells == 0) return;

    if (si && !(std::isfinite((*si)[0]) && std::isfinite((*si)[1]) && std::isfinite((*si)[2]) && (*si)[2] != 0.0))
        throw Error(ErrorKind::InvalidArgument, "IO-28: SI factors {m, s, factor} must be finite, factor non-zero");
    const Program& prog = *c.p;
    const std::size_t comps = c.components;
    const Extents ext{double(root_extents[0]), double(root_extents[1]), double(root_extents[2])};
    const double m = si ? (*si)[0] : 1.0;
    const double t = si ? t_steps * (*si)[1] : t_steps;
    const double factor = si ? (*si)[2] : 1.0;
    const bool si_mode = si.has_value();

    unsigned count = threads ? threads : std::thread::hardware_concurrency();
    if (count == 0) count = 1;
    count = static_cast<unsigned>(std::min<std::size_t>(count, nz));

    constexpr std::size_t kNone = ~std::size_t(0);
    std::vector<std::size_t> bad(count, kNone);

    auto work = [&](unsigned w) {
        const std::size_t k0 = nz * w / count, k1 = nz * (w + 1) / count;
        std::vector<double> v(comps);
        for (std::size_t k = k0; k < k1; ++k)
            for (std::size_t j = 0; j < ny; ++j)
                for (std::size_t i = 0; i < nx; ++i) {
                    const std::size_t n = (k * ny + j) * nx + i;
                    const double px = origin[0] + double(i) * step[0];
                    const double py = origin[1] + double(j) * step[1];
                    const double pz = origin[2] + double(k) * step[2];
                    const double x = si_mode ? px * m : px;
                    const double y = si_mode ? py * m : py;
                    const double z = si_mode ? pz * m : pz;
                    eval_all(prog, x, y, z, t, ext, v.data());
                    bool ok = true;
                    for (std::size_t q = 0; q < comps; ++q) {
                        const double val = si_mode ? v[q] / factor : v[q];
                        const float f = static_cast<float>(val);
                        if (!std::isfinite(val) || !std::isfinite(f)) ok = false;
                        out[q * cells + n] = f;
                    }
                    if (!ok) {
                        bad[w] = n;
                        return;
                    }
                }
    };

    if (count == 1) {
        work(0);
    } else {
        std::vector<std::thread> pool;
        auto join_all = [&] {
            for (std::thread& th : pool)
                if (th.joinable()) th.join();
        };
        try {
            pool.reserve(count - 1);
            for (unsigned w = 1; w < count; ++w) pool.emplace_back(work, w);
            work(0);
        } catch (...) {
            join_all();
            throw;
        }
        join_all();
    }

    for (unsigned w = 0; w < count; ++w) {
        if (bad[w] == kNone) continue;
        const std::size_t n = bad[w];
        const std::size_t i = n % nx, j = (n / nx) % ny, k = n / (nx * ny);
        throw Error(ErrorKind::InvalidArgument,
                    "IO-28: value not finite at cell (" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")");
    }
}

}
