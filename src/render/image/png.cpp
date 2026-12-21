#include <algorithm>
#include <array>
#include <cstddef>
#include <string>

#include "base/error.hpp"
#include "render/image/image.hpp"

#ifdef TURBOLBM_HAVE_ZLIB
#include <zlib.h>
#endif

namespace turbolbm::render {

namespace {

using Bytes = std::vector<std::uint8_t>;

std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* d, std::size_t n) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    for (std::size_t i = 0; i < n; ++i) crc = table[(crc ^ d[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

std::uint32_t adler32(const std::uint8_t* d, std::size_t n) {
    std::uint32_t a = 1, b = 0;
    constexpr std::uint32_t mod = 65521;
    while (n > 0) {
        const std::size_t m = std::min<std::size_t>(n, 5552);
        for (std::size_t i = 0; i < m; ++i) { a += d[i]; b += a; }
        a %= mod; b %= mod;
        d += m; n -= m;
    }
    return (b << 16) | a;
}

void put32(Bytes& v, std::uint32_t x) { for (int s = 24; s >= 0; s -= 8) v.push_back(std::uint8_t(x >> s)); }

void put_chunk(Bytes& out, const char (&type)[5], const std::uint8_t* data, std::size_t n) {
    put32(out, std::uint32_t(n));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data, data + n);
    const std::uint32_t crc = crc32_update(0xFFFFFFFFu, out.data() + start, out.size() - start) ^ 0xFFFFFFFFu;
    put32(out, crc);
}

Bytes zlib_stored(const Bytes& raw) {
    Bytes z;
    z.reserve(raw.size() + raw.size() / 65535 * 5 + 16);
    z.push_back(0x78); z.push_back(0x01);
    std::size_t pos = 0;
    do {
        const std::size_t n = std::min<std::size_t>(raw.size() - pos, 65535);
        const bool last = pos + n == raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back(std::uint8_t(n & 0xFF)); z.push_back(std::uint8_t(n >> 8));
        z.push_back(std::uint8_t(~n & 0xFF)); z.push_back(std::uint8_t((~n >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + std::ptrdiff_t(pos), raw.begin() + std::ptrdiff_t(pos + n));
        pos += n;
    } while (pos < raw.size());
    put32(z, adler32(raw.data(), raw.size()));
    return z;
}

}

bool png_zlib_available() {
#ifdef TURBOLBM_HAVE_ZLIB
    return true;
#else
    return false;
#endif
}

Bytes encode_png(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba, PngMode mode) {
    if (width == 0 || height == 0) throw Error(ErrorKind::InvalidArgument, "encode_png: width and height must be above 0");
    if (rgba == nullptr) throw Error(ErrorKind::InvalidArgument, "encode_png: null pixel pointer");
    if (mode == PngMode::zlib && !png_zlib_available())
        throw Error(ErrorKind::InvalidArgument, "encode_png: PngMode::zlib requested but this build has no zlib (GFX-9); use PngMode::stored");
    if (std::uint64_t(height) * (1 + 4 * std::uint64_t(width)) > 0x7FFFFFFFull)
        throw Error(ErrorKind::InvalidArgument, "encode_png: raw stream above 2^31 - 1 bytes (GFX-9)");

    const std::size_t row = std::size_t(width) * 4;
    Bytes raw;
    raw.reserve(std::size_t(height) * (row + 1));
    for (std::uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgba + y * row, rgba + (y + 1) * row);
    }

    Bytes z;
    if (mode == PngMode::stored) {
        z = zlib_stored(raw);
    } else {
#ifdef TURBOLBM_HAVE_ZLIB
        uLongf cap = compressBound(uLong(raw.size()));
        z.resize(cap);
        const int zrc = compress2(z.data(), &cap, raw.data(), uLong(raw.size()), Z_DEFAULT_COMPRESSION);
        if (zrc != Z_OK)
            throw Error(ErrorKind::Internal, "encode_png: zlib compress2 failed, code " + std::to_string(zrc));
        z.resize(cap);
#endif
    }

    Bytes out;
    out.reserve(z.size() + 64);
    const std::uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    out.insert(out.end(), sig, sig + 8);
    Bytes ihdr;
    put32(ihdr, width);
    put32(ihdr, height);
    ihdr.push_back(8);
    ihdr.push_back(6);
    ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    put_chunk(out, "IHDR", ihdr.data(), ihdr.size());
    put_chunk(out, "IDAT", z.data(), z.size());
    put_chunk(out, "IEND", nullptr, 0);
    return out;
}

void write_png(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba, PngMode mode) {
    const Bytes bytes = encode_png(width, height, rgba, mode);
    detail::write_bytes(path, bytes);
}

}
