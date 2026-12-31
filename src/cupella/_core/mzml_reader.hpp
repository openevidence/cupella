#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <zlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct SpectraRun {
    int64_t n_spectra = 0;
    std::vector<int64_t> offsets;         // size n_spectra + 1
    std::vector<double> mz;               // concatenated sorted m/z
    std::vector<float> intensity;         // concatenated >0 intensities
    std::vector<int32_t> scan_num;
    std::vector<uint8_t> ms_level;
    std::vector<float> rt_min;
    std::vector<double> precursor_mz;
    std::vector<double> iso_target;
    std::vector<double> iso_lower;
    std::vector<double> iso_upper;
    std::vector<int32_t> precursor_charge;
    std::vector<int32_t> parent_spec_idx; // -1 if none; parent MS2 index for MS3 scans
    std::vector<float> faims_cv;          // ion mobility (FAIMS) voltage; empty if the run states none, NaN for a scan without
    std::vector<float> mobility;          // 1/K0 of every peak in V s / cm^2; empty if the instrument does not measure it
    double mobility_peak = 0.0;           // standard deviation of the mobility peak of one ion species
    std::vector<float> mobility_lo;       // range of mobilities that a spectrum covers; empty if not measured
    std::vector<float> mobility_hi;
    int64_t n_profile_centroided = 0;     // count of MS:1000128 profile spectra centroided on load
};

// Survey scans by time, one list for every ion mobility voltage: at another voltage a scan shows other ions.
struct SurveyScans {
    struct Lane {
        float voltage;
        int32_t before = 0;             // survey scans in the lanes before this one
        std::vector<int32_t> index;
        std::vector<float> minute;
    };
    std::vector<Lane> lanes;

    static float voltage_of(const SpectraRun& run, size_t s) noexcept { return run.faims_cv.empty() ? std::numeric_limits<float>::quiet_NaN() : run.faims_cv[s]; }
    static bool same(float a, float b) noexcept { return a == b || (std::isnan(a) && std::isnan(b)); }

    explicit SurveyScans(const SpectraRun& run) {
        for (int64_t s = 0; s < run.n_spectra; ++s) {
            const size_t u = static_cast<size_t>(s);
            if (run.ms_level[u] != 1) continue;
            const float v = voltage_of(run, u);
            auto lane = std::find_if(lanes.begin(), lanes.end(), [&](const Lane& l) { return same(l.voltage, v); });
            if (lane == lanes.end()) { lanes.push_back({v, 0, {}, {}}); lane = lanes.end() - 1; }
            lane->index.push_back(static_cast<int32_t>(s));
        }
        int32_t before = 0;
        const auto earlier = [](float a, float b) noexcept { return std::isnan(a) != std::isnan(b) ? !std::isnan(a) : a < b; };
        for (Lane& l : lanes) {
            std::stable_sort(l.index.begin(), l.index.end(), [&](int32_t a, int32_t b) { return earlier(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]); });
            for (int32_t s : l.index) l.minute.push_back(run.rt_min[static_cast<size_t>(s)]);
            l.before = before;
            before += static_cast<int32_t>(l.index.size());
        }
    }
    // The scans at the voltage of a spectrum, or null.
    const Lane* of(const SpectraRun& run, size_t s) const noexcept {
        for (const Lane& l : lanes) if (same(l.voltage, voltage_of(run, s))) return &l;
        return nullptr;
    }
    static int32_t nearest(const Lane& l, float minute) noexcept {
        const auto next = std::lower_bound(l.minute.begin(), l.minute.end(), minute);
        const int32_t at = static_cast<int32_t>(next - l.minute.begin());
        return next == l.minute.end() || (next != l.minute.begin() && minute - *(next - 1) <= *next - minute) ? at - 1 : at;
    }
};


// Canonicalize spectrum order strictly by physical content (RT, ms_level, isolation window,
// precursor m/z & charge, peak count, and exact peak-content hash; independent of file position
// and scan_num). Fast-path checks order in O(N) with zero copies on already-canonical runs.
template <class Hash>
inline std::vector<int64_t> canonical_spectra(SpectraRun& run, Hash peak_hash) {
    const int64_t n = run.n_spectra;
    if (n <= 1) return {};
    auto dbl_ord = [](double v) noexcept -> double {
        return std::isnan(v) ? std::numeric_limits<double>::infinity() : v;
    };
    auto flt_ord = [](float v) noexcept -> float {
        return std::isnan(v) ? std::numeric_limits<float>::infinity() : v;
    };
    auto hdr_cmp = [&](int64_t a, int64_t b) noexcept -> int {
        const size_t ua = static_cast<size_t>(a), ub = static_cast<size_t>(b);
        float ra = flt_ord(run.rt_min[ua]), rb = flt_ord(run.rt_min[ub]);
        if (ra != rb) return ra < rb ? -1 : 1;
        if (run.ms_level[ua] != run.ms_level[ub]) return run.ms_level[ua] < run.ms_level[ub] ? -1 : 1;
        double la = dbl_ord(run.iso_lower[ua]), lb = dbl_ord(run.iso_lower[ub]);
        if (la != lb) return la < lb ? -1 : 1;
        double ha = dbl_ord(run.iso_upper[ua]), hb = dbl_ord(run.iso_upper[ub]);
        if (ha != hb) return ha < hb ? -1 : 1;
        double pa = dbl_ord(run.precursor_mz[ua]), pb = dbl_ord(run.precursor_mz[ub]);
        if (pa != pb) return pa < pb ? -1 : 1;
        if (run.precursor_charge[ua] != run.precursor_charge[ub]) return run.precursor_charge[ua] < run.precursor_charge[ub] ? -1 : 1;
        if (run.mobility_lo.size() == static_cast<size_t>(n)) {
            float mla = flt_ord(run.mobility_lo[ua]), mlb = flt_ord(run.mobility_lo[ub]);
            if (mla != mlb) return mla < mlb ? -1 : 1;
            float mha = flt_ord(run.mobility_hi[ua]), mhb = flt_ord(run.mobility_hi[ub]);
            if (mha != mhb) return mha < mhb ? -1 : 1;
        }
        int64_t na = run.offsets[ua + 1] - run.offsets[ua];
        int64_t nb = run.offsets[ub + 1] - run.offsets[ub];
        if (na != nb) return na < nb ? -1 : 1;
        return 0;
    };

    bool sorted = true;
    for (int64_t i = 0; i + 1 < n; ++i) {
        int c = hdr_cmp(i, i + 1);
        if (c > 0) { sorted = false; break; }
        if (c == 0 && peak_hash(i) > peak_hash(i + 1)) { sorted = false; break; }
    }
    if (sorted) return {};

    std::vector<uint64_t> ph(static_cast<size_t>(n), 0ULL);
    std::vector<int64_t> perm(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) perm[static_cast<size_t>(i)] = i;
    // Compute peak hashes only for spectra needed (full pass is linear and fast)
    for (int64_t i = 0; i < n; ++i) ph[static_cast<size_t>(i)] = peak_hash(i);

    std::stable_sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
        int c = hdr_cmp(a, b);
        if (c != 0) return c < 0;
        return ph[static_cast<size_t>(a)] < ph[static_cast<size_t>(b)];
    });

    SpectraRun out;
    out.n_spectra = n;
    out.offsets.resize(static_cast<size_t>(n) + 1, 0);
    out.mz.resize(run.mz.size());
    out.intensity.resize(run.intensity.size());
    out.scan_num.resize(static_cast<size_t>(n));
    out.ms_level.resize(static_cast<size_t>(n));
    out.rt_min.resize(static_cast<size_t>(n));
    out.precursor_mz.resize(static_cast<size_t>(n));
    out.iso_target.resize(static_cast<size_t>(n));
    out.iso_lower.resize(static_cast<size_t>(n));
    out.iso_upper.resize(static_cast<size_t>(n));
    out.precursor_charge.resize(static_cast<size_t>(n));
    out.parent_spec_idx.assign(static_cast<size_t>(n), -1);
    out.faims_cv.resize(run.faims_cv.size());
    out.mobility.resize(run.mobility.size());
    out.mobility_peak = run.mobility_peak;
    out.mobility_lo.resize(run.mobility_lo.size());
    out.mobility_hi.resize(run.mobility_hi.size());
    std::vector<int32_t> inv_perm(static_cast<size_t>(n), -1);
    for (int64_t oi = 0; oi < n; ++oi) inv_perm[static_cast<size_t>(perm[static_cast<size_t>(oi)])] = static_cast<int32_t>(oi);
    const bool has_par = (run.parent_spec_idx.size() == static_cast<size_t>(n));
    int64_t pos = 0;
    for (int64_t oi = 0; oi < n; ++oi) {
        const size_t uo = static_cast<size_t>(oi);
        const size_t ui = static_cast<size_t>(perm[uo]);
        const int64_t lo = run.offsets[ui];
        const int64_t len = run.offsets[ui + 1] - lo;
        out.offsets[uo] = pos;
        if (len > 0 && !run.mz.empty()) {
            std::memcpy(out.mz.data() + pos, run.mz.data() + lo, static_cast<size_t>(len) * sizeof(double));
            std::memcpy(out.intensity.data() + pos, run.intensity.data() + lo, static_cast<size_t>(len) * sizeof(float));
            if (!run.mobility.empty()) std::memcpy(out.mobility.data() + pos, run.mobility.data() + lo, static_cast<size_t>(len) * sizeof(float));
        }
        pos += len;
        out.scan_num[uo] = run.scan_num[ui];
        out.ms_level[uo] = run.ms_level[ui];
        out.rt_min[uo] = run.rt_min[ui];
        out.precursor_mz[uo] = run.precursor_mz[ui];
        out.iso_target[uo] = run.iso_target[ui];
        out.iso_lower[uo] = run.iso_lower[ui];
        out.iso_upper[uo] = run.iso_upper[ui];
        out.precursor_charge[uo] = run.precursor_charge[ui];
        if (!run.faims_cv.empty()) out.faims_cv[uo] = run.faims_cv[ui];
        if (!run.mobility_lo.empty()) { out.mobility_lo[uo] = run.mobility_lo[ui]; out.mobility_hi[uo] = run.mobility_hi[ui]; }
        if (has_par) {
            int32_t op = run.parent_spec_idx[ui];
            out.parent_spec_idx[uo] = (op >= 0 && op < n) ? inv_perm[static_cast<size_t>(op)] : -1;
        }
    }
    out.offsets[static_cast<size_t>(n)] = pos;
    run = std::move(out);
    return perm;
}

inline void canonicalize_run_order(SpectraRun& run) {
    auto peak_hash = [&](int64_t i) noexcept -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        const int64_t lo = run.offsets[static_cast<size_t>(i)];
        const int64_t hi = run.offsets[static_cast<size_t>(i + 1)];
        for (int64_t k = lo; k < hi; ++k) {
            uint64_t mb = 0;
            std::memcpy(&mb, &run.mz[static_cast<size_t>(k)], sizeof(uint64_t));
            uint32_t ib = 0;
            std::memcpy(&ib, &run.intensity[static_cast<size_t>(k)], sizeof(uint32_t));
            h ^= mb; h *= 1099511628211ULL;
            h ^= static_cast<uint64_t>(ib); h *= 1099511628211ULL;
        }
        return h;
    };
    canonical_spectra(run, peak_hash);
}

namespace detail {

inline const uint8_t* b64_table() {
    static uint8_t tbl[256];
    static bool init = false;
    if (!init) {
        std::memset(tbl, 0xFF, 256);
        for (int c = 'A'; c <= 'Z'; ++c) tbl[c] = static_cast<uint8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) tbl[c] = static_cast<uint8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) tbl[c] = static_cast<uint8_t>(c - '0' + 52);
        tbl[static_cast<unsigned char>('+')] = 62;
        tbl[static_cast<unsigned char>('/')] = 63;
        init = true;
    }
    return tbl;
}

inline void base64_decode(std::string_view src, std::vector<uint8_t>& out) {
    const uint8_t* tbl = b64_table();
    out.resize((src.size() / 4) * 3 + 4);
    const unsigned char* in = reinterpret_cast<const unsigned char*>(src.data());
    size_t at = 0, n = 0;
    // Whole groups of four digits; the first other character ends this part.
    for (; at + 4 <= src.size(); at += 4, n += 3) {
        const uint32_t a = tbl[in[at]], b = tbl[in[at + 1]], c = tbl[in[at + 2]], d = tbl[in[at + 3]];
        if ((a | b | c | d) > 63U) break;
        const uint32_t v = a << 18 | b << 12 | c << 6 | d;
        out[n] = static_cast<uint8_t>(v >> 16);
        out[n + 1] = static_cast<uint8_t>(v >> 8);
        out[n + 2] = static_cast<uint8_t>(v);
    }
    uint32_t val = 0;
    int valb = -8;
    for (; at < src.size(); ++at) {
        const unsigned char c = in[at];
        if (c == '=') break;
        if (c <= ' ') continue;
        const uint8_t d = tbl[c];
        if (d == 0xFF) throw std::runtime_error("Invalid base64 character in mzML binary block");
        val = (val << 6) | d;
        valb += 6;
        if (valb >= 0) {
            out[n++] = static_cast<uint8_t>((val >> valb) & 0xFF);
            valb -= 8;
        }
    }
    out.resize(n);
}

inline void zlib_inflate(const std::vector<uint8_t>& in, std::vector<uint8_t>& out, size_t hint) {
    if (in.empty()) { out.clear(); return; }
    size_t cap = std::max<size_t>(hint, in.size() * 4);
    if (cap < 64) cap = 64;
    for (int attempt = 0; attempt < 16; ++attempt) {
        out.resize(cap);
        uLongf dest_len = static_cast<uLongf>(cap);
        int rc = ::uncompress(out.data(), &dest_len, in.data(), static_cast<uLong>(in.size()));
        if (rc == Z_OK) {
            out.resize(static_cast<size_t>(dest_len));
            return;
        }
        if (rc != Z_BUF_ERROR) {
            throw std::runtime_error("zlib decompression failed in mzML (code " + std::to_string(rc) + ")");
        }
        cap *= 2;
        if (cap > (size_t(1) << 30)) throw std::runtime_error("zlib buffer exceeded 1 GiB in mzML");
    }
    throw std::runtime_error("zlib decompression exceeded retry budget");
}

inline std::string_view find_attr(std::string_view tag, std::string_view key) {
    std::string needle;
    needle.reserve(key.size() + 1);
    needle.append(key);
    needle.push_back('=');
    size_t pos = tag.find(needle);
    while (pos != std::string_view::npos) {
        if (pos == 0 || std::isspace(static_cast<unsigned char>(tag[pos - 1]))) {
            size_t qpos = pos + needle.size();
            if (qpos < tag.size() && (tag[qpos] == '"' || tag[qpos] == '\'')) {
                char quote = tag[qpos];
                size_t start = qpos + 1;
                size_t end = tag.find(quote, start);
                if (end != std::string_view::npos) return tag.substr(start, end - start);
                return {};
            }
        }
        pos = tag.find(needle, pos + 1);
    }
    return {};
}

inline double parse_double(std::string_view sv, double fallback = 0.0) {
    if (sv.empty()) return fallback;
    char buf[128];
    size_t n = std::min(sv.size(), sizeof(buf) - 1);
    std::memcpy(buf, sv.data(), n);
    buf[n] = '\0';
    char* end = nullptr;
    double v = std::strtod(buf, &end);
    if (end == buf || !std::isfinite(v)) return fallback;
    return v;
}

inline bool is_hex_prefix(const char* p, const char* lim) {
    while (p < lim && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (p < lim && (*p == '+' || *p == '-')) ++p;
    return (p + 1 < lim && p[0] == '0' && (p[1] == 'x' || p[1] == 'X'));
}

inline int32_t parse_int(std::string_view sv, int32_t fallback = 0) {
    if (sv.empty()) return fallback;
    char buf[64];
    size_t n = std::min(sv.size(), sizeof(buf) - 1);
    std::memcpy(buf, sv.data(), n);
    buf[n] = '\0';
    char* end = nullptr;
    long v = std::strtol(buf, &end, 10);
    if (end == buf) return fallback;
    return static_cast<int32_t>(v);
}


enum class NumpressMode : uint8_t { None = 0, Linear = 1, Pic = 2, Slof = 3 };

inline double numpress_decode_fixed_point(const uint8_t* data) noexcept {
    uint64_t u = (static_cast<uint64_t>(data[0]) << 56) |
                 (static_cast<uint64_t>(data[1]) << 48) |
                 (static_cast<uint64_t>(data[2]) << 40) |
                 (static_cast<uint64_t>(data[3]) << 32) |
                 (static_cast<uint64_t>(data[4]) << 24) |
                 (static_cast<uint64_t>(data[5]) << 16) |
                 (static_cast<uint64_t>(data[6]) << 8)  |
                 static_cast<uint64_t>(data[7]);
    double fp = 0.0;
    std::memcpy(&fp, &u, 8);
    return fp;
}

inline void numpress_decode_int(
    const uint8_t* data,
    size_t& di,
    size_t max_di,
    size_t& half,
    uint32_t& res
) {
    if (di >= max_di) throw std::runtime_error("Corrupt MS-Numpress stream: unexpected EOF");
    uint8_t head = 0;
    if (half == 0) {
        head = static_cast<uint8_t>(data[di] >> 4);
    } else {
        head = static_cast<uint8_t>(data[di] & 0x0Fu);
        ++di;
    }
    half = 1 - half;
    res = 0;
    size_t n = 0;
    if (head <= 8) {
        n = head;
    } else {
        n = static_cast<size_t>(head - 8);
        uint32_t mask = 0xF0000000u;
        for (size_t i = 0; i < n; ++i) {
            res |= (mask >> (4 * i));
        }
    }
    if (n == 8) return;
    const size_t need_nibbles = 8 - n;
    const size_t avail_nibbles = (di < max_di) ? ((max_di - di) * 2 - half) : 0;
    if (need_nibbles > avail_nibbles) {
        throw std::runtime_error("Corrupt MS-Numpress stream: truncated integer payload");
    }
    for (size_t i = n; i < 8; ++i) {
        uint8_t hb = 0;
        if (half == 0) {
            hb = static_cast<uint8_t>(data[di] >> 4);
        } else {
            hb = static_cast<uint8_t>(data[di] & 0x0Fu);
            ++di;
        }
        res |= (static_cast<uint32_t>(hb) << ((i - n) * 4));
        half = 1 - half;
    }
}

inline void decode_numpress_linear(const uint8_t* data, size_t nbytes, std::vector<double>& out) {
    out.clear();
    if (nbytes == 0) return;
    if (nbytes < 8) throw std::runtime_error("Corrupt MS-Numpress Linear array: shorter than 8-byte header");
    const double fp = numpress_decode_fixed_point(data);
    if (!std::isfinite(fp) || fp <= 0.0) {
        throw std::runtime_error("Corrupt MS-Numpress Linear array: fixed-point scale must be finite and positive");
    }
    if (nbytes == 8) return;
    if (nbytes < 12) throw std::runtime_error("Corrupt MS-Numpress Linear array: truncated first value");
    out.reserve((nbytes - 8) * 2);
    int64_t ints[3] = {0, 0, 0};
    uint32_t u1 = static_cast<uint32_t>(data[8]) |
                  (static_cast<uint32_t>(data[9]) << 8) |
                  (static_cast<uint32_t>(data[10]) << 16) |
                  (static_cast<uint32_t>(data[11]) << 24);
    ints[1] = static_cast<int64_t>(u1);
    out.push_back(static_cast<double>(ints[1]) / fp);
    if (nbytes == 12) return;
    if (nbytes < 16) throw std::runtime_error("Corrupt MS-Numpress Linear array: truncated second value");
    uint32_t u2 = static_cast<uint32_t>(data[12]) |
                  (static_cast<uint32_t>(data[13]) << 8) |
                  (static_cast<uint32_t>(data[14]) << 16) |
                  (static_cast<uint32_t>(data[15]) << 24);
    ints[2] = static_cast<int64_t>(u2);
    out.push_back(static_cast<double>(ints[2]) / fp);

    size_t di = 16, half = 0;
    while (di < nbytes) {
        if (di == nbytes - 1 && half == 1 && (data[di] & 0x0Fu) == 0x0u) break;
        ints[0] = ints[1];
        ints[1] = ints[2];
        uint32_t buff = 0;
        numpress_decode_int(data, di, nbytes, half, buff);
        const int64_t diff = static_cast<int64_t>(static_cast<int32_t>(buff));
        const __int128 step = static_cast<__int128>(ints[1]) - static_cast<__int128>(ints[0]);
        const __int128 extrapol = static_cast<__int128>(ints[1]) + step;
        const __int128 y128 = extrapol + static_cast<__int128>(diff);
        constexpr __int128 kI64Min = static_cast<__int128>(std::numeric_limits<int64_t>::min());
        constexpr __int128 kI64Max = static_cast<__int128>(std::numeric_limits<int64_t>::max());
        if (extrapol < kI64Min || extrapol > kI64Max || y128 < kI64Min || y128 > kI64Max) {
            throw std::runtime_error("Corrupt MS-Numpress Linear array: integer extrapolation overflow");
        }
        const int64_t y = static_cast<int64_t>(y128);
        out.push_back(static_cast<double>(y) / fp);
        ints[2] = y;
    }
}

inline void decode_numpress_pic(const uint8_t* data, size_t nbytes, std::vector<double>& out) {
    out.clear();
    if (nbytes == 0) return;
    out.reserve(nbytes * 2);
    size_t di = 0, half = 0;
    while (di < nbytes) {
        if (di == nbytes - 1 && half == 1 && (data[di] & 0x0Fu) == 0x0u) break;
        uint32_t x = 0;
        numpress_decode_int(data, di, nbytes, half, x);
        out.push_back(static_cast<double>(x));
    }
}

inline void decode_numpress_slof(const uint8_t* data, size_t nbytes, std::vector<double>& out) {
    out.clear();
    if (nbytes == 0) return;
    if (nbytes < 8) throw std::runtime_error("Corrupt MS-Numpress Slof array: shorter than 8-byte header");
    if ((nbytes - 8) % 2 != 0) throw std::runtime_error("Corrupt MS-Numpress Slof array: misaligned 16-bit payload");
    const double fp = numpress_decode_fixed_point(data);
    if (!std::isfinite(fp) || fp <= 0.0) {
        throw std::runtime_error("Corrupt MS-Numpress Slof array: invalid fixed-point scale");
    }
    const size_t cnt = (nbytes - 8) / 2;
    out.resize(cnt);
    for (size_t k = 0; k < cnt; ++k) {
        const size_t off = 8 + 2 * k;
        const uint16_t x = static_cast<uint16_t>(data[off] | (static_cast<uint16_t>(data[off + 1]) << 8));
        out[k] = std::exp(static_cast<double>(x) / fp) - 1.0;
    }
}

// Parameter-free 3-point parabolic apex centroiding for MS:1000128 profile spectra
inline void centroid_profile_spectrum(std::vector<double>& mz, std::vector<double>& inten) {
    const size_t n = mz.size();
    if (n < 3) return;
    std::vector<double> c_mz;
    std::vector<double> c_in;
    c_mz.reserve(n / 4 + 1);
    c_in.reserve(n / 4 + 1);
    size_t i = 0;
    while (i < n) {
        const double yi = inten[i];
        if (!std::isfinite(yi) || yi <= 0.0) { ++i; continue; }
        // Handle flat plateau peaks cleanly by collapsing equal-height adjacent points
        size_t j = i;
        while (j + 1 < n && inten[j + 1] == yi) ++j;
        const double y_left = (i > 0 && std::isfinite(inten[i - 1])) ? inten[i - 1] : 0.0;
        const double y_right = (j + 1 < n && std::isfinite(inten[j + 1])) ? inten[j + 1] : 0.0;
        if (yi > y_left && yi > y_right) {
            double apex_mz = 0.5 * (mz[i] + mz[j]);
            if (i == j && i > 0 && i + 1 < n && y_left > 0.0 && y_right > 0.0 &&
                std::isfinite(mz[i - 1]) && std::isfinite(mz[i]) && std::isfinite(mz[i + 1])) {
                const double x0 = mz[i - 1], x1 = mz[i], x2 = mz[i + 1];
                if (x0 < x1 && x1 < x2) {
                    const double l0 = std::log(y_left), l1 = std::log(yi), l2 = std::log(y_right);
                    const double d01 = x1 - x0, d12 = x2 - x1, d02 = x2 - x0;
                    // Exact 3-point Lagrange parabola vertex on non-uniform m/z grid
                    const double a = l0 / (d01 * d02) - l1 / (d01 * d12) + l2 / (d12 * d02);
                    const double b = -l0 * (x1 + x2) / (d01 * d02) + l1 * (x0 + x2) / (d01 * d12) - l2 * (x0 + x1) / (d12 * d02);
                    if (std::isfinite(a) && std::isfinite(b) && a < -1e-18) {
                        const double xv = -0.5 * b / a;
                        if (xv > x0 && xv < x2) apex_mz = xv;
                    }
                }
            }
            c_mz.push_back(apex_mz);
            c_in.push_back(yi);
        }
        i = j + 1;
    }
    mz.swap(c_mz);
    inten.swap(c_in);
}

struct RawSpectrum {
    int32_t scan_num = 0;
    uint8_t ms_level = 0;
    float rt_min = 0.0f;
    double precursor_mz = 0.0;
    double iso_target = 0.0;
    double iso_lower_off = 0.0;
    double iso_upper_off = 0.0;
    int32_t precursor_charge = 0;
    float faims_cv = std::numeric_limits<float>::quiet_NaN();
    bool is_profile = false;
    bool had_nonfinite = false;
    std::string id_str;
    std::vector<std::string> precursor_refs;
    std::vector<double> mz;
    std::vector<float> intensity;
};

inline void parse_one_spectrum(
    std::string_view block,
    int64_t idx,
    RawSpectrum& out,
    std::vector<uint8_t>& b64buf,
    std::vector<uint8_t>& zbuf
) {
    out.scan_num = static_cast<int32_t>(idx + 1);
    out.ms_level = 0;
    out.rt_min = 0.0f;
    out.precursor_mz = 0.0;
    out.iso_target = 0.0;
    out.iso_lower_off = 0.0;
    out.iso_upper_off = 0.0;
    out.precursor_charge = 0;
    out.had_nonfinite = false;
    out.faims_cv = std::numeric_limits<float>::quiet_NaN();
    out.is_profile = false;
    out.id_str.clear();
    out.precursor_refs.clear();
    out.mz.clear();
    out.intensity.clear();

    // Parse opening <spectrum ...>
    size_t gt = block.find('>');
    if (gt == std::string_view::npos) throw std::runtime_error("Malformed <spectrum> tag");
    std::string_view head = block.substr(0, gt);
    auto id_sv = find_attr(head, "id");
    if (!id_sv.empty()) out.id_str.assign(id_sv.data(), id_sv.size());
    size_t sp = id_sv.find("scan=");
    if (sp != std::string_view::npos) {
        out.scan_num = parse_int(id_sv.substr(sp + 5), out.scan_num);
    }
    int32_t def_len = parse_int(find_attr(head, "defaultArrayLength"), 0);
    bool in_binary_array = false;
    bool is_mz = false;
    bool is_int = false;
    bool is_64 = true;
    bool is_zlib = false;
    NumpressMode numpress = NumpressMode::None;
    bool in_precursor = false;

    std::vector<double> tmp_mz;
    std::vector<double> tmp_int;

    size_t pos = gt + 1;
    const size_t N = block.size();
    while (pos < N) {
        size_t lt = block.find('<', pos);
        if (lt == std::string_view::npos) break;
        size_t end_gt = block.find('>', lt + 1);
        if (end_gt == std::string_view::npos) throw std::runtime_error("Truncated XML tag inside <spectrum>");
        std::string_view tag = block.substr(lt + 1, end_gt - lt - 1);
        pos = end_gt + 1;
        if (tag.empty()) continue;

        if (tag.rfind("cvParam ", 0) == 0 || tag.rfind("cvParam\t", 0) == 0) {
            auto acc = find_attr(tag, "accession");
            if (acc == "MS:1000511") {
                out.ms_level = static_cast<uint8_t>(parse_int(find_attr(tag, "value"), 0));
            } else if (acc == "MS:1000016") {
                double v = parse_double(find_attr(tag, "value"), 0.0);
                auto ua = find_attr(tag, "unitAccession");
                if (ua == "UO:0000010") v /= 60.0; // seconds -> minutes
                out.rt_min = static_cast<float>(v);
            } else if (acc == "MS:1001581") {
                out.faims_cv = static_cast<float>(parse_double(find_attr(tag, "value"), std::numeric_limits<double>::quiet_NaN()));
            } else if (acc == "MS:1000827") {
                out.iso_target = parse_double(find_attr(tag, "value"), 0.0);
            } else if (acc == "MS:1000828") {
                out.iso_lower_off = parse_double(find_attr(tag, "value"), 0.0);
            } else if (acc == "MS:1000829") {
                out.iso_upper_off = parse_double(find_attr(tag, "value"), 0.0);
            } else if (acc == "MS:1000744" && in_precursor && out.precursor_mz == 0.0) {
                out.precursor_mz = parse_double(find_attr(tag, "value"), 0.0);
            } else if (acc == "MS:1000041" && in_precursor && out.precursor_charge == 0) {
                out.precursor_charge = parse_int(find_attr(tag, "value"), 0);
            } else if (acc == "MS:1000128") {
                out.is_profile = true;
            } else if (acc == "MS:1000127") {
                out.is_profile = false;
            } else if (in_binary_array) {
                if (acc == "MS:1000514") { is_mz = true; is_int = false; }
                else if (acc == "MS:1000515") { is_int = true; is_mz = false; }
                else if (acc == "MS:1000523") is_64 = true;
                else if (acc == "MS:1000521") is_64 = false;
                else if (acc == "MS:1000574") is_zlib = true;
                else if (acc == "MS:1000576") is_zlib = false;
                else if (acc == "MS:1002312") numpress = NumpressMode::Linear;
                else if (acc == "MS:1002313") numpress = NumpressMode::Pic;
                else if (acc == "MS:1002314") numpress = NumpressMode::Slof;
                else if (acc == "MS:1002746") { is_zlib = true; numpress = NumpressMode::Linear; }
                else if (acc == "MS:1002747") { is_zlib = true; numpress = NumpressMode::Pic; }
                else if (acc == "MS:1002748") { is_zlib = true; numpress = NumpressMode::Slof; }
            }
        } else if (tag.rfind("binaryDataArray", 0) == 0 && (tag.size() == 15 || tag[15] == ' ')) {
            in_binary_array = true;
            is_mz = is_int = false;
            is_64 = true;
            is_zlib = false;
            numpress = NumpressMode::None;
        } else if (tag == "/binaryDataArray") {
            in_binary_array = false;
        } else if (tag.rfind("precursor", 0) == 0 && tag.size() > 9 && std::isspace(static_cast<unsigned char>(tag[9]))) {
            auto sref = find_attr(tag, "spectrumRef");
            if (!sref.empty()) out.precursor_refs.emplace_back(sref.data(), sref.size());
        } else if (tag.rfind("selectedIon", 0) == 0 && (tag.size() == 11 || tag[11] == ' ')) {
            in_precursor = true;
        } else if (tag == "/selectedIon") {
            in_precursor = false;
        } else if (tag == "binary" && in_binary_array && (is_mz || is_int)) {
            size_t close = block.find("</binary>", pos);
            if (close == std::string_view::npos) throw std::runtime_error("Missing </binary> tag in mzML");
            std::string_view b64 = block.substr(pos, close - pos);
            pos = close + 9;
            base64_decode(b64, b64buf);
            const std::vector<uint8_t>* raw_ptr = &b64buf;
            if (is_zlib) {
                size_t hint = static_cast<size_t>(std::max<int32_t>(def_len, 16)) * (is_64 ? 8 : 4);
                zlib_inflate(b64buf, zbuf, hint);
                raw_ptr = &zbuf;
            }
            const uint8_t* ptr = raw_ptr->data();
            size_t nbytes = raw_ptr->size();
            auto& dst = is_mz ? tmp_mz : tmp_int;
            if (numpress == NumpressMode::Linear) {
                decode_numpress_linear(ptr, nbytes, dst);
            } else if (numpress == NumpressMode::Pic) {
                decode_numpress_pic(ptr, nbytes, dst);
            } else if (numpress == NumpressMode::Slof) {
                decode_numpress_slof(ptr, nbytes, dst);
            } else if (is_64) {
                if (nbytes % 8 != 0) throw std::runtime_error("Misaligned 64-bit float array in mzML");
                size_t cnt = nbytes / 8;
                dst.resize(cnt);
                if (cnt > 0) std::memcpy(dst.data(), ptr, nbytes);
            } else {
                if (nbytes % 4 != 0) throw std::runtime_error("Misaligned 32-bit float array in mzML");
                size_t cnt = nbytes / 4;
                dst.resize(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    float f = 0.0f;
                    std::memcpy(&f, ptr + i * 4, 4);
                    dst[i] = static_cast<double>(f);
                }
            }
        }
    }

    if (out.precursor_mz == 0.0 && out.iso_target > 0.0) out.precursor_mz = out.iso_target;
    if (tmp_mz.size() != tmp_int.size()) {
        throw std::runtime_error("m/z and intensity array length mismatch in mzML spectrum");
    }
    if (out.is_profile && tmp_mz.size() >= 3) {
        centroid_profile_spectrum(tmp_mz, tmp_int);
    }
    const size_t m = tmp_mz.size();
    constexpr double MAX_F32 = static_cast<double>(std::numeric_limits<float>::max());
    auto valid_peak = [](double mz, double inten, float& fi) noexcept -> bool {
        if (!std::isfinite(mz) || mz <= 0.0 || !std::isfinite(inten) || inten <= 0.0 || inten > MAX_F32) {
            return false;
        }
        fi = static_cast<float>(inten);
        return fi > 0.0f;
    };
    bool sorted = true;
    double prev = -1.0;
    size_t valid = 0;
    for (size_t i = 0; i < m; ++i) {
        if (!std::isfinite(tmp_mz[i]) || !std::isfinite(tmp_int[i])) {
            out.had_nonfinite = true;
            continue;
        }
        float fi = 0.0f;
        if (valid_peak(tmp_mz[i], tmp_int[i], fi)) {
            if (tmp_mz[i] < prev) sorted = false;
            prev = tmp_mz[i];
            ++valid;
        }
    }
    out.mz.reserve(valid);
    out.intensity.reserve(valid);
    if (sorted) {
        for (size_t i = 0; i < m; ++i) {
            float fi = 0.0f;
            if (valid_peak(tmp_mz[i], tmp_int[i], fi)) {
                out.mz.push_back(tmp_mz[i]);
                out.intensity.push_back(fi);
            }
        }
    } else {
        std::vector<std::pair<double, float>> pairs;
        pairs.reserve(valid);
        for (size_t i = 0; i < m; ++i) {
            float fi = 0.0f;
            if (valid_peak(tmp_mz[i], tmp_int[i], fi)) {
                pairs.emplace_back(tmp_mz[i], fi);
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });
        for (const auto& kv : pairs) {
            out.mz.push_back(kv.first);
            out.intensity.push_back(kv.second);
        }
    }
}

} // namespace detail

inline SpectraRun read_mzml(const std::string& path, int n_threads = 0) {
    // Initialize b64 table before entering parallel region
    (void)detail::b64_table();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open mzML file: " + path);
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) throw std::runtime_error("Empty mzML file: " + path);
    ifs.seekg(0, std::ios::beg);
    unsigned char magic[2] = {0, 0};
    const bool has_magic = (sz >= 2) && static_cast<bool>(ifs.read(reinterpret_cast<char*>(magic), 2));
    ifs.seekg(0, std::ios::beg);
    const bool is_gzip = has_magic && (magic[0] == 0x1Fu && magic[1] == 0x8Bu);

    struct StrictGzipReader {
        std::ifstream* in = nullptr;
        z_stream zs{};
        bool active = false;
        bool finished = false;
        bool in_member = false;
        std::vector<unsigned char> in_buf;

        void init(std::ifstream& stream, const std::string& pth) {
            in = &stream;
            in_buf.resize(1U << 20);
            zs.zalloc = Z_NULL;
            zs.zfree = Z_NULL;
            zs.opaque = Z_NULL;
            zs.avail_in = 0;
            zs.next_in = Z_NULL;
            if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
                throw std::runtime_error("Failed to initialize zlib gzip decoder for: " + pth);
            }
            active = true;
            in_member = true;
        }
        ~StrictGzipReader() {
            if (active) inflateEnd(&zs);
        }
        size_t read_chunk(char* dst, size_t max_out, const std::string& pth) {
            if (finished || max_out == 0) return 0;
            size_t total_out = 0;
            while (total_out < max_out && !finished) {
                if (zs.avail_in == 0) {
                    in->read(reinterpret_cast<char*>(in_buf.data()), static_cast<std::streamsize>(in_buf.size()));
                    const std::streamsize got = in->gcount();
                    if (got < 0 || (got == 0 && !in->eof())) {
                        throw std::runtime_error("Failed to read gzipped mzML file: " + pth);
                    }
                    if (got == 0) {
                        if (in_member) {
                            throw std::runtime_error("Truncated gzipped mzML stream (incomplete member or missing CRC32/ISIZE trailer): " + pth);
                        }
                        finished = true;
                        break;
                    }
                    zs.next_in = in_buf.data();
                    zs.avail_in = static_cast<uInt>(got);
                }
                if (!in_member) {
                    if (inflateReset(&zs) != Z_OK) {
                        throw std::runtime_error("Failed to reset zlib gzip decoder for next member: " + pth);
                    }
                    in_member = true;
                }
                const size_t rem = max_out - total_out;
                const uInt out_cap = static_cast<uInt>(std::min<size_t>(rem, 1U << 30));
                zs.next_out = reinterpret_cast<Bytef*>(dst + total_out);
                zs.avail_out = out_cap;
                const int ret = inflate(&zs, Z_NO_FLUSH);
                total_out += static_cast<size_t>(out_cap - zs.avail_out);
                if (ret == Z_STREAM_END) {
                    in_member = false;
                } else if (ret == Z_OK) {
                    continue;
                } else if (ret == Z_BUF_ERROR && zs.avail_in == 0) {
                    continue;
                } else {
                    throw std::runtime_error("Corrupt or truncated gzipped mzML stream (zlib error " + std::to_string(ret) + "): " + pth);
                }
            }
            return total_out;
        }
    } gzr;
    if (is_gzip) {
        gzr.init(ifs, path);
    }

    // Keep only one source window and a not-yet-closed spectrum. A
    // spectrum can span arbitrarily many windows. Scan only the new
    // bytes plus the possible crossing prefix of the token being sought.
    constexpr size_t read_size = 16U << 20;
    constexpr std::string_view start = "<spectrum ", finish = "</spectrum>";
    constexpr std::string_view root = "<mzML", end = "</mzML>";
    bool has_root = false, has_end = false, pending = false;
    std::string buf, failure;
    SpectraRun run;
    run.offsets.push_back(0);
    // Base64 encodes three bytes in four characters. Uncompressed peaks
    // take at least two float32 values each. This reserves capacity only:
    // zlib may yield more points and insert() then grows the columns.
    const auto uncompressed = (static_cast<uint64_t>(sz) / 4 * 3) / (2 * sizeof(float));
    if (!is_gzip && uncompressed <= run.mz.max_size() && uncompressed <= run.intensity.max_size()) {
        try {
            run.mz.reserve(static_cast<size_t>(uncompressed));
            run.intensity.reserve(static_cast<size_t>(uncompressed));
        } catch (const std::bad_alloc&) {
            // A sparse file or a small address space may not admit the hint.
            std::vector<double>().swap(run.mz);
        }
    }
    std::vector<detail::RawSpectrum> raw;
    std::vector<std::pair<size_t, size_t>> spans;
#ifdef _OPENMP
    const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#else
    (void)n_threads;
#endif
    while (is_gzip || sz > 0) {
        const size_t prefix = buf.size();
        size_t count = 0;
        if (is_gzip) {
            buf.resize(prefix + read_size);
            const size_t got = gzr.read_chunk(buf.data() + prefix, read_size, path);
            if (got == 0) {
                buf.resize(prefix);
                break;
            }
            count = got;
            buf.resize(prefix + count);
        } else {
            count = static_cast<size_t>(std::min<std::streamsize>(sz, read_size));
            buf.resize(prefix + count);
            if (!ifs.read(buf.data() + prefix, static_cast<std::streamsize>(count))) {
                throw std::runtime_error("Failed to read mzML file: " + path);
            }
            sz -= static_cast<std::streamsize>(count);
        }
        const std::string_view sv(buf);
        const size_t join = prefix - std::min(prefix, end.size() - 1);
        has_root = has_root || sv.find(root, join) != std::string_view::npos;
        has_end = has_end || sv.find(end, join) != std::string_view::npos;
        spans.clear();
        size_t pos = 0, hold = 0;
        // The entire unfinished spectrum, if any, begins at byte zero.
        while (true) {
            const size_t first = pending ? 0 : sv.find(start, pos);
            if (first == std::string_view::npos) {
                hold = sv.size() - std::min(sv.size(), start.size() - 1);
                break;
            }
            const size_t cursor = pending ? prefix - std::min(prefix, finish.size() - 1) : first + start.size();
            const size_t last = sv.find(finish, cursor);
            if (last == std::string_view::npos) {
                pending = true;
                hold = first;
                break;
            }
            pending = false;
            spans.emplace_back(first, last - first);
            pos = last + finish.size();
        }
        if (!spans.empty() && failure.empty()) {
            const size_t base = raw.size();
            raw.resize(base + spans.size());
            std::vector<std::string> errors(spans.size());
#ifdef _OPENMP
            #pragma omp parallel num_threads(nt)
#endif
            {
                std::vector<uint8_t> b64buf, zbuf;
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 16)
#endif
                for (size_t i = 0; i < spans.size(); ++i) {
                    const auto [first, len] = spans[i];
                    try {
                        detail::parse_one_spectrum(sv.substr(first, len), static_cast<int64_t>(base + i),
                                                   raw[base + i], b64buf, zbuf);
                    } catch (const std::exception& ex) {
                        errors[i] = ex.what();
                    }
                }
            }
            // Report the first decoding error in file order, after full
            // structural validation, regardless of worker scheduling.
            for (const auto& error : errors) if (!error.empty()) { failure = error; break; }
            if (failure.empty()) {
                // Keep file order (including unresolved parent links) until
                // the complete run is available for canonical sorting; gather peak blocks in parallel.
                const size_t n_batch = raw.size() - base;
                const int64_t cur_peaks = static_cast<int64_t>(run.mz.size());
                std::vector<int64_t> rel_off(n_batch + 1, 0);
                for (size_t k = 0; k < n_batch; ++k) {
                    rel_off[k + 1] = rel_off[k] + static_cast<int64_t>(raw[base + k].mz.size());
                }
                const int64_t add_peaks = rel_off[n_batch];
                run.mz.resize(static_cast<size_t>(cur_peaks + add_peaks));
                run.intensity.resize(static_cast<size_t>(cur_peaks + add_peaks));
                for (size_t k = 0; k < n_batch; ++k) {
                    run.offsets.push_back(cur_peaks + rel_off[k + 1]);
                }
#ifdef _OPENMP
                #pragma omp parallel for num_threads(nt) schedule(dynamic, 32) if(nt > 1 && add_peaks >= 65536)
#endif
                for (int64_t kk = 0; kk < static_cast<int64_t>(n_batch); ++kk) {
                    const size_t k = static_cast<size_t>(kk);
                    auto& r = raw[base + k];
                    const size_t cnt = r.mz.size();
                    if (cnt > 0) {
                        const size_t dst_o = static_cast<size_t>(cur_peaks + rel_off[k]);
                        std::memcpy(run.mz.data() + dst_o, r.mz.data(), cnt * sizeof(double));
                        std::memcpy(run.intensity.data() + dst_o, r.intensity.data(), cnt * sizeof(float));
                    }
                    std::vector<double>().swap(r.mz);
                    std::vector<float>().swap(r.intensity);
                }
            }
        }
        if (hold != 0) buf.erase(0, hold);
    }
    if (!has_root) throw std::runtime_error("File is not valid mzML (missing <mzML> root): " + path);
    if (pending) throw std::runtime_error("Truncated mzML: unclosed <spectrum> element");
    if (!has_end) throw std::runtime_error("Truncated mzML: missing </mzML> closing tag");
    if (!failure.empty()) throw std::runtime_error(failure);
    const int64_t n = static_cast<int64_t>(raw.size());
    if (n == 0) throw std::runtime_error("mzML file contains zero spectra: " + path);
    bool any_nonfinite = false;
    for (int64_t i = 0; i < n; ++i) {
        if (raw[static_cast<size_t>(i)].had_nonfinite) { any_nonfinite = true; break; }
    }
    if (run.mz.empty() && any_nonfinite) {
        throw std::runtime_error("mzML file contains only non-finite (NaN/Inf) peaks and zero valid peaks: " + path);
    }
    std::string().swap(buf);

    run.n_spectra = n;
    int64_t n_prof = 0;
    for (int64_t i = 0; i < n; ++i) if (raw[static_cast<size_t>(i)].is_profile) ++n_prof;
    run.n_profile_centroided = n_prof;
    run.scan_num.resize(static_cast<size_t>(n));
    run.ms_level.resize(static_cast<size_t>(n));
    run.rt_min.resize(static_cast<size_t>(n));
    run.precursor_mz.resize(static_cast<size_t>(n));
    run.iso_target.resize(static_cast<size_t>(n));
    run.iso_lower.resize(static_cast<size_t>(n));
    run.iso_upper.resize(static_cast<size_t>(n));
    run.precursor_charge.resize(static_cast<size_t>(n));
    run.parent_spec_idx.assign(static_cast<size_t>(n), -1);

    for (int64_t i = 0; i < n; ++i) {
        const auto& r = raw[static_cast<size_t>(i)];
        size_t ui = static_cast<size_t>(i);
        run.scan_num[ui] = r.scan_num;
        run.ms_level[ui] = r.ms_level;
        run.rt_min[ui] = r.rt_min;
        run.precursor_mz[ui] = r.precursor_mz;
        run.iso_target[ui] = r.iso_target;
        run.iso_lower[ui] = (r.iso_target > 0.0 && r.iso_lower_off > 0.0) ? (r.iso_target - r.iso_lower_off) : 0.0;
        run.iso_upper[ui] = (r.iso_target > 0.0 && r.iso_upper_off > 0.0) ? (r.iso_target + r.iso_upper_off) : 0.0;
        run.precursor_charge[ui] = r.precursor_charge;
    }
    if (std::any_of(raw.begin(), raw.end(), [](const auto& r) { return std::isfinite(r.faims_cv); }))
        for (const auto& r : raw) run.faims_cv.push_back(r.faims_cv);
    // Resolve parent MS2 spectrum index for MS3 (SPS-MS3) scans before canonical reordering.
    bool any_ms3 = false;
    for (int64_t i = 0; i < n; ++i) {
        if (run.ms_level[static_cast<size_t>(i)] == 3 && !raw[static_cast<size_t>(i)].precursor_refs.empty()) {
            any_ms3 = true; break;
        }
    }
    if (any_ms3) {
        std::unordered_map<std::string, int32_t> id_to_idx;
        std::unordered_map<int32_t, int32_t> scan_to_idx;
        id_to_idx.reserve(static_cast<size_t>(n));
        scan_to_idx.reserve(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const auto& r = raw[static_cast<size_t>(i)];
            if (!r.id_str.empty()) id_to_idx.emplace(r.id_str, static_cast<int32_t>(i));
            scan_to_idx.emplace(r.scan_num, static_cast<int32_t>(i));
        }
        for (int64_t i = 0; i < n; ++i) {
            if (run.ms_level[static_cast<size_t>(i)] != 3) continue;
            int32_t resolved = -1;
            for (const auto& sref : raw[static_cast<size_t>(i)].precursor_refs) {
                int32_t cand = -1;
                auto it = id_to_idx.find(sref);
                if (it != id_to_idx.end()) {
                    cand = it->second;
                } else {
                    size_t sp2 = sref.find("scan=");
                    if (sp2 != std::string::npos) {
                        int32_t sn = detail::parse_int(std::string_view(sref).substr(sp2 + 5), -1);
                        auto it2 = scan_to_idx.find(sn);
                        if (it2 != scan_to_idx.end()) cand = it2->second;
                    }
                }
                if (cand >= 0 && run.ms_level[static_cast<size_t>(cand)] == 2) {
                    resolved = cand;
                }
            }
            run.parent_spec_idx[static_cast<size_t>(i)] = resolved;
        }
    }
    canonicalize_run_order(run);
    return run;
}

inline SpectraRun read_mgf(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open MGF file: " + path);
    SpectraRun run;
    run.offsets.push_back(0);
    std::string line;
    bool in_ions = false;
    bool has_pepmass = false;
    int32_t cur_scan = 0;
    float cur_rt = 0.0f;
    double cur_mz = 0.0;
    int32_t cur_z = 0;
    std::vector<std::pair<double, float>> peaks;
    size_t line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t first = 0;
        while (first < line.size() && (line[first] == ' ' || line[first] == '\t')) ++first;
        size_t last = line.size();
        while (last > first && (line[last - 1] == ' ' || line[last - 1] == '\t')) --last;
        if (first == last) continue;
        std::string_view sv(line.data() + first, last - first);
        if (sv[0] == '#') continue;
        if (sv == "BEGIN IONS") {
            if (in_ions) throw std::runtime_error("Nested BEGIN IONS in MGF at line " + std::to_string(line_no));
            in_ions = true;
            has_pepmass = false;
            ++cur_scan;
            cur_rt = 0.0f; cur_mz = 0.0; cur_z = 0;
            peaks.clear();
        } else if (sv == "END IONS") {
            if (!in_ions) throw std::runtime_error("Unexpected END IONS in MGF at line " + std::to_string(line_no));
            if (!has_pepmass) {
                throw std::runtime_error("MGF spectrum missing required PEPMASS= before END IONS at line " + std::to_string(line_no));
            }
            in_ions = false;
            std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
                return a.first < b.first || (a.first == b.first && a.second < b.second);
            });
            for (const auto& kv : peaks) {
                run.mz.push_back(kv.first);
                run.intensity.push_back(kv.second);
            }
            run.offsets.push_back(static_cast<int64_t>(run.mz.size()));
            run.scan_num.push_back(cur_scan);
            run.ms_level.push_back(2);
            run.rt_min.push_back(cur_rt);
            run.precursor_mz.push_back(cur_mz);
            run.iso_target.push_back(cur_mz);
            run.iso_lower.push_back(0.0);
            run.iso_upper.push_back(0.0);
            run.precursor_charge.push_back(cur_z);
            run.parent_spec_idx.push_back(-1);
            ++run.n_spectra;
        } else if (in_ions) {
            if (sv.rfind("PEPMASS=", 0) == 0) {
                const char* p = line.c_str() + first + 8;
                const char* lim = line.c_str() + last;
                while (p < lim && (*p == ' ' || *p == '\t')) ++p;
                if (detail::is_hex_prefix(p, lim)) {
                    throw std::runtime_error("Hex PEPMASS not allowed in MGF at line " + std::to_string(line_no));
                }
                char* end1 = nullptr;
                double mz_val = std::strtod(p, &end1);
                if (end1 == p || end1 > lim || !std::isfinite(mz_val) || mz_val <= 0.0) {
                    throw std::runtime_error("Invalid PEPMASS in MGF at line " + std::to_string(line_no));
                }
                if (end1 < lim) {
                    if (*end1 != ' ' && *end1 != '\t') {
                        throw std::runtime_error("Invalid PEPMASS in MGF at line " + std::to_string(line_no));
                    }
                    const char* p2 = end1;
                    while (p2 < lim && (*p2 == ' ' || *p2 == '\t')) ++p2;
                    if (p2 < lim) {
                        if (detail::is_hex_prefix(p2, lim)) {
                            throw std::runtime_error("Hex PEPMASS intensity not allowed in MGF at line " + std::to_string(line_no));
                        }
                        char* end2 = nullptr;
                        double pi_val = std::strtod(p2, &end2);
                        if (end2 == p2 || end2 > lim || !std::isfinite(pi_val) || pi_val < 0.0) {
                            throw std::runtime_error("Invalid PEPMASS intensity in MGF at line " + std::to_string(line_no));
                        }
                        if (end2 < lim && *end2 != ' ' && *end2 != '\t') {
                            throw std::runtime_error("Invalid PEPMASS trailing token in MGF at line " + std::to_string(line_no));
                        }
                    }
                }
                cur_mz = mz_val;
                has_pepmass = true;
            } else if (sv.rfind("RTINSECONDS=", 0) == 0) {
                cur_rt = static_cast<float>(detail::parse_double(sv.substr(12), 0.0) / 60.0);
            } else if (sv.rfind("CHARGE=", 0) == 0) {
                cur_z = detail::parse_int(sv.substr(7), 0);
            } else if (sv.rfind("SCANS=", 0) == 0) {
                cur_scan = detail::parse_int(sv.substr(6), cur_scan);
            } else {
                size_t eq = sv.find('=');
                bool is_kv = (eq != std::string_view::npos && eq > 0);
                for (size_t i = 0; i < eq && is_kv; ++i) {
                    if (std::isspace(static_cast<unsigned char>(sv[i]))) is_kv = false;
                }
                if (is_kv) {
                    continue; // Valid metadata line (TITLE=, SEQ=, COM=, RAWSCANS=, etc.)
                }
                const char* p = line.c_str() + first;
                const char* lim = line.c_str() + last;
                if (detail::is_hex_prefix(p, lim)) {
                    throw std::runtime_error("Hex peak m/z not allowed in MGF at line " + std::to_string(line_no));
                }
                char* end1 = nullptr;
                double m = std::strtod(p, &end1);
                if (end1 == p || end1 >= lim || !std::isfinite(m) || m <= 0.0 || (*end1 != ' ' && *end1 != '\t')) {
                    throw std::runtime_error("Invalid peak m/z in MGF at line " + std::to_string(line_no));
                }
                const char* p2 = end1;
                while (p2 < lim && (*p2 == ' ' || *p2 == '\t')) ++p2;
                if (detail::is_hex_prefix(p2, lim)) {
                    throw std::runtime_error("Hex peak intensity not allowed in MGF at line " + std::to_string(line_no));
                }
                char* end2 = nullptr;
                double inten = std::strtod(p2, &end2);
                if (end2 == p2 || end2 > lim || !std::isfinite(inten) || inten < 0.0) {
                    throw std::runtime_error("Invalid peak intensity in MGF at line " + std::to_string(line_no));
                }
                if (end2 < lim) {
                    if (*end2 != ' ' && *end2 != '\t') {
                        throw std::runtime_error("Invalid peak intensity in MGF at line " + std::to_string(line_no));
                    }
                    const char* p3 = end2;
                    while (p3 < lim && (*p3 == ' ' || *p3 == '\t')) ++p3;
                    if (p3 < lim) {
                        char* end3 = nullptr;
                        (void)std::strtol(p3, &end3, 10);
                        if (end3 == p3 || end3 > lim) {
                            throw std::runtime_error("Invalid trailing token on MGF peak line " + std::to_string(line_no));
                        }
                        if (end3 < lim && (*end3 == '+' || *end3 == '-')) ++end3;
                        if (end3 != lim) {
                            throw std::runtime_error("Invalid trailing token on MGF peak line " + std::to_string(line_no));
                        }
                    }
                }
                if (inten > static_cast<double>(std::numeric_limits<float>::max())) {
                    throw std::runtime_error("MGF peak intensity overflows float32 at line " + std::to_string(line_no));
                }
                if (inten > 0.0) {
                    const float fi = static_cast<float>(inten);
                    if (fi > 0.0f) peaks.emplace_back(m, fi);
                }
            }
        }
    }
    if (in_ions) throw std::runtime_error("Truncated MGF: missing END IONS");
    if (run.n_spectra == 0) throw std::runtime_error("MGF file contains zero spectra");
    canonicalize_run_order(run);
    return run;
}

// Exact binary serialization of `SpectraRun` for zero-reparse multi-run cohort streaming (`0.0`-ULP bit-identical).
// RAII buffer/handle lifetimes, pre-resize file-size bounds, and full structural invariant validation.
struct FileCloser { void operator()(FILE* f) const noexcept { if (f) std::fclose(f); } };

inline void save_spectra_run(const SpectraRun& r, const std::string& path) {
    std::vector<char> io_buf(4U << 20);
    std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "wb"));
    if (!fp) throw std::runtime_error("Cannot open SpectraRun spill file for write: " + path);
    std::setvbuf(fp.get(), io_buf.data(), _IOFBF, io_buf.size());
    auto wr_bytes = [&](const void* p, size_t nb) {
        if (nb > 0 && std::fwrite(p, 1, nb, fp.get()) != nb) {
            throw std::runtime_error("Short write on SpectraRun spill file: " + path);
        }
    };
    auto wr_vec = [&](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        const uint64_t len = static_cast<uint64_t>(v.size());
        wr_bytes(&len, sizeof(uint64_t));
        if (len > 0) wr_bytes(v.data(), static_cast<size_t>(len) * sizeof(T));
    };
    const uint64_t magic = 0x4355505352554E31ULL;
    wr_bytes(&magic, sizeof(uint64_t));
    wr_bytes(&r.n_spectra, sizeof(int64_t));
    wr_bytes(&r.mobility_peak, sizeof(double));
    wr_vec(r.offsets);
    wr_vec(r.mz);
    wr_vec(r.intensity);
    wr_vec(r.scan_num);
    wr_vec(r.ms_level);
    wr_vec(r.rt_min);
    wr_vec(r.precursor_mz);
    wr_vec(r.iso_target);
    wr_vec(r.iso_lower);
    wr_vec(r.iso_upper);
    wr_vec(r.precursor_charge);
    wr_vec(r.parent_spec_idx);
    wr_vec(r.faims_cv);
    wr_vec(r.mobility);
    wr_vec(r.mobility_lo);
    wr_vec(r.mobility_hi);
    if (std::fflush(fp.get()) != 0) throw std::runtime_error("Failed flushing SpectraRun spill file: " + path);
    FILE* raw = fp.release();
    if (std::fclose(raw) != 0) throw std::runtime_error("Failed closing SpectraRun spill file: " + path);
}

inline SpectraRun load_spectra_run(const std::string& path) {
    // io_buf declared BEFORE fp so fp closes before io_buf destructs on every return or exception!
    std::vector<char> io_buf(4U << 20);
    std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
    if (!fp) throw std::runtime_error("Cannot open SpectraRun spill file for read: " + path);
    std::setvbuf(fp.get(), io_buf.data(), _IOFBF, io_buf.size());
    if (std::fseek(fp.get(), 0, SEEK_END) != 0) throw std::runtime_error("Cannot seek SpectraRun spill file: " + path);
    const long long fsz_ll = static_cast<long long>(std::ftell(fp.get()));
    if (fsz_ll < 0) throw std::runtime_error("Cannot determine size of SpectraRun spill file: " + path);
    if (std::fseek(fp.get(), 0, SEEK_SET) != 0) throw std::runtime_error("Cannot rewind SpectraRun spill file: " + path);
    uint64_t rem = static_cast<uint64_t>(fsz_ll);

    auto rd_bytes = [&](void* p, size_t nb) {
        if (static_cast<uint64_t>(nb) > rem) throw std::runtime_error("Truncated SpectraRun spill file: " + path);
        if (nb > 0 && std::fread(p, 1, nb, fp.get()) != nb) {
            throw std::runtime_error("Truncated read on SpectraRun spill file: " + path);
        }
        rem -= static_cast<uint64_t>(nb);
    };
    auto rd_vec = [&](auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        uint64_t len = 0;
        rd_bytes(&len, sizeof(uint64_t));
        if (len > rem / sizeof(T)) throw std::runtime_error("Corrupt vector length in SpectraRun spill file: " + path);
        v.resize(static_cast<size_t>(len));
        if (len > 0) rd_bytes(v.data(), static_cast<size_t>(len) * sizeof(T));
    };

    uint64_t magic = 0;
    rd_bytes(&magic, sizeof(uint64_t));
    if (magic != 0x4355505352554E31ULL) throw std::runtime_error("Invalid magic on SpectraRun spill file: " + path);
    SpectraRun r;
    rd_bytes(&r.n_spectra, sizeof(int64_t));
    rd_bytes(&r.mobility_peak, sizeof(double));
    rd_vec(r.offsets);
    rd_vec(r.mz);
    rd_vec(r.intensity);
    rd_vec(r.scan_num);
    rd_vec(r.ms_level);
    rd_vec(r.rt_min);
    rd_vec(r.precursor_mz);
    rd_vec(r.iso_target);
    rd_vec(r.iso_lower);
    rd_vec(r.iso_upper);
    rd_vec(r.precursor_charge);
    rd_vec(r.parent_spec_idx);
    rd_vec(r.faims_cv);
    rd_vec(r.mobility);
    rd_vec(r.mobility_lo);
    rd_vec(r.mobility_hi);
    if (rem != 0) throw std::runtime_error("Trailing bytes in SpectraRun spill file: " + path);

    // Structural invariant validation (prevents OOB on any downstream C++ kernel):
    if (r.n_spectra < 0) throw std::runtime_error("Corrupt SpectraRun spill: negative n_spectra");
    const size_t ns = static_cast<size_t>(r.n_spectra);
    if (r.offsets.size() != ns + 1 || r.offsets[0] != 0)
        throw std::runtime_error("Corrupt SpectraRun spill: invalid offsets header");
    for (size_t i = 0; i < ns; ++i) {
        if (r.offsets[i] < 0 || r.offsets[i + 1] < r.offsets[i])
            throw std::runtime_error("Corrupt SpectraRun spill: non-monotonic offsets");
    }
    const size_t n_peaks = static_cast<size_t>(r.offsets[ns]);
    if (r.mz.size() != n_peaks || r.intensity.size() != n_peaks)
        throw std::runtime_error("Corrupt SpectraRun spill: peak array length mismatch");
    if (!r.mobility.empty() && r.mobility.size() != n_peaks)
        throw std::runtime_error("Corrupt SpectraRun spill: mobility peak length mismatch");
    auto chk_n = [&](size_t sz, const char* nm) {
        if (sz != ns) throw std::runtime_error(std::string("Corrupt SpectraRun spill: ") + nm + " length mismatch");
    };
    chk_n(r.scan_num.size(), "scan_num");
    chk_n(r.ms_level.size(), "ms_level");
    chk_n(r.rt_min.size(), "rt_min");
    chk_n(r.precursor_mz.size(), "precursor_mz");
    chk_n(r.iso_target.size(), "iso_target");
    chk_n(r.iso_lower.size(), "iso_lower");
    chk_n(r.iso_upper.size(), "iso_upper");
    chk_n(r.precursor_charge.size(), "precursor_charge");
    chk_n(r.parent_spec_idx.size(), "parent_spec_idx");
    if (!r.faims_cv.empty()) chk_n(r.faims_cv.size(), "faims_cv");
    if (!r.mobility_lo.empty()) chk_n(r.mobility_lo.size(), "mobility_lo");
    if (!r.mobility_hi.empty()) chk_n(r.mobility_hi.size(), "mobility_hi");
    return r;
}

} // namespace cupella
