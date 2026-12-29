#pragma once
// timsTOF frames. A frame lists points: mobility scan, time-of-flight bin, signal. An ion species leaves about one point in every scan of its mobility
// peak, so its points lie in a narrow box, ten to forty scans by a few bins. They are joined into centroids with a mass, a mobility and a signal.
#include "mzml_reader.hpp"
#include "unzstd.hpp"
#include <array>
#include <atomic>
#include <memory>

namespace cupella::tims {

struct Point {
    int32_t bin;
    int32_t scan;
    float signal;
};

// The mass scale of the instrument: flight time = c0 + b s + c2 s^2 + c3 s^3 with s = sqrt(m/z + c4) and b = sqrt(1e12 / c1).
struct MassScale {
    double timebase = 0.0, delay = 0.0, c0 = 0.0, c1 = 1.0, c2 = 0.0, c3 = 0.0, c4 = 0.0, dc1 = 0.0, dc2 = 0.0, t1 = 0.0, t2 = 0.0;

    struct Frame {
        double timebase, delay, c0, b, c2, c3, c4;
        double mz(double bin) const noexcept {
            const double t = timebase * bin + delay - c0;
            double s = t / b;
            for (int k = 0; k < 3; ++k) {
                const double denom = (3.0 * c3 * s + 2.0 * c2) * s + b;
                if (!(std::abs(denom) > 1e-12)) break;
                s -= (((c3 * s + c2) * s + b) * s - t) / denom;
            }
            return s * s - c4;
        }
    };
    Frame at(double temperature1, double temperature2) const {
        const double c = c1 * (1.0 + 1e-6 * (dc1 * (t1 - temperature1) + dc2 * (t2 - temperature2)));
        if (!std::isfinite(c) || !(c > 0.0)) throw std::runtime_error("bad timsTOF mass calibration");
        return {timebase, delay, c0, std::sqrt(1e12 / c), c2, c3, c4};
    }
};

// The words of a frame lie in four planes of bytes: the number of scans, twice the number of points of every scan but the last, and for every point the
// step from the bin before and the signal.
inline void decode(const std::vector<uint8_t>& bytes, int32_t scans, std::vector<Point>& out) {
    out.clear();
    if ((bytes.size() & 3U) != 0) throw std::runtime_error("bad timsTOF frame");
    const size_t n = bytes.size() / 4;
    if (n == 0 || scans <= 0) return;
    const uint8_t* b = bytes.data();
    const auto word = [&](size_t i) noexcept { return static_cast<uint32_t>(b[i]) | static_cast<uint32_t>(b[n + i]) << 8 | static_cast<uint32_t>(b[2 * n + i]) << 16 | static_cast<uint32_t>(b[3 * n + i]) << 24; };
    if (static_cast<int64_t>(word(0)) != scans || n < static_cast<size_t>(scans)) throw std::runtime_error("bad timsTOF frame");
    size_t at = static_cast<size_t>(scans);
    out.reserve((n - at) / 2);
    for (int32_t s = 0; s < scans; ++s) {
        const size_t count = s + 1 < scans ? word(static_cast<size_t>(s) + 1) / 2 : (n - at) / 2;
        if (at + 2 * count > n) throw std::runtime_error("bad timsTOF frame");
        int64_t bin = -1;
        for (size_t k = 0; k < count; ++k, at += 2) {
            bin += static_cast<int64_t>(word(at));
            if (bin < 0 || bin > std::numeric_limits<int32_t>::max()) throw std::runtime_error("bad timsTOF frame");
            out.push_back({static_cast<int32_t>(bin), s, static_cast<float>(word(at + 1))});
        }
    }
}

struct Frames {
    std::string path;
    std::vector<int64_t> offset;
    std::vector<int32_t> scans;

    class Reader {
        const Frames& f;
        std::ifstream in;
        int64_t file_size_ = 0;
        zstd::Decoder unpack;
        std::vector<uint8_t> packed, bytes;
    public:
        explicit Reader(const Frames& frames) : f(frames), in(frames.path, std::ios::binary) {
            if (!in) throw std::runtime_error("cannot read " + frames.path);
            in.seekg(0, std::ios::end);
            const auto end_pos = in.tellg();
            if (end_pos < 0) throw std::runtime_error("cannot stat " + frames.path);
            file_size_ = static_cast<int64_t>(end_pos);
            in.seekg(0, std::ios::beg);
        }
        void points(int64_t frame, std::vector<Point>& out) {
            if (frame < 0 || static_cast<size_t>(frame) >= f.offset.size() || static_cast<size_t>(frame) >= f.scans.size())
                throw std::out_of_range("timsTOF frame index out of range");
            const size_t u = static_cast<size_t>(frame);
            const int64_t off = f.offset[u];
            if (off < 0 || off + 8 > file_size_) throw std::runtime_error("bad timsTOF frame");
            uint32_t head[2];
            in.clear();
            in.seekg(off);
            in.read(reinterpret_cast<char*>(head), 8);
            if (!in || head[0] < 8 || static_cast<int64_t>(head[0]) > file_size_ - off) throw std::runtime_error("bad timsTOF frame");
            packed.resize(head[0] - 8);
            in.read(reinterpret_cast<char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
            if (!in) throw std::runtime_error("bad timsTOF frame");
            if (packed.empty()) { out.clear(); return; }
            unpack(packed.data(), packed.size(), bytes);
            decode(bytes, f.scans[u], out);
        }
    };
};

struct Spread {
    double scans, bins;                 // standard deviations of the points of one ion species around its centre
};

struct Centroid {
    double bin, scan;
    float signal;
    int32_t points;
};

// The detector measures integer time bins, scans and ion currents. Keep
// centroids in those coordinates until a spectrum is needed. A fractional
// coordinate is stored as an integer sum divided by the total current *only*
// if this recovers the very same double. Otherwise use a literal. No bits of
// m/z or mobility are truncated, and point counts never enter this choice.
struct PackedRun {
    struct Page {
        MassScale::Frame frame{};
        size_t count = 0;
        std::vector<uint32_t> words;
        // A block can be visited without decoding the words that precede it.
        // Use actual extrema, not an assumption of perfect mass ordering.
        static constexpr size_t stride = 256;
        struct Block { size_t offset; int64_t previous; double low, high; };
        std::vector<Block> blocks;
        static constexpr double kMaxBin = 1e14;
        void encode(const MassScale::Frame& calibration, const std::vector<Centroid>& ions,
                    int32_t least, size_t scans, std::vector<uint32_t>& buffer, bool survey) {
            frame = calibration;
            count = 0;
            blocks.clear();
            buffer.clear();
            int64_t last = 0;
            for (const auto& p : ions) {
                if (p.points < least) continue;
                if (survey) {
                    if (!(count % stride)) blocks.push_back({buffer.size(), last, std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()});
                    auto& b = blocks.back();
                    const double mz = std::isfinite(p.bin) ? frame.mz(p.bin) : std::numeric_limits<double>::quiet_NaN();
                    if (std::isfinite(mz)) { b.low = std::min(b.low, mz); b.high = std::max(b.high, mz); }
                }
                ++count;
                const bool bin_ok = std::isfinite(p.bin) && p.bin >= 0.0 && p.bin <= kMaxBin;
                const bool scan_ok = std::isfinite(p.scan) && p.scan >= 0.0 && p.scan <= kMaxBin;
                if (bin_ok && scan_ok && std::isfinite(p.signal) && p.signal > 0.f && p.signal < 32768.f && p.signal == std::floor(p.signal)) {
                    const int64_t bin = static_cast<int64_t>(p.bin);
                    const int64_t delta = bin - last;
                    if (delta >= 0) {
                        const auto n = static_cast<uint32_t>(p.signal);
                        if (n < 8192 && delta < 256 && p.scan < 1024. && p.scan == std::floor(p.scan) && p.bin == double(bin)) {
                            last = bin;
                            buffer.push_back((uint32_t(delta) << 23) | (uint32_t(p.scan) << 13) | n);
                            continue;
                        }
                        if (scans > 0 && p.scan < double(scans)) {
                            const auto bn = static_cast<int64_t>(std::llround(p.bin * double(n)));
                            const auto sn = static_cast<int64_t>(std::llround(p.scan * double(n)));
                            const int64_t r = bn - bin * static_cast<int64_t>(n);
                            if (r >= 0 && r < static_cast<int64_t>(n) && sn >= 0 && double(bn) / double(n) == p.bin && double(sn) / double(n) == p.scan) {
                                const uint64_t width = uint64_t(scans) * n;
                                if (width > 0 && uint64_t(sn) < width && uint64_t(sn) <= UINT32_MAX &&
                                    uint64_t(delta) <= (UINT32_MAX - uint64_t(sn)) / width) {
                                    last = bin;
                                    buffer.push_back(0x80000000U | (uint32_t(r) << 15) | n);
                                    buffer.push_back(uint32_t(uint64_t(delta) * width + uint64_t(sn)));
                                    continue;
                                }
                            }
                        }
                    }
                }
                if (bin_ok) last = static_cast<int64_t>(p.bin);
                const size_t i = buffer.size();
                buffer.resize(i + 6);
                buffer[i] = 0xc0000000U;
                std::memcpy(buffer.data() + i + 1, &p.bin, sizeof(double));
                std::memcpy(buffer.data() + i + 3, &p.scan, sizeof(double));
                std::memcpy(buffer.data() + i + 5, &p.signal, sizeof(float));
            }
            words.assign(buffer.begin(), buffer.end());
        }
        template <class F>
        void each(const std::vector<double>& scale, F emit, double low = -std::numeric_limits<double>::infinity(),
                  double high = std::numeric_limits<double>::infinity()) const {
            const bool ranged = !blocks.empty() && (std::isfinite(low) || std::isfinite(high));
            const uint32_t* p = words.data();
            int64_t last = 0;
            for (size_t i = 0; i < count; ++i) {
                if (ranged && i % stride == 0) {
                    while (i < count && (blocks[i / stride].high < low || blocks[i / stride].low > high)) i += stride;
                    if (i >= count) break;
                    const auto& b = blocks[i / stride];
                    p = words.data() + b.offset; last = b.previous;
                }
                const uint32_t code = *p++;
                double bin, scan;
                float signal;
                if (code < 0x80000000U) {
                    last += code >> 23;
                    bin = double(last); scan = double((code >> 13) & 1023U); signal = float(code & 8191U);
                } else if (code < 0xc0000000U) {
                    const uint32_t n = code & 32767U;
                    const uint64_t y = *p++, width = uint64_t(scale.size()) * n;
                    last += int64_t(y / width);
                    bin = double(last * n + ((code >> 15) & 32767U)) / n;
                    scan = double(y % width) / n;
                    signal = float(n);
                } else {
                    std::memcpy(&bin, p, sizeof(double));
                    std::memcpy(&scan, p + 2, sizeof(double));
                    std::memcpy(&signal, p + 4, sizeof(float));
                    p += 5;
                    if (std::isfinite(bin) && bin >= 0.0 && bin <= kMaxBin) last = static_cast<int64_t>(bin);
                }
                float u = 0.0f;
                if (scale.size() >= 2 && std::isfinite(scan)) {
                    const double cs = std::clamp(scan, 0.0, static_cast<double>(scale.size() - 2));
                    const size_t k = static_cast<size_t>(cs);
                    u = static_cast<float>(scale[k] + (scan - static_cast<double>(k)) * (scale[k + 1] - scale[k]));
                }
                emit(i, frame.mz(bin), signal, u);
            }
        }
    };

    SpectraRun layout;                 // metadata only; decoded arrays are separate SpectraRuns
    std::vector<double> mobility;
    std::vector<Page> pages;

    void finish(SpectraRun& run) {
        const auto hash = [&](int64_t s) {
            uint64_t h = 14695981039346656037ULL;
            pages[size_t(s)].each(mobility, [&](size_t, double m, float signal, float) {
                uint64_t a; uint32_t b;
                std::memcpy(&a, &m, sizeof(a)); std::memcpy(&b, &signal, sizeof(b));
                h ^= a; h *= 1099511628211ULL; h ^= b; h *= 1099511628211ULL;
            });
            return h;
        };
        const auto perm = canonical_spectra(run, hash);
        if (!perm.empty()) {
            std::vector<Page> ordered(pages.size());
            for (size_t i = 0; i < perm.size(); ++i) ordered[i] = std::move(pages[size_t(perm[i])]);
            pages.swap(ordered);
        }
        layout = std::move(run);
    }

    // Preserve physical spectrum indices. Missing spectra are represented by
    // zero-length spans; the selected spectra have their complete peak arrays.
    SpectraRun open(const int32_t* scans, int64_t n, [[maybe_unused]] int nt) const {
        SpectraRun out = layout;
        auto& offset = out.offsets;
        std::fill(offset.begin(), offset.end(), int64_t(0));
        std::vector<int32_t> need;
        need.reserve(size_t(n));
        for (int64_t i = 0; i < n; ++i) {
            if (scans[i] < 0 || size_t(scans[i]) >= pages.size()) throw std::out_of_range("spectrum index out of range");
            const size_t s = size_t(scans[i]);
            if (!offset[s+1] && pages[s].count) {
                need.push_back(scans[i]); offset[s+1] = int64_t(pages[s].count);
            }
        }
        for (size_t i = 1; i < offset.size(); ++i) offset[i] += offset[i-1];
        const size_t count = offset.empty() ? 0 : size_t(offset.back());
        out.mz.resize(count); out.intensity.resize(count); out.mobility.resize(count);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(std::max(nt, 1))
#endif
        for (int64_t i = 0; i < int64_t(need.size()); ++i) {
            const size_t s = size_t(need[size_t(i)]), first = size_t(offset[s]);
            pages[s].each(mobility, [&](size_t j, double m, float y, float u) {
                out.mz[first+j] = m; out.intensity[first+j] = y; out.mobility[first+j] = u;
            });
        }
        return out;
    }
};

class Centroids {
    Spread spread;
    int reach_scans, reach_bins, climb_scans, climb_bins;
    std::vector<float> by_scan, by_bin;
    std::vector<Point> p, other;
    std::vector<int32_t> column, up;    // first point of every occupied bin; the denser neighbour of every point
    std::vector<float> density;
    std::vector<double> sum_bin, sum_scan, sum;
    std::vector<int32_t> count;

    void sort() {                       // by bin, then scan; the points come by scan
        uint32_t max_bin = 0;
        for (const Point& q : p) {
            if (q.bin < 0) throw std::runtime_error("bad timsTOF frame");
            max_bin = std::max(max_bin, static_cast<uint32_t>(q.bin));
        }
        other.resize(p.size());
        for (int shift = 0; shift == 0 || (shift < 32 && (max_bin >> shift) > 0); shift += 10) {
            std::array<uint32_t, 1025> start{};
            for (const Point& q : p) ++start[(static_cast<uint32_t>(q.bin) >> shift & 1023u) + 1];
            for (size_t k = 1; k < start.size(); ++k) start[k] += start[k - 1];
            for (const Point& q : p) other[start[static_cast<uint32_t>(q.bin) >> shift & 1023u]++] = q;
            p.swap(other);
        }
    }
    // f(i, j, distance in bins, distance in scans) for every pair of points within reach, once.
    template <typename F>
    void pairs(int bins, int scans, F&& f) const {
        const size_t columns = column.size() - 1;
        for (size_t a = 0; a < columns; ++a) {
            const int32_t a0 = column[a], a1 = column[a + 1], bin = p[static_cast<size_t>(a0)].bin;
            for (size_t c = a; c < columns; ++c) {
                const int32_t c0 = column[c], c1 = column[c + 1], apart = p[static_cast<size_t>(c0)].bin - bin;
                if (apart > bins) break;
                int32_t first = c0;
                for (int32_t i = a0; i < a1; ++i) {
                    const int32_t scan = p[static_cast<size_t>(i)].scan;
                    while (first < c1 && p[static_cast<size_t>(first)].scan < scan - scans) ++first;
                    for (int32_t j = apart == 0 ? i + 1 : first; j < c1 && p[static_cast<size_t>(j)].scan <= scan + scans; ++j)
                        f(i, j, apart, std::abs(p[static_cast<size_t>(j)].scan - scan));
                }
            }
        }
    }
    void columns() {
        column.clear();
        for (size_t i = 0; i < p.size(); ++i) if (i == 0 || p[i].bin != p[i - 1].bin) column.push_back(static_cast<int32_t>(i));
        column.push_back(static_cast<int32_t>(p.size()));
    }
public:
    explicit Centroids(const Spread& s, double climb = 2.0) : spread(s) {
        reach_scans = std::max(1, static_cast<int>(std::ceil(3.0 * s.scans)));
        reach_bins = std::max(1, static_cast<int>(std::ceil(3.0 * s.bins)));
        climb_scans = std::max(1, static_cast<int>(std::lround(climb * s.scans)));
        climb_bins = std::max(1, static_cast<int>(std::lround(climb * s.bins)));
        for (int k = 0; k <= reach_scans; ++k) by_scan.push_back(static_cast<float>(std::exp(-0.5 * (k / s.scans) * (k / s.scans))));
        for (int k = 0; k <= reach_bins; ++k) by_bin.push_back(static_cast<float>(std::exp(-0.5 * (k / s.bins) * (k / s.bins))));
    }
    // How often two points lie so many bins and scans apart: [bins + 1][scans + 1].
    void separations(const std::vector<Point>& points, int bins, int scans, std::vector<double>& histogram) {
        p = points;
        if (p.empty()) return;
        sort();
        columns();
        pairs(bins, scans, [&](int32_t, int32_t, int db, int ds) { histogram[static_cast<size_t>(db * (scans + 1) + ds)] += 1.0; });
    }
    // Every point climbs to its densest neighbour until no neighbour is denser; those that meet are one centroid.
    void operator()(std::vector<Point>& points, std::vector<Centroid>& out) {
        out.clear();
        p.swap(points);
        const size_t n = p.size();
        if (n == 0) return;
        sort();
        columns();
        density.resize(n);
        for (size_t i = 0; i < n; ++i) density[i] = p[i].signal;
        pairs(reach_bins, reach_scans, [&](int32_t i, int32_t j, int db, int ds) {
            const float w = by_bin[static_cast<size_t>(db)] * by_scan[static_cast<size_t>(ds)];
            density[static_cast<size_t>(i)] += w * p[static_cast<size_t>(j)].signal;
            density[static_cast<size_t>(j)] += w * p[static_cast<size_t>(i)].signal;
        });
        up.resize(n);
        for (size_t i = 0; i < n; ++i) up[i] = static_cast<int32_t>(i);
        const auto denser = [&](int32_t a, int32_t b) noexcept {
            const float x = density[static_cast<size_t>(a)], y = density[static_cast<size_t>(b)];
            return x > y || (x == y && a < b);
        };
        pairs(climb_bins, climb_scans, [&](int32_t i, int32_t j, int, int) {
            if (denser(j, up[static_cast<size_t>(i)])) up[static_cast<size_t>(i)] = j;
            if (denser(i, up[static_cast<size_t>(j)])) up[static_cast<size_t>(j)] = i;
        });
        sum_bin.assign(n, 0.0); sum_scan.assign(n, 0.0); sum.assign(n, 0.0); count.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            int32_t top = static_cast<int32_t>(i);
            while (up[static_cast<size_t>(top)] != top) top = up[static_cast<size_t>(top)];
            for (int32_t k = static_cast<int32_t>(i); up[static_cast<size_t>(k)] != top;) { const int32_t next = up[static_cast<size_t>(k)]; up[static_cast<size_t>(k)] = top; k = next; }
            const size_t t = static_cast<size_t>(top);
            const double w = p[i].signal;
            sum[t] += w; sum_bin[t] += w * p[i].bin; sum_scan[t] += w * p[i].scan; ++count[t];
        }
        for (size_t i = 0; i < n; ++i)
            if (count[i] > 0 && sum[i] > 0.0) out.push_back({sum_bin[i] / sum[i], sum_scan[i] / sum[i], static_cast<float>(sum[i]), count[i]});
        std::sort(out.begin(), out.end(), [](const Centroid& a, const Centroid& b) { return a.bin < b.bin || (a.bin == b.bin && a.scan < b.scan); });
    }
};

// A piece of a spectrum: the scans [from, to) of a frame.
struct Pieces {
    std::vector<int32_t> frame, spectrum, from, to;
};

struct Spectra {                        // one entry per spectrum, in the order that a run has (canonicalize_run_order)
    std::vector<uint8_t> level;
    std::vector<float> minute;
    std::vector<double> precursor, lower, upper;
    std::vector<int32_t> charge;
};

// Decode a bounded block of frames at once. The block size affects staging only.
inline SpectraRun read(const Frames& frames, const std::vector<double>& temperature1, const std::vector<double>& temperature2, const MassScale& scale, const std::vector<double>& mobility,
                       const Pieces& pieces, const Spectra& spectra, const Spread& spread, const std::array<int32_t, 2>& least_points, int64_t n_points, int n_threads, PackedRun* packed = nullptr) {
    constexpr size_t kPieces = 1024;
    const size_t n = spectra.level.size();
    const size_t n_frames = frames.offset.size();
    if (mobility.size() < 2) throw std::invalid_argument("a mobility scale has two scans or more");
    if (frames.scans.size() != n_frames || temperature1.size() != n_frames || temperature2.size() != n_frames)
        throw std::invalid_argument("read_tims: frame metadata length mismatch");
    if (pieces.spectrum.size() != pieces.frame.size() || pieces.from.size() != pieces.frame.size() || pieces.to.size() != pieces.frame.size())
        throw std::invalid_argument("read_tims: piece metadata length mismatch");
    if (spectra.minute.size() != n || spectra.precursor.size() != n || spectra.lower.size() != n || spectra.upper.size() != n || spectra.charge.size() != n)
        throw std::invalid_argument("read_tims: spectrum metadata length mismatch");
    std::vector<std::vector<int32_t>> of_spectrum(n);
    for (size_t k = 0; k < pieces.frame.size(); ++k) {
        if (pieces.frame[k] < 0 || static_cast<size_t>(pieces.frame[k]) >= n_frames)
            throw std::out_of_range("read_tims: piece frame index out of range");
        if (pieces.spectrum[k] < 0 || static_cast<size_t>(pieces.spectrum[k]) >= n)
            throw std::out_of_range("read_tims: piece spectrum index out of range");
        of_spectrum[static_cast<size_t>(pieces.spectrum[k])].push_back(static_cast<int32_t>(k));
    }
    const auto mobility_at = [&](double scan) noexcept {        // between the scans around it
        const size_t k = std::min(static_cast<size_t>(std::max(0.0, scan)), mobility.size() - 2);
        return static_cast<float>(mobility[k] + (scan - static_cast<double>(k)) * (mobility[k + 1] - mobility[k]));
    };
    // Bound scratch by the number of readers, not by the number of spectra
    // in a batch. A survey can be hundreds of times larger than the pieces
    // around it and can fall at a different position in every batch.
    struct Worker {
        Frames::Reader reader;
        Centroids centroid;
        std::vector<Point> frame, points;
        std::vector<Centroid> found;
        std::vector<double> mz;
        std::vector<float> signal, mobility;
        std::vector<uint32_t> encoded;
        Worker(const Frames& f, const Spread& s) : reader(f), centroid(s) {}
    };
    struct Span { const Worker* worker = nullptr; size_t lo = 0, hi = 0; };
    struct Piece { int32_t frame, piece; };
    std::vector<Piece> wanted;
    std::vector<size_t> starts, place(pieces.frame.size());
    std::vector<std::vector<Point>> kept;   // only spectra spanning more than one piece
    SpectraRun run;
    run.offsets.assign(1, 0);
    if (packed) { packed->mobility = mobility; packed->pages.resize(n); }
    else {
        run.mz.reserve(static_cast<size_t>(n_points)); run.intensity.reserve(static_cast<size_t>(n_points)); run.mobility.reserve(static_cast<size_t>(n_points));
    }
    std::string error;
    std::atomic<bool> failed{false};
#ifdef _OPENMP
    const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#else
    (void)n_threads;
    constexpr int nt = 1;
#endif
    std::vector<std::unique_ptr<Worker>> workers;
    for (int i = 0; i < nt; ++i) workers.push_back(std::make_unique<Worker>(frames, spread));
    for (size_t begin = 0, end = 0; begin < n; begin = end) {
        wanted.clear();
        for (; end < n && wanted.size() < kPieces; ++end) for (const int32_t k : of_spectrum[end]) wanted.push_back({pieces.frame[static_cast<size_t>(k)], k});
        std::sort(wanted.begin(), wanted.end(), [](const Piece& a, const Piece& b) { return a.frame < b.frame || (a.frame == b.frame && a.piece < b.piece); });
        starts.clear();
        for (size_t i = 0; i < wanted.size(); ++i) {
            place[static_cast<size_t>(wanted[i].piece)] = i;
            if (i == 0 || wanted[i].frame != wanted[i - 1].frame) starts.push_back(i);
        }
        starts.push_back(wanted.size());
        kept.resize(std::max(kept.size(), wanted.size()));
        std::vector<Span> peaks(end - begin);
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
#endif
        {
#ifdef _OPENMP
            Worker& w = *workers[static_cast<size_t>(omp_get_thread_num())];
#else
            Worker& w = *workers[0];
#endif
            w.mz.clear(); w.signal.clear(); w.mobility.clear();
            const auto guarded = [&](auto&& work) {
                if (failed) return;
                try { work(); } catch (const std::exception& e) {
#ifdef _OPENMP
                    #pragma omp critical
#endif
                    { error = e.what(); failed = true; }
                }
            };
            const auto emit = [&](size_t s, size_t first) {
                w.centroid(w.points, w.found);
                const auto at = scale.at(temperature1[first], temperature2[first]);
                const int32_t least = least_points[spectra.level[s] == 1 ? 0 : 1];
                if (packed) {
                    packed->pages[s].encode(at, w.found, least, mobility.size(), w.encoded, spectra.level[s] == 1);
                    return;
                }
                const size_t lo = w.mz.size();
                for (const auto& c : w.found) if (c.points >= least) {
                    w.mz.push_back(at.mz(c.bin)); w.signal.push_back(c.signal); w.mobility.push_back(mobility_at(c.scan));
                }
                peaks[s - begin] = {&w, lo, w.mz.size()};
            };
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t f = 0; f < static_cast<int64_t>(starts.size()) - 1; ++f) guarded([&] {
                const size_t first = starts[static_cast<size_t>(f)], last = starts[static_cast<size_t>(f) + 1];
                w.reader.points(wanted[first].frame, w.frame);
                for (size_t i = first; i < last; ++i) {
                    const size_t k = static_cast<size_t>(wanted[i].piece);
                    const size_t s = static_cast<size_t>(pieces.spectrum[k]);
                    const auto by_scan = [](const Point& q, int32_t scan) { return q.scan < scan; };
                    const auto a = std::lower_bound(w.frame.begin(), w.frame.end(), pieces.from[k], by_scan);
                    const auto b = std::lower_bound(a, w.frame.end(), pieces.to[k], by_scan);
                    if (of_spectrum[s].size() == 1) {
                        w.points.assign(a, b);
                        emit(s, static_cast<size_t>(wanted[i].frame));
                    } else kept[i].assign(a, b);
                }
            });
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t s = static_cast<int64_t>(begin); s < static_cast<int64_t>(end); ++s) guarded([&] {
                const auto& own = of_spectrum[static_cast<size_t>(s)];
                if (own.size() <= 1) return;
                w.points.clear();
                for (const int32_t k : own) {
                    const auto& more = kept[place[static_cast<size_t>(k)]];
                    w.points.insert(w.points.end(), more.begin(), more.end());
                }
                std::stable_sort(w.points.begin(), w.points.end(), [](const Point& x, const Point& y) { return x.scan < y.scan; });
                emit(static_cast<size_t>(s), static_cast<size_t>(pieces.frame[static_cast<size_t>(own.front())]));
            });
        }
        if (failed) throw std::runtime_error(error);
        // Gather in canonical spectrum order, independent of OpenMP schedule.
        if (packed) {
            for (size_t s = begin; s < end; ++s) run.offsets.push_back(run.offsets.back() + int64_t(packed->pages[s].count));
            continue;
        }
        for (const auto& p : peaks) {
            if (p.hi > p.lo) {
                const Worker& w = *p.worker;
                run.mz.insert(run.mz.end(), w.mz.begin() + p.lo, w.mz.begin() + p.hi);
                run.intensity.insert(run.intensity.end(), w.signal.begin() + p.lo, w.signal.begin() + p.hi);
                run.mobility.insert(run.mobility.end(), w.mobility.begin() + p.lo, w.mobility.begin() + p.hi);
            }
            run.offsets.push_back(static_cast<int64_t>(run.mz.size()));
        }
    }
    run.mobility_peak = spread.scans * std::abs(mobility.back() - mobility.front()) / static_cast<double>(mobility.size() - 1);
    run.n_spectra = static_cast<int64_t>(n);
    run.ms_level = spectra.level; run.rt_min = spectra.minute; run.precursor_mz = spectra.precursor; run.iso_lower = spectra.lower; run.iso_upper = spectra.upper; run.precursor_charge = spectra.charge;
    run.iso_target.resize(n); run.scan_num.resize(n); run.parent_spec_idx.assign(n, -1);
    run.mobility_lo.resize(n); run.mobility_hi.resize(n);
    for (size_t s = 0; s < n; ++s) {
        if (of_spectrum[s].empty()) {
            run.mobility_lo[s] = static_cast<float>(std::min(mobility.front(), mobility.back()));
            run.mobility_hi[s] = static_cast<float>(std::max(mobility.front(), mobility.back()));
            continue;
        }
        const size_t k = static_cast<size_t>(of_spectrum[s].front()), last = mobility.size() - 1;
        const double a = mobility[std::min(static_cast<size_t>(std::max(0, pieces.from[k])), last)], b = mobility[std::min(static_cast<size_t>(std::max(0, pieces.to[k])), last)];
        run.mobility_lo[s] = static_cast<float>(std::min(a, b)); run.mobility_hi[s] = static_cast<float>(std::max(a, b));
    }
    for (size_t s = 0; s < n; ++s) { run.iso_target[s] = 0.5 * (spectra.lower[s] + spectra.upper[s]); run.scan_num[s] = static_cast<int32_t>(s) + 1; }
    if (packed) packed->finish(run); else canonicalize_run_order(run);
    return run;
}

// The run cut into slices of mobility `width` wide, half overlapping: slice k holds the mobilities (k - 1, k + 1) width / 2. As at different
// FAIMS voltages, survey and fragment spectra of one slice belong together, so slice k passes for a voltage. Without `cut_fragments`, a fragment
// spectrum stays whole and goes to the slice around the middle of its mobilities.
inline SpectraRun slices(const SpectraRun& run, double width, bool cut_fragments, int n_threads) {
    if (run.mobility.size() != run.mz.size() || run.mobility_lo.size() != static_cast<size_t>(run.n_spectra) || !(width > 0.0)) throw std::invalid_argument("mobility slices need a run with mobilities");
    const double step = 0.5 * width;
    struct Slice { int32_t spectrum; int32_t k; };
    std::vector<Slice> all;
    std::vector<int64_t> first(static_cast<size_t>(run.n_spectra) + 1, 0);
    std::vector<int32_t> lowest(static_cast<size_t>(run.n_spectra), 0);
    for (int64_t s = 0; s < run.n_spectra; ++s) {
        const size_t u = static_cast<size_t>(s);
        const double lo = run.mobility_lo[u], hi = run.mobility_hi[u];
        if (run.ms_level[u] == 1 || cut_fragments) {
            lowest[u] = static_cast<int32_t>(std::floor(lo / step));
            for (int32_t k = lowest[u]; k <= static_cast<int32_t>(std::floor(hi / step)) + 1; ++k) all.push_back({static_cast<int32_t>(s), k});
        } else {
            lowest[u] = static_cast<int32_t>(std::lround(0.5 * (lo + hi) / step));
            all.push_back({static_cast<int32_t>(s), lowest[u]});
        }
        first[u + 1] = static_cast<int64_t>(all.size());
    }
    const size_t n = all.size();
    SpectraRun out;
    out.n_spectra = static_cast<int64_t>(n);
    out.offsets.assign(n + 1, 0);
    const auto whole = [&](size_t s) noexcept { return run.ms_level[s] != 1 && !cut_fragments; };
#ifdef _OPENMP
    const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
#else
    (void)n_threads;
#endif
    for (int64_t s = 0; s < run.n_spectra; ++s) {
        const size_t u = static_cast<size_t>(s);
        const int64_t last = first[u + 1] - first[u] - 1;
        for (int64_t p = run.offsets[u]; p < run.offsets[u + 1]; ++p) {
            if (whole(u)) { ++out.offsets[static_cast<size_t>(first[u]) + 1]; continue; }
            const int64_t k = std::clamp<int64_t>(static_cast<int64_t>(std::floor(static_cast<double>(run.mobility[static_cast<size_t>(p)]) / step)) - lowest[u], 0, last - 1);
            ++out.offsets[static_cast<size_t>(first[u] + k) + 1];
            ++out.offsets[static_cast<size_t>(first[u] + k) + 2];
        }
    }
    for (size_t i = 0; i < n; ++i) out.offsets[i + 1] += out.offsets[i];
    const size_t total = static_cast<size_t>(out.offsets[n]);
    out.mz.resize(total); out.intensity.resize(total); out.mobility.resize(total);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
#endif
    for (int64_t s = 0; s < run.n_spectra; ++s) {
        const size_t u = static_cast<size_t>(s);
        const int64_t last = first[u + 1] - first[u] - 1;
        std::vector<int64_t> next(out.offsets.begin() + first[u], out.offsets.begin() + first[u + 1]);
        const auto put = [&](int64_t k, size_t p) {
            const size_t at = static_cast<size_t>(next[static_cast<size_t>(k)]++);
            out.mz[at] = run.mz[p]; out.intensity[at] = run.intensity[p]; out.mobility[at] = run.mobility[p];
        };
        for (int64_t p = run.offsets[u]; p < run.offsets[u + 1]; ++p) {
            if (whole(u)) { put(0, static_cast<size_t>(p)); continue; }
            const int64_t k = std::clamp<int64_t>(static_cast<int64_t>(std::floor(static_cast<double>(run.mobility[static_cast<size_t>(p)]) / step)) - lowest[u], 0, last - 1);
            put(k, static_cast<size_t>(p)); put(k + 1, static_cast<size_t>(p));
        }
    }
    for (const Slice& x : all) {
        const size_t u = static_cast<size_t>(x.spectrum);
        out.scan_num.push_back(x.spectrum); out.ms_level.push_back(run.ms_level[u]); out.rt_min.push_back(run.rt_min[u]);
        out.precursor_mz.push_back(run.precursor_mz[u]); out.iso_target.push_back(run.iso_target[u]); out.iso_lower.push_back(run.iso_lower[u]); out.iso_upper.push_back(run.iso_upper[u]);
        out.precursor_charge.push_back(run.precursor_charge[u]); out.parent_spec_idx.push_back(-1);
        out.faims_cv.push_back(static_cast<float>(x.k * step));
        out.mobility_lo.push_back(whole(u) ? run.mobility_lo[u] : static_cast<float>((x.k - 1) * step)); out.mobility_hi.push_back(whole(u) ? run.mobility_hi[u] : static_cast<float>((x.k + 1) * step));
    }
    out.mobility_peak = run.mobility_peak;
    return out;
}

// Mobility of the strongest peak within the tolerance of each given m/z in the survey scan before each given spectrum; NaN without such a peak.
inline std::vector<float> survey_mobility(const SpectraRun& run, const std::vector<int32_t>& survey, const int32_t* spectrum, const double* mz, size_t n, double tol_ppm) {
    std::vector<float> out(n, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = 0; i < n; ++i) {
        const int32_t v = survey[static_cast<size_t>(spectrum[i])];
        if (v < 0) continue;
        const double *first = run.mz.data() + run.offsets[static_cast<size_t>(v)], *last = run.mz.data() + run.offsets[static_cast<size_t>(v) + 1];
        const double half = mz[i] * tol_ppm * 1e-6;
        float best = 0.0f;
        for (const double* q = std::lower_bound(first, last, mz[i] - half); q != last && *q <= mz[i] + half; ++q) {
            const size_t p = static_cast<size_t>(q - run.mz.data());
            if (run.intensity[p] > best) { best = run.intensity[p]; out[i] = run.mobility[p]; }
        }
    }
    return out;
}

} // namespace cupella::tims
