// fix_my_unmix_kernel.cpp
// -----------------------
// Batched anchored spillover slopes for Fix My Unmix (AutoSpectral tab,
// Spectral Correction page), built as a cffi extension by
// build_fix_my_unmix_kernel.py. It is the compiled form of anchored_slopes()
// in controller_components/fix_my_unmix.py and gives the same numbers.
//
// One source abundance is shared by m targets. For each target:
//   - the source-negative bulk events that are negative for the target, once
//     the current slope is removed, give the anchor: their median source and
//     target values;
//   - a Huber line through the anchor is fitted to the clearly positive
//     source events that are negative for the target (upper boundary), and
//     after the first pass also above the target's lower boundary (band);
//   - negativity is re-decided with the new slope up to max_mask_passes
//     times, stopping once the slope moves by less than mask_tolerance of
//     itself or leaves max_coefficient.
// The caller selects and subsamples the positive and bulk events, so the
// kernel draws no random numbers. Targets are independent; worker threads
// (std::thread, no OpenMP) take them one at a time from a shared counter.
//
// Layout: the per-target arrays are target-major (m x n, C order).
//
// fmu_envelope_source() is envelope_slopes() for one source, reading the
// target channels in place (fluorophores x events arrays) through lists of
// events instead of copies: the anchored slopes above, then per target the
// share of the brightest third of the source's events that stays negative
// (coverage), and per quantile bin of the source-positive events the number
// of target-negative events, the median of all events and the envelope
// quantiles of the negative ones. Quantiles follow numpy's (np.quantile's
// linear method and _masked_quantile()), and products are rounded before the
// subtraction that uses them, as numpy does, so the numbers are numpy's. The
// caller selects and subsamples the events. Targets run on worker threads.
//
// fmu_pair_checks() is phase one's proportion check and hypernegative weight
// for every candidate coefficient, and fmu_glasso_targets() the joint lasso
// (glasso_matrix()) for every target; each is described where it is defined.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

// Median of src[0..n) through a reused scratch buffer (numpy's convention for even n).
static double median_into(std::vector<double>& scratch, const double* src, int n) {
    std::copy(src, src + n, scratch.begin());
    std::size_t half = static_cast<std::size_t>(n) / 2;
    std::nth_element(scratch.begin(), scratch.begin() + half, scratch.begin() + n);
    if (n % 2 == 1) return scratch[half];
    double upper = scratch[half];
    double lower = *std::max_element(scratch.begin(), scratch.begin() + half);
    return (lower + upper) / 2.0;
}

static double robust_scale(const std::vector<double>& r, int n, std::vector<double>& absdev,
                           std::vector<double>& scratch) {
    const double meps = std::numeric_limits<double>::epsilon();
    double med = median_into(scratch, r.data(), n);
    for (int i = 0; i < n; ++i) absdev[i] = std::fabs(r[i] - med);
    return std::max(median_into(scratch, absdev.data(), n) / 0.6745, meps);
}

// Huber IRLS slope of a line through the origin; returns false (slope 0, se
// NaN) when it does not converge.
static bool huber_origin(const double* xs, const double* ys, int n, double start, double k, int max_iter,
                         double tol, double& slope, double& se, std::vector<double>& r,
                         std::vector<double>& absdev, std::vector<double>& scratch) {
    const double meps = std::numeric_limits<double>::epsilon();
    double b = start;
    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < n; ++i) r[i] = ys[i] - b * xs[i];
        double scale = robust_scale(r, n, absdev, scratch);
        double sxx = 0.0, sxy = 0.0;
        for (int i = 0; i < n; ++i) {
            double w = std::min(1.0, k / std::max(std::fabs(r[i] / scale), meps));
            sxx += w * xs[i] * xs[i];
            sxy += w * xs[i] * ys[i];
        }
        if (!(sxx > 0.0)) break;
        double b_new = sxy / sxx;
        bool settled = std::fabs(b_new - b) < tol * std::max(std::fabs(b_new), 1.0);
        b = b_new;
        if (settled) {
            for (int i = 0; i < n; ++i) r[i] = ys[i] - b * xs[i];
            double s2 = robust_scale(r, n, absdev, scratch);
            double wxx = 0.0;
            for (int i = 0; i < n; ++i) {
                double w = std::min(1.0, k / std::max(std::fabs(r[i] / s2), meps));
                wxx += w * xs[i] * xs[i];
            }
            slope = b;
            se = s2 / std::sqrt(std::max(wxx, meps));
            return true;
        }
    }
    slope = 0.0;
    se = std::numeric_limits<double>::quiet_NaN();
    return false;
}

namespace {

struct Batch {
    const double* xb; const double* Yb; const double* Tb; const double* Lb; int nb;
    const double* xk; const double* Yk; const double* Tk; int nk;
    const double* start; int m;
    double max_coefficient; int max_mask_passes; double mask_tolerance; int min_count; int band;
    double k; int max_iter; double tol;
    double* slope_out; int* n_out; double* se_out;
};

void run_targets(const Batch& b, std::atomic<int>& next) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    int cap = std::max(b.nb, b.nk);
    std::vector<double> xs(cap), ys(cap), r(cap), absdev(cap), scratch(cap);
    for (int j = next.fetch_add(1); j < b.m; j = next.fetch_add(1)) {
        const double* yb = b.Yb + static_cast<std::size_t>(j) * b.nb;
        const double* tb = b.Tb + static_cast<std::size_t>(j) * b.nb;
        const double* lb = b.Lb ? b.Lb + static_cast<std::size_t>(j) * b.nb : nullptr;
        const double* yk = b.Yk + static_cast<std::size_t>(j) * b.nk;
        const double* tk = b.Tk + static_cast<std::size_t>(j) * b.nk;
        double slope_curr = b.start[j];
        if (!std::isfinite(slope_curr) || std::fabs(slope_curr) > b.max_coefficient) slope_curr = 0.0;
        double slope_res = nan, se_res = nan;
        int n_res = 0;
        for (int pass = 0; pass <= b.max_mask_passes; ++pass) {
            int nkn = 0;
            for (int i = 0; i < b.nk; ++i) {
                if (yk[i] - slope_curr * b.xk[i] < tk[i]) { xs[nkn] = b.xk[i]; ys[nkn] = yk[i]; ++nkn; }
            }
            int nbn = 0;
            for (int i = 0; i < b.nb; ++i) {
                double resid = yb[i] - slope_curr * b.xb[i];
                bool keep = resid < tb[i];
                if (keep && b.band && lb && pass > 0) keep = resid > lb[i];
                if (keep) ++nbn;
            }
            if (nkn < b.min_count || nbn < b.min_count) break;
            double x0 = median_into(scratch, xs.data(), nkn);
            double y0 = median_into(scratch, ys.data(), nkn);
            int t = 0;
            for (int i = 0; i < b.nb; ++i) {
                double resid = yb[i] - slope_curr * b.xb[i];
                bool keep = resid < tb[i];
                if (keep && b.band && lb && pass > 0) keep = resid > lb[i];
                if (keep) { xs[t] = b.xb[i] - x0; ys[t] = yb[i] - y0; ++t; }
            }
            double slope_next = 0.0, se = nan;
            huber_origin(xs.data(), ys.data(), t, slope_curr, b.k, b.max_iter, b.tol, slope_next, se, r, absdev,
                         scratch);
            n_res = t;
            slope_res = slope_next;
            se_res = se;
            bool valid = std::fabs(slope_next) <= b.max_coefficient;
            bool settled = std::fabs(slope_next - slope_curr) <= b.mask_tolerance * std::fabs(slope_next);
            slope_curr = slope_next;
            if (!valid || settled) break;
        }
        b.slope_out[j] = slope_res;
        b.n_out[j] = n_res;
        b.se_out[j] = se_res;
    }
}

}  // namespace

namespace {

// Every target of the batch, on n_threads workers (0: every hardware thread).
static int hardware_threads() {
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
}

void run_batch(const Batch& b, int n_threads) {
    int workers = n_threads > 0 ? n_threads : hardware_threads();
    workers = std::max(1, std::min(workers, b.m));
    std::atomic<int> next(0);
    if (workers == 1) {
        run_targets(b, next);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (int t = 1; t < workers; ++t) pool.emplace_back(run_targets, std::cref(b), std::ref(next));
    run_targets(b, next);
    for (auto& th : pool) th.join();
}

}  // namespace

namespace {

// np.quantile(v[0..n), q), default 'linear' method; v is reordered.
static double numpy_quantile(std::vector<double>& v, int n, double q) {
    double virt = static_cast<double>(n - 1) * q;
    if (virt >= n - 1) return *std::max_element(v.begin(), v.begin() + n);
    if (virt < 0.0) return *std::min_element(v.begin(), v.begin() + n);
    double prev_f = std::floor(virt);
    int prev = static_cast<int>(prev_f);
    std::nth_element(v.begin(), v.begin() + prev, v.begin() + n);
    double a = v[prev];
    double b = *std::min_element(v.begin() + prev + 1, v.begin() + n);
    double gamma = virt - prev_f;
    double diff = b - a;
    if (gamma >= 0.5) {
        double part = diff * (1.0 - gamma);
        return b - part;
    }
    double part = diff * gamma;
    return a + part;
}

// _masked_quantile() of the count values v[0..count): NaN below min_count; v is reordered.
static double masked_quantile(std::vector<double>& v, int count, double q, int min_count) {
    if (count < std::max(min_count, 1)) return std::numeric_limits<double>::quiet_NaN();
    double pos = q * static_cast<double>(count - 1);
    double lo_f = std::floor(pos);
    int lo = static_cast<int>(lo_f);
    int hi = std::min(lo + 1, count - 1);
    std::nth_element(v.begin(), v.begin() + lo, v.begin() + count);
    double a = v[lo];
    double b = hi > lo ? *std::min_element(v.begin() + lo + 1, v.begin() + count) : a;
    double frac = pos - lo_f;
    double part = (b - a) * frac;
    return a + part;
}

struct EnvelopeJob {
    const double* u_t; const double* tm_t; std::int64_t n_all;
    const double* x;                       // the source's row of u_t
    const std::int64_t* chans; int m;
    const double* slope_mask;              // m
    const std::int64_t* top; int ntop;
    const std::int64_t* bin_events; const std::int64_t* bin_offsets; int n_bins;
    double compare_q, envelope_q, scale_q; int want_scale; int min_bin_negative;
    const std::int64_t* span_events; int n_span;
    double* coverage_out; double* span_out;
    double* neg_n_out; double* med_out; double* env_out; double* scale_out;
};

void run_envelope(const EnvelopeJob& e, std::atomic<int>& next) {
    std::int64_t cap = 0;
    for (int b = 0; b < e.n_bins; ++b) cap = std::max(cap, e.bin_offsets[b + 1] - e.bin_offsets[b]);
    std::vector<double> all(cap), neg(cap), neg_copy(cap);
    for (int j = next.fetch_add(1); j < e.m; j = next.fetch_add(1)) {
        const double* y = e.u_t + e.chans[j] * e.n_all;
        const double* t = e.tm_t + e.chans[j] * e.n_all;
        const double sm = e.slope_mask[j];
        auto negative = [&](std::int64_t i) {
            double lean = sm * e.x[i];
            double resid = y[i] - lean;
            return resid < t[i];
        };
        if (e.ntop > 0) {
            int count = 0;
            for (int i = 0; i < e.ntop; ++i) count += negative(e.top[i]) ? 1 : 0;
            e.coverage_out[j] = static_cast<double>(count) / e.ntop;
        }
        if (e.n_span > 0) {
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            int count = 0;
            for (int i = 0; i < e.n_span; ++i) {
                std::int64_t ev = e.span_events[i];
                if (negative(ev)) {
                    lo = std::min(lo, e.x[ev]);
                    hi = std::max(hi, e.x[ev]);
                    ++count;
                }
            }
            e.span_out[j] = count > 1 ? hi - lo : 0.0;
        }
        for (int b = 0; b < e.n_bins; ++b) {
            int nb = 0, nn = 0;
            for (std::int64_t k = e.bin_offsets[b]; k < e.bin_offsets[b + 1]; ++k) {
                std::int64_t ev = e.bin_events[k];
                all[nb++] = y[ev];
                if (negative(ev)) neg[nn++] = y[ev];
            }
            std::size_t at = static_cast<std::size_t>(b) * e.m + j;
            e.neg_n_out[at] = nn;
            e.med_out[at] = numpy_quantile(all, nb, e.compare_q);
            if (e.want_scale) std::copy(neg.begin(), neg.begin() + nn, neg_copy.begin());
            e.env_out[at] = masked_quantile(neg, nn, e.envelope_q, e.min_bin_negative);
            if (e.want_scale) e.scale_out[at] = masked_quantile(neg_copy, nn, e.scale_q, e.min_bin_negative);
        }
    }
}

}  // namespace

extern "C" {

// Hardware threads available (at least 1).
int fmu_max_threads(void) {
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
}

// slope_out[j] / se_out[j] are NaN where fewer than min_count positive or
// bulk events were negative for the target on the first pass; n_out[j] is
// the last pass's positive event count. Lb may be NULL (no band).
// n_threads 0 uses every hardware thread.
void fmu_anchored_batch(const double* xb, const double* Yb, const double* Tb, const double* Lb, int nb,
                        const double* xk, const double* Yk, const double* Tk, int nk,
                        const double* start, int m, double max_coefficient, int max_mask_passes,
                        double mask_tolerance, int min_count, int band, double k, int max_iter, double tol,
                        int n_threads, double* slope_out, int* n_out, double* se_out) {
    Batch b{xb, Yb, Tb, Lb, nb, xk, Yk, Tk, nk, start, m, max_coefficient, max_mask_passes, mask_tolerance,
            min_count, band, k, max_iter, tol, slope_out, n_out, se_out};
    run_batch(b, n_threads);
}

// envelope_slopes() for the source in row src of u_t, into the m target rows
// chans. u_t, tm_t and ntm_t (the per-event upper and lower boundaries, ntm_t
// may be NULL) are fluorophores x n_all (C order); every event list holds
// column numbers.
//   Anchored slopes: from the bright (n_bright) and bulk (n_bulk) events and
//   the start slopes, as fmu_anchored_batch() (band when ntm_t is given);
//   n_bright 0 leaves them NaN (n 0).
//   With them as the current slopes (0 where not finite or above
//   max_coefficient), an event is negative for a target when its value less
//   the slope's share of the source is below the upper boundary.
//   coverage_out: the negative share of the top events (left as given when
//   n_top is 0). span_out: the range of the source over the negative events
//   among span_events (n_span 0 leaves it). For each bin b (events
//   bin_events[bin_offsets[b]..bin_offsets[b + 1])) and target j, at
//   b * m + j: neg_n_out the negative events, med_out the compare_q quantile
//   of all events, env_out (and scale_out when want_scale) the envelope_q
//   (scale_q) quantile of the negative ones, NaN under min_bin_negative.
// n_threads 0 uses every hardware thread.
void fmu_envelope_source(const double* u_t, const double* tm_t, const double* ntm_t, std::int64_t n_all,
                         std::int64_t src, const std::int64_t* chans, int m,
                         const std::int64_t* bright, int n_bright, const std::int64_t* bulk, int n_bulk,
                         const double* start, double max_coefficient, int max_mask_passes, double mask_tolerance,
                         int min_count, double k, int max_iter, double tol,
                         const std::int64_t* top, int n_top, const std::int64_t* bin_events,
                         const std::int64_t* bin_offsets, int n_bins, double compare_q, double envelope_q,
                         double scale_q, int want_scale, int min_bin_negative, const std::int64_t* span_events,
                         int n_span, int n_threads, double* slope_out, int* n_out, double* se_out,
                         double* coverage_out, double* span_out, double* neg_n_out, double* med_out,
                         double* env_out, double* scale_out) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double* x = u_t + src * n_all;
    if (n_bright > 0 && n_bulk > 0 && m > 0) {
        std::vector<double> xb(n_bright), xk(n_bulk);
        std::vector<double> Yb(static_cast<std::size_t>(m) * n_bright), Tb(Yb.size());
        std::vector<double> Lb(ntm_t ? Yb.size() : 0);
        std::vector<double> Yk(static_cast<std::size_t>(m) * n_bulk), Tk(Yk.size());
        for (int i = 0; i < n_bright; ++i) xb[i] = x[bright[i]];
        for (int i = 0; i < n_bulk; ++i) xk[i] = x[bulk[i]];
        for (int j = 0; j < m; ++j) {
            const std::int64_t row = chans[j] * n_all;
            std::size_t ob = static_cast<std::size_t>(j) * n_bright, ok = static_cast<std::size_t>(j) * n_bulk;
            for (int i = 0; i < n_bright; ++i) {
                Yb[ob + i] = u_t[row + bright[i]];
                Tb[ob + i] = tm_t[row + bright[i]];
                if (ntm_t) Lb[ob + i] = ntm_t[row + bright[i]];
            }
            for (int i = 0; i < n_bulk; ++i) {
                Yk[ok + i] = u_t[row + bulk[i]];
                Tk[ok + i] = tm_t[row + bulk[i]];
            }
        }
        Batch b{xb.data(), Yb.data(), Tb.data(), ntm_t ? Lb.data() : nullptr, n_bright,
                xk.data(), Yk.data(), Tk.data(), n_bulk, start, m, max_coefficient, max_mask_passes,
                mask_tolerance, min_count, ntm_t ? 1 : 0, k, max_iter, tol, slope_out, n_out, se_out};
        run_batch(b, n_threads);
    } else {
        for (int j = 0; j < m; ++j) {
            slope_out[j] = nan;
            n_out[j] = 0;
            se_out[j] = nan;
        }
    }
    std::vector<double> slope_mask(m);
    for (int j = 0; j < m; ++j) {
        double v = slope_out[j];
        slope_mask[j] = (std::isfinite(v) && std::fabs(v) <= max_coefficient) ? v : 0.0;
    }
    EnvelopeJob e{u_t, tm_t, n_all, x, chans, m, slope_mask.data(), top, n_top, bin_events, bin_offsets, n_bins,
                  compare_q, envelope_q, scale_q, want_scale, min_bin_negative, span_events, n_span,
                  coverage_out, span_out, neg_n_out, med_out, env_out, scale_out};
    int workers = n_threads > 0 ? n_threads : hardware_threads();
    workers = std::max(1, std::min(workers, m));
    std::atomic<int> next(0);
    if (workers == 1) {
        run_envelope(e, next);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (int t = 1; t < workers; ++t) pool.emplace_back(run_envelope, std::cref(e), std::ref(next));
    run_envelope(e, next);
    for (auto& th : pool) th.join();
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Pair checks: fmu_pair_checks()
// ---------------------------------------------------------------------------
// The proportion check and the hypernegative weight of phase one's candidate
// coefficients, each read on its source's clearly positive events in place.
// Every number is a count of events over their number, taken from sums and
// products rounded in numpy's order, so the numbers are numpy's. Pairs are
// independent and run on worker threads.

namespace {

struct CheckJob {
    const double* u_t; const double* t_clear_t; std::int64_t n_all;
    const std::int64_t* dominant;                       // per event, or null: every positive event is judged
    int n_pairs; const std::int64_t* src; const std::int64_t* ch;
    const double* marker; const double* floor_var; const double* line; const double* square;
    const double* base_in;
    int proportion; double line_min_slope; double line_band;
    int min_events; double k; double low; double high; double floor_share; double normal_tail;
    double* on_line_out; std::int64_t* n_out; double* base_out; double* weight_out; double* after_out;
    double* part_out; double* after_part_out;
};

// tail_weight() of z - part * lean: the weight, and the share more than k below zero through share_out.
static double tail_weight_of(const std::vector<double>& z, const std::vector<double>& lean, int n, double part,
                             double start, const CheckJob& c, double* share_out) {
    std::int64_t below_k = 0, below_zero = 0;
    for (int i = 0; i < n; ++i) {
        double taken = part * lean[i];
        double v = z[i] - taken;
        below_k += v < -c.k;
        below_zero += v < 0.0;
    }
    double count = static_cast<double>(n);
    double share = static_cast<double>(below_k) / count;
    double reference = std::max(start, std::min(1.0, 2.0 * (static_cast<double>(below_zero) / count)) * c.normal_tail);
    double unit = std::max(std::sqrt(std::max(reference * (1.0 - reference), 1.0 / count) / count), c.floor_share);
    double width = std::max(c.high - c.low, std::numeric_limits<double>::epsilon());
    double t = std::min(std::max(((share - reference) / unit - c.low) / width, 0.0), 1.0);
    double curve = (t * t) * (3.0 - 2.0 * t);
    *share_out = share;
    return 1.0 - curve;
}

void run_checks(const CheckJob& c, std::atomic<int>& next) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> x, y, z, lean;
    for (;;) {
        int p = next.fetch_add(1);
        if (p >= c.n_pairs) break;
        const std::int64_t s = c.src[p];
        const double* xs = c.u_t + s * c.n_all;
        const double* ys = c.u_t + c.ch[p] * c.n_all;
        const double* clear = c.t_clear_t + s * c.n_all;
        x.clear();
        y.clear();
        for (std::int64_t i = 0; i < c.n_all; ++i) {
            if (xs[i] > clear[i] && (c.dominant == nullptr || c.dominant[i] == s)) {
                x.push_back(xs[i]);
                y.push_back(ys[i]);
            }
        }
        int n = static_cast<int>(x.size());
        c.n_out[p] = n;
        c.on_line_out[p] = nan;
        c.base_out[p] = c.base_in[p];
        c.weight_out[p] = nan;
        c.after_out[p] = nan;
        c.part_out[p] = 1.0;
        c.after_part_out[p] = nan;
        const double slope = c.marker[p];
        if (c.proportion && std::fabs(slope) >= c.line_min_slope && n >= c.min_events) {
            std::int64_t on_line = 0;
            for (int i = 0; i < n; ++i) {
                double lifted = slope * x[i];
                double off = std::fabs(y[i] - lifted);
                double xp = std::max(x[i], 0.0);
                double linear = c.line[p] * xp;
                double curved = c.square[p] * xp;
                curved = curved * xp;
                double var = c.floor_var[p] + linear;
                var = var + curved;
                double band = c.line_band * std::sqrt(std::max(var, eps));
                on_line += off <= band;
            }
            c.on_line_out[p] = static_cast<double>(on_line) / static_cast<double>(n);
        }
        if (n < c.min_events || n < 1) continue;
        z.resize(n);
        lean.resize(n);
        std::int64_t below_k = 0;
        for (int i = 0; i < n; ++i) {
            double xp = std::max(x[i], 0.0);
            double linear = c.line[p] * xp;
            double curved = c.square[p] * xp;
            curved = curved * xp;
            double var = c.floor_var[p] + linear;
            var = var + curved;
            double sd = std::sqrt(std::max(var, eps));
            z[i] = y[i] / sd;
            double lifted = slope * xp;
            lean[i] = lifted / sd;
            below_k += z[i] < -c.k;
        }
        double base = c.base_in[p];
        if (std::isnan(base)) base = static_cast<double>(below_k) / static_cast<double>(n);
        c.base_out[p] = base;
        double after = 0.0;
        double weight = tail_weight_of(z, lean, n, 1.0, base, c, &after);
        c.weight_out[p] = weight;
        c.after_out[p] = after;
        if (weight < 1.0) {
            // the largest part of the coefficient that keeps the whole weight
            double part = 0.0, top = 1.0, unused = 0.0;
            for (int step = 0; step < 12; ++step) {
                double middle = 0.5 * (part + top);
                if (tail_weight_of(z, lean, n, middle, base, c, &unused) >= 1.0) part = middle;
                else top = middle;
            }
            c.part_out[p] = part;
            if (part > 0.0) {
                double after_part = 0.0;
                tail_weight_of(z, lean, n, part, base, c, &after_part);
                c.after_part_out[p] = after_part;
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Joint lasso: fmu_glasso_targets()
// ---------------------------------------------------------------------------
// glasso_matrix() for every target with the events' fixed random order
// (stable draws) and the share of the fits that keep each source. For one
// target, each pass over its negative events:
//   - takes the subsample that comes first in the fixed order;
//   - gathers the sums and cross-products of every fluorophore over the
//     subsample's events of even and of odd index, about the subsample's
//     means. Every fit below is made from these, with no further pass over
//     the events: the path on all events (the two halves added), the path on
//     each half, and each half's error on the path fitted to the other;
//   - follows the lasso path by cyclic coordinate descent on the Gram matrix
//     of the centred, standardised sources, warm-started down the grid and
//     stopped by the duality gap (the objective and stopping rule of
//     scikit-learn's lasso_path, solved to the tolerance given);
//   - takes the sparsest penalty within the margin of the best held-out
//     error, refits its sources by least squares, counts the share of the
//     fits at that penalty and its two neighbours that keep each source, and
//     gives a source kept only by some of them its least-squares coefficient;
//   - re-decides negativity with the row removed.
// With the path solved tightly the numbers are numpy's to about 1e-13, not
// to the last digit: cross-products are summed here in event order and the
// refits solve the normal equations. At a loose tolerance a path stops where
// this solver's sweeps reach it, which is not always where another's do. A target
// whose sums cannot be solved (a singular refit, a half with too few events,
// a held-out error that is not a number) is reported for the caller to fit.

namespace {

struct LassoJob {
    const double* u; const double* u_t; const double* tm_t; const double* lifted_t; const double* priority;
    std::int64_t n_all; int n_fluor;
    int min_negative; int max_events; int max_passes; double mask_tolerance;
    int n_lambda; double lambda_min_ratio; double margin_frac; int refit;
    double tolerance; double max_coefficient; double cd_tol; int cd_max_iter;
    double key_base; double order_turn;
    double* beta_out; double* share_out; double* span_out; int* status_out;
    double size_low; double size_high;          // size_high above size_low: the size cut is a ramp on the share
};

// The share a coefficient of this size keeps under the graded size cut: none at low x cut or less, all of it from
// high x cut, an S-curve in the logarithm of size / cut between. A cut of zero or less is passed by any size
// above it.
static double size_share_of(double size, double cut, double low, double high) {
    if (!std::isfinite(size) || !std::isfinite(cut)) return 0.0;
    if (cut <= 0.0) return size > cut ? 1.0 : 0.0;
    if (size <= 0.0) return 0.0;
    const double from = std::log(low), to = std::log(high);
    const double width = std::max(to - from, std::numeric_limits<double>::epsilon());
    const double at = std::min(std::max((std::log(size / cut) - from) / width, 0.0), 1.0);
    return at * at * (3.0 - 2.0 * at);
}

// Sums and cross-products of the F fluorophores over a set of events, about fixed centres.
struct Moments {
    double n = 0.0;
    std::vector<double> sum;        // F
    std::vector<double> cross;      // F x F, full
    void reset(int f) { n = 0.0; sum.assign(f, 0.0); cross.assign(static_cast<size_t>(f) * f, 0.0); }
};

// Solve a x = b for symmetric positive definite a (m x m, overwritten) by Cholesky; false when it is not.
static bool solve_spd(std::vector<double>& a, std::vector<double>& b, int m) {
    for (int j = 0; j < m; ++j) {
        double d = a[static_cast<size_t>(j) * m + j];
        for (int k = 0; k < j; ++k) d -= a[static_cast<size_t>(j) * m + k] * a[static_cast<size_t>(j) * m + k];
        if (!(d > 1e-12 * std::fabs(a[static_cast<size_t>(j) * m + j])) || !std::isfinite(d)) return false;
        d = std::sqrt(d);
        a[static_cast<size_t>(j) * m + j] = d;
        for (int i = j + 1; i < m; ++i) {
            double v = a[static_cast<size_t>(i) * m + j];
            for (int k = 0; k < j; ++k) v -= a[static_cast<size_t>(i) * m + k] * a[static_cast<size_t>(j) * m + k];
            a[static_cast<size_t>(i) * m + j] = v / d;
        }
    }
    for (int i = 0; i < m; ++i) {
        double v = b[i];
        for (int k = 0; k < i; ++k) v -= a[static_cast<size_t>(i) * m + k] * b[k];
        b[i] = v / a[static_cast<size_t>(i) * m + i];
    }
    for (int i = m - 1; i >= 0; --i) {
        double v = b[i];
        for (int k = i + 1; k < m; ++k) v -= a[static_cast<size_t>(k) * m + i] * b[k];
        b[i] = v / a[static_cast<size_t>(i) * m + i];
    }
    return true;
}

// The lasso path of target t on its sources from a set's moments. beta is p x n_lambda (sources in index
// order, original scale), intercept one per penalty, relative to the centres the moments are about. With
// build_grid the penalties run from the largest that leaves any source down to lambda_min_ratio of it; false
// when that largest penalty is not a positive number (the path is then all zeros).
struct PathScratch {
    std::vector<double> gram, xy, scale, mean, w, h;
};

static bool lasso_path_of(const Moments& mo, int f, int t, const LassoJob& job, bool build_grid,
                          std::vector<double>& grid, std::vector<double>& beta, std::vector<double>& intercept,
                          PathScratch& ws) {
    const int p = f - 1;
    const int n_lambda = job.n_lambda;
    const double n = mo.n;
    auto source = [t](int a) { return a < t ? a : a + 1; };
    auto centred = [&mo, f, n](int j, int k) {
        return mo.cross[static_cast<size_t>(j) * f + k] - mo.sum[j] * mo.sum[k] / n;
    };
    ws.gram.assign(static_cast<size_t>(p) * p, 0.0);
    ws.xy.assign(p, 0.0);
    ws.scale.assign(p, 1.0);
    ws.mean.assign(p, 0.0);
    for (int a = 0; a < p; ++a) {
        int j = source(a);
        ws.mean[a] = mo.sum[j] / n;
        double sd = std::sqrt(centred(j, j) / n);
        ws.scale[a] = sd > 0.0 ? sd : 1.0;
    }
    for (int a = 0; a < p; ++a) {
        int j = source(a);
        ws.xy[a] = centred(j, t) / ws.scale[a];
        for (int b = a; b < p; ++b) {
            double v = centred(j, source(b)) / (ws.scale[a] * ws.scale[b]);
            ws.gram[static_cast<size_t>(a) * p + b] = v;
            ws.gram[static_cast<size_t>(b) * p + a] = v;
        }
    }
    const double y_mean = mo.sum[t] / n;
    const double y_norm2 = centred(t, t);
    beta.assign(static_cast<size_t>(p) * n_lambda, 0.0);
    intercept.assign(n_lambda, y_mean);
    if (build_grid) {
        double top = 0.0;
        for (int a = 0; a < p; ++a) top = std::max(top, std::fabs(ws.xy[a]));
        double lambda_max = top / n;
        grid.assign(n_lambda, 0.0);
        if (!std::isfinite(lambda_max) || !(lambda_max > 0.0)) return false;
        for (int l = 0; l < n_lambda; ++l) {
            double at = n_lambda > 1 ? static_cast<double>(l) / static_cast<double>(n_lambda - 1) : 0.0;
            grid[l] = lambda_max * std::pow(job.lambda_min_ratio, at);
        }
    }
    ws.w.assign(p, 0.0);
    ws.h.assign(p, 0.0);                                        // gram x w
    const double gap_tol = job.cd_tol * y_norm2;
    for (int l = 0; l < n_lambda; ++l) {
        const double alpha = grid[l] * n;
        // At the largest penalty of a grid built here no source enters: the fit is zero by definition and is
        // not left to the rounding of the cross-products.
        const int sweeps = build_grid && l == 0 ? 0 : job.cd_max_iter;
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            double w_max = 0.0, d_w_max = 0.0;
            for (int a = 0; a < p; ++a) {
                const double* row = &ws.gram[static_cast<size_t>(a) * p];
                const double diag = row[a];
                if (diag == 0.0) continue;
                const double before = ws.w[a];
                if (before != 0.0) for (int b = 0; b < p; ++b) ws.h[b] -= before * row[b];
                const double pull = ws.xy[a] - ws.h[a];
                const double size = std::fabs(pull) - alpha;
                const double now = size > 0.0 ? (pull > 0.0 ? size : -size) / diag : 0.0;
                ws.w[a] = now;
                if (now != 0.0) for (int b = 0; b < p; ++b) ws.h[b] += now * row[b];
                d_w_max = std::max(d_w_max, std::fabs(now - before));
                w_max = std::max(w_max, std::fabs(now));
            }
            if (w_max == 0.0 || d_w_max / w_max <= job.cd_tol || sweep == job.cd_max_iter - 1) {
                double q_dot_w = 0.0, w_h = 0.0, w_abs = 0.0, dual = 0.0;
                for (int a = 0; a < p; ++a) {
                    q_dot_w += ws.w[a] * ws.xy[a];
                    w_h += ws.w[a] * ws.h[a];
                    w_abs += std::fabs(ws.w[a]);
                    dual = std::max(dual, std::fabs(ws.xy[a] - ws.h[a]));
                }
                const double r_norm2 = y_norm2 + w_h - 2.0 * q_dot_w;
                double shrink = 1.0, gap = r_norm2;
                if (dual > alpha) {
                    shrink = alpha / dual;
                    gap = 0.5 * (r_norm2 + r_norm2 * shrink * shrink);
                }
                gap += alpha * w_abs - shrink * y_norm2 + shrink * q_dot_w;
                if (gap < gap_tol) break;
            }
        }
        double shift = 0.0;
        for (int a = 0; a < p; ++a) {
            double b = ws.w[a] / ws.scale[a];
            beta[static_cast<size_t>(a) * n_lambda + l] = b;
            shift += ws.mean[a] * b;
        }
        intercept[l] = y_mean - shift;
    }
    return true;
}

// Mean squared error on a set (its moments) of the path fitted elsewhere, one value per penalty.
static void held_out_error(const Moments& mo, int f, int t, int n_lambda, const std::vector<double>& beta,
                           const std::vector<double>& intercept, std::vector<double>& mse,
                           std::vector<int>& kept, std::vector<double>& coef) {
    const int p = f - 1;
    auto source = [t](int a) { return a < t ? a : a + 1; };
    mse.assign(n_lambda, 0.0);
    for (int l = 0; l < n_lambda; ++l) {
        kept.clear();
        coef.clear();
        for (int a = 0; a < p; ++a) {
            double b = beta[static_cast<size_t>(a) * n_lambda + l];
            if (b != 0.0) {
                kept.push_back(source(a));
                coef.push_back(b);
            }
        }
        double total = mo.cross[static_cast<size_t>(t) * f + t];
        double sums = mo.sum[t];
        for (size_t a = 0; a < kept.size(); ++a) {
            total -= 2.0 * coef[a] * mo.cross[static_cast<size_t>(kept[a]) * f + t];
            sums -= coef[a] * mo.sum[kept[a]];
            for (size_t b = 0; b < kept.size(); ++b)
                total += coef[a] * coef[b] * mo.cross[static_cast<size_t>(kept[a]) * f + kept[b]];
        }
        const double c = intercept[l];
        mse[l] = (total - 2.0 * c * sums + mo.n * c * c) / mo.n;
    }
}

// Least squares of target t on the listed sources (with an intercept) from a set's moments; false when singular.
static bool least_squares_of(const Moments& mo, int f, int t, const std::vector<int>& cols,
                             std::vector<double>& a, std::vector<double>& b) {
    const int m = static_cast<int>(cols.size());
    const double n = mo.n;
    a.assign(static_cast<size_t>(m) * m, 0.0);
    b.assign(m, 0.0);
    for (int i = 0; i < m; ++i) {
        b[i] = mo.cross[static_cast<size_t>(cols[i]) * f + t] - mo.sum[cols[i]] * mo.sum[t] / n;
        for (int j = 0; j < m; ++j)
            a[static_cast<size_t>(i) * m + j] = mo.cross[static_cast<size_t>(cols[i]) * f + cols[j]]
                                                - mo.sum[cols[i]] * mo.sum[cols[j]] / n;
    }
    return solve_spd(a, b, m);
}

void run_lasso(const LassoJob& job, std::atomic<int>& next) {
    const int f = job.n_fluor;
    const int p = f - 1;
    const std::int64_t n_all = job.n_all;
    const int n_lambda = job.n_lambda;
    std::vector<unsigned char> neg_mask(n_all), nxt_mask(n_all);
    std::vector<std::int64_t> neg, idx;
    std::vector<double> order, ranked, centre(f), rows, grid, mse_a, mse_b, coef, a_mat, b_vec, fitted, removed;
    std::vector<double> beta_full, beta_a, beta_b, icpt_full, icpt_a, icpt_b, b(f), kept_in(f), taken(f);
    std::vector<int> kept, cols;
    Moments half[2], whole;
    PathScratch ws;
    for (;;) {
        int t = next.fetch_add(1);
        if (t >= f) break;
        double* beta_row = job.beta_out + static_cast<size_t>(t) * f;
        double* share_row = job.share_out + static_cast<size_t>(t) * f;
        double* span_row = job.span_out + static_cast<size_t>(t) * f;
        for (int k = 0; k < f; ++k) { beta_row[k] = 0.0; share_row[k] = 0.0; span_row[k] = 0.0; }
        job.status_out[t] = 0;
        const double* yt = job.u_t + static_cast<size_t>(t) * n_all;
        const double* tmt = job.tm_t + static_cast<size_t>(t) * n_all;
        const double* lift = job.lifted_t ? job.lifted_t + static_cast<size_t>(t) * n_all : nullptr;
        neg.clear();
        for (std::int64_t i = 0; i < n_all; ++i) {
            double v = lift ? yt[i] - lift[i] : yt[i];
            neg_mask[i] = v <= tmt[i];
            if (neg_mask[i]) neg.push_back(i);
        }
        if (static_cast<int>(neg.size()) < job.min_negative) { job.status_out[t] = 1; continue; }
        const double turn = (job.key_base + static_cast<double>(t)) * job.order_turn;
        bool failed = false, fitted_once = false;
        std::fill(b.begin(), b.end(), 0.0);
        std::fill(kept_in.begin(), kept_in.end(), 0.0);
        for (int pass = 0; pass < std::max(job.max_passes, 1); ++pass) {
            // the events that come first in the fixed order
            const std::int64_t members = static_cast<std::int64_t>(neg.size());
            idx.clear();
            if (members <= job.max_events) {
                idx = neg;
            } else {
                // only the members near the front of the order are ranked (all of them if that leaves too few)
                const double size = static_cast<double>(job.max_events);
                const double front = (size + 6.0 * std::sqrt(size)) / static_cast<double>(members);
                order.resize(members);
                ranked.clear();
                for (std::int64_t e = 0; e < members; ++e) {
                    double v = job.priority[neg[e]] + turn;
                    order[e] = v - std::floor(v);
                    if (order[e] < front) ranked.push_back(order[e]);
                }
                if (static_cast<int>(ranked.size()) < job.max_events) ranked = order;
                std::nth_element(ranked.begin(), ranked.begin() + (job.max_events - 1), ranked.end());
                const double last = ranked[job.max_events - 1];
                for (std::int64_t e = 0; e < members && static_cast<int>(idx.size()) < job.max_events; ++e)
                    if (order[e] <= last) idx.push_back(neg[e]);
            }
            const int n_idx = static_cast<int>(idx.size());
            // values about the subsample's means, events x fluorophores
            rows.resize(static_cast<size_t>(n_idx) * f);
            std::fill(centre.begin(), centre.end(), 0.0);
            for (int e = 0; e < n_idx; ++e) {
                const double* from = job.u + static_cast<size_t>(idx[e]) * f;
                double* to = &rows[static_cast<size_t>(e) * f];
                for (int j = 0; j < f; ++j) { to[j] = from[j]; centre[j] += from[j]; }
            }
            for (int j = 0; j < f; ++j) centre[j] /= static_cast<double>(n_idx);
            for (int e = 0; e < n_idx; ++e) {
                double* to = &rows[static_cast<size_t>(e) * f];
                for (int j = 0; j < f; ++j) to[j] -= centre[j];
            }
            half[0].reset(f);
            half[1].reset(f);
            for (int e = 0; e < n_idx; ++e) {
                Moments& mo = half[idx[e] % 2];
                const double* d = &rows[static_cast<size_t>(e) * f];
                mo.n += 1.0;
                for (int j = 0; j < f; ++j) {
                    const double dj = d[j];
                    mo.sum[j] += dj;
                    double* cj = &mo.cross[static_cast<size_t>(j) * f];
                    for (int k = j; k < f; ++k) cj[k] += dj * d[k];
                }
            }
            whole.reset(f);
            for (int h = 0; h < 2; ++h) {
                for (int j = 0; j < f; ++j)
                    for (int k = 0; k < j; ++k)
                        half[h].cross[static_cast<size_t>(j) * f + k] = half[h].cross[static_cast<size_t>(k) * f + j];
                whole.n += half[h].n;
                for (int j = 0; j < f; ++j) whole.sum[j] += half[h].sum[j];
                for (size_t q = 0; q < whole.cross.size(); ++q) whole.cross[q] += half[h].cross[q];
            }
            if (half[0].n < 2.0 || half[1].n < 2.0) { failed = true; break; }
            std::fill(b.begin(), b.end(), 0.0);
            std::fill(kept_in.begin(), kept_in.end(), 0.0);
            fitted_once = true;
            if (lasso_path_of(whole, f, t, job, true, grid, beta_full, icpt_full, ws)) {
                lasso_path_of(half[0], f, t, job, false, grid, beta_a, icpt_a, ws);
                lasso_path_of(half[1], f, t, job, false, grid, beta_b, icpt_b, ws);
                held_out_error(half[1], f, t, n_lambda, beta_a, icpt_a, mse_a, kept, coef);
                held_out_error(half[0], f, t, n_lambda, beta_b, icpt_b, mse_b, kept, coef);
                int best = 0;
                bool finite = true;
                for (int l = 0; l < n_lambda; ++l) {
                    mse_a[l] += mse_b[l];
                    if (!std::isfinite(mse_a[l])) finite = false;
                    if (mse_a[l] < mse_a[best]) best = l;
                }
                if (!finite) { failed = true; break; }
                const double reduction = mse_a[0] - mse_a[best];
                int li = 0;
                if (reduction > 0.0) {
                    const double limit = mse_a[best] + job.margin_frac * reduction;
                    while (li < n_lambda && !(mse_a[li] <= limit)) ++li;
                }
                auto source = [t](int a) { return a < t ? a : a + 1; };
                cols.clear();
                for (int a = 0; a < p; ++a) {
                    double v = beta_full[static_cast<size_t>(a) * n_lambda + li];
                    b[source(a)] = v;
                    if (v != 0.0) cols.push_back(source(a));
                }
                if (job.refit && !cols.empty()) {
                    if (!least_squares_of(whole, f, t, cols, a_mat, fitted)) { failed = true; break; }
                    for (size_t c = 0; c < cols.size(); ++c) b[cols[c]] = fitted[c];
                }
                // the share of the fits at the chosen penalty and its neighbours that keep each source
                int fits = 0;
                for (int l = std::max(li - 1, 0); l <= std::min(li + 1, n_lambda - 1); ++l) {
                    fits += 3;
                    for (int a = 0; a < p; ++a) {
                        size_t at = static_cast<size_t>(a) * n_lambda + l;
                        kept_in[source(a)] += (beta_full[at] != 0.0) + (beta_a[at] != 0.0) + (beta_b[at] != 0.0);
                    }
                }
                std::vector<int> some;
                bool extra = false;
                for (int a = 0; a < p; ++a) {
                    int j = source(a);
                    kept_in[j] /= static_cast<double>(fits);
                    if (kept_in[j] > 0.0) {
                        some.push_back(j);
                        if (beta_full[static_cast<size_t>(a) * n_lambda + li] == 0.0) extra = true;
                    }
                }
                if (extra) {
                    if (!least_squares_of(whole, f, t, some, a_mat, fitted)) { failed = true; break; }
                    for (size_t c = 0; c < some.size(); ++c) {
                        int j = some[c];
                        int a = j < t ? j : j - 1;
                        if (beta_full[static_cast<size_t>(a) * n_lambda + li] == 0.0) b[j] = fitted[c];
                    }
                }
            }
            for (int k = 0; k < f; ++k) {
                double size_share = 1.0;
                if (job.size_high > job.size_low) {
                    size_share = size_share_of(std::fabs(b[k]), job.tolerance, job.size_low, job.size_high);
                    if (size_share <= 0.0) b[k] = 0.0;
                } else if (std::fabs(b[k]) < job.tolerance) {
                    b[k] = 0.0;
                }
                if (std::fabs(b[k]) > job.max_coefficient) b[k] = 0.0;
                kept_in[k] = b[k] == 0.0 ? 0.0 : kept_in[k] * size_share;
                taken[k] = b[k] * kept_in[k];
            }
            // negativity with the fitted row removed
            std::int64_t count = 0, moved = 0;
            cols.clear();
            for (int k = 0; k < f; ++k) if (taken[k] != 0.0) cols.push_back(k);
            removed.assign(n_all, 0.0);
            for (int k : cols) {
                const double* uk = job.u_t + static_cast<size_t>(k) * n_all;
                const double part = taken[k];
                for (std::int64_t i = 0; i < n_all; ++i) removed[i] += uk[i] * part;
            }
            for (std::int64_t i = 0; i < n_all; ++i) {
                nxt_mask[i] = yt[i] - removed[i] <= tmt[i];
                count += nxt_mask[i];
                moved += nxt_mask[i] != neg_mask[i];
            }
            if (count < job.min_negative) break;
            const bool settled = static_cast<double>(moved) / static_cast<double>(std::max<std::int64_t>(members, 1))
                                 <= job.mask_tolerance;
            neg_mask.swap(nxt_mask);
            neg.clear();
            for (std::int64_t i = 0; i < n_all; ++i) if (neg_mask[i]) neg.push_back(i);
            if (settled) break;
        }
        if (failed || !fitted_once) { job.status_out[t] = 2; continue; }
        cols.clear();
        for (int k = 0; k < f; ++k) {
            beta_row[k] = b[k];
            share_row[k] = kept_in[k];
            if (b[k] != 0.0) cols.push_back(k);
        }
        if (neg.size() > 1) {
            // each kept source's range over the target's negative events
            for (int k : cols) {
                const double* uk = job.u_t + static_cast<size_t>(k) * n_all;
                double lo = uk[neg[0]], hi = uk[neg[0]];
                for (std::int64_t i : neg) {
                    const double v = uk[i];
                    lo = v < lo ? v : lo;
                    hi = v > hi ? v : hi;
                }
                span_row[k] = hi - lo;
            }
        }
    }
}

template <typename Job, typename Fn>
static void run_on_workers(const Job& job, Fn fn, int items, int n_threads) {
    int workers = n_threads > 0 ? n_threads : hardware_threads();
    workers = std::max(1, std::min(workers, items));
    std::atomic<int> next(0);
    if (workers == 1) {
        fn(job, next);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (int t = 1; t < workers; ++t) pool.emplace_back(fn, std::cref(job), std::ref(next));
    fn(job, next);
    for (auto& th : pool) th.join();
}

}  // namespace

extern "C" {

// Per pair p (source src[p] into channel ch[p], coefficient marker[p], noise terms floor_var[p], line[p],
// square[p]): n_out the source's clearly positive events (dominated by it when dominant is given);
// on_line_out the share of them within line_band noise SDs of the coefficient's line (NaN when not read);
// base_out the share more than k SDs below zero before any coefficient is taken out (base_in[p] unless NaN);
// weight_out and after_out the tail weight and that share with the whole coefficient taken out; part_out the
// largest part of the coefficient that keeps the whole weight (1 when the whole does) and after_part_out the
// share with that part taken out (NaN when no part passes). Pairs with fewer than min_events events keep NaN.
void fmu_pair_checks(const double* u_t, const double* t_clear_t, std::int64_t n_all, const std::int64_t* dominant,
                     int n_pairs, const std::int64_t* src, const std::int64_t* ch, const double* marker,
                     const double* floor_var, const double* line, const double* square, const double* base_in,
                     int proportion, double line_min_slope, double line_band, int min_events, double k,
                     double low, double high, double floor_share, double normal_tail, int n_threads,
                     double* on_line_out, std::int64_t* n_out, double* base_out, double* weight_out,
                     double* after_out, double* part_out, double* after_part_out) {
    CheckJob c{u_t, t_clear_t, n_all, dominant, n_pairs, src, ch, marker, floor_var, line, square, base_in,
               proportion, line_min_slope, line_band, min_events, k, low, high, floor_share, normal_tail,
               on_line_out, n_out, base_out, weight_out, after_out, part_out, after_part_out};
    run_on_workers(c, run_checks, n_pairs, n_threads);
}

// Every target's row of the joint lasso. u is events x fluorophores; u_t (the same values), tm_t and
// lifted_t (or null) are fluorophores x events; the
// outputs are target-major (n_fluor x n_fluor, row t the sources into target t): beta_out the coefficients
// after the size limits, share_out the share of the fits that keep each, span_out each kept source's range
// over the target's negative events. status_out[t] is 0 when fitted, 1 with too few negative events (the row
// is zero) and 2 when the caller must fit the target.
void fmu_glasso_targets(const double* u, const double* u_t, const double* tm_t, const double* lifted_t,
                        const double* priority,
                        std::int64_t n_all, int n_fluor, int min_negative, int max_events, int max_passes,
                        double mask_tolerance, int n_lambda, double lambda_min_ratio, double margin_frac,
                        int refit, double tolerance, double max_coefficient, double cd_tol, int cd_max_iter,
                        double key_base, double order_turn, int n_threads, double* beta_out, double* share_out,
                        double* span_out, int* status_out) {
    LassoJob job{u, u_t, tm_t, lifted_t, priority, n_all, n_fluor, min_negative, max_events, max_passes,
                 mask_tolerance, n_lambda, lambda_min_ratio, margin_frac, refit, tolerance, max_coefficient,
                 cd_tol, cd_max_iter, key_base, order_turn, beta_out, share_out, span_out, status_out, 0.0, 0.0};
    run_on_workers(job, run_lasso, n_fluor, n_threads);
}

// fmu_glasso_targets with the size cut graded: a coefficient's share is scaled along a ramp from size_low to
// size_high times tolerance, and the coefficient is dropped only where the ramp gives it none.
void fmu_glasso_targets_graded(const double* u, const double* u_t, const double* tm_t, const double* lifted_t,
                               const double* priority,
                               std::int64_t n_all, int n_fluor, int min_negative, int max_events, int max_passes,
                               double mask_tolerance, int n_lambda, double lambda_min_ratio, double margin_frac,
                               int refit, double tolerance, double max_coefficient, double cd_tol,
                               int cd_max_iter, double key_base, double order_turn, int n_threads,
                               double* beta_out, double* share_out, double* span_out, int* status_out,
                               double size_low, double size_high) {
    LassoJob job{u, u_t, tm_t, lifted_t, priority, n_all, n_fluor, min_negative, max_events, max_passes,
                 mask_tolerance, n_lambda, lambda_min_ratio, margin_frac, refit, tolerance, max_coefficient,
                 cd_tol, cd_max_iter, key_base, order_turn, beta_out, share_out, span_out, status_out,
                 size_low, size_high};
    run_on_workers(job, run_lasso, n_fluor, n_threads);
}

}  // extern "C"
