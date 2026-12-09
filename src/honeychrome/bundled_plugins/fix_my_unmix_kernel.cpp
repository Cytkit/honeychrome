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
