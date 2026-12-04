#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace libgnss::rtk_slip_detection {

inline bool detectDopplerSlip(double previous_sd_phase_m,
                              double current_sd_phase_m,
                              double sd_range_rate_mps,
                              double dt_s,
                              double threshold_m) {
    if (!std::isfinite(previous_sd_phase_m) ||
        !std::isfinite(current_sd_phase_m) ||
        !std::isfinite(sd_range_rate_mps) ||
        !std::isfinite(dt_s) ||
        !std::isfinite(threshold_m) ||
        dt_s <= 0.0 ||
        threshold_m <= 0.0) {
        return false;
    }
    const double observed_delta_m = current_sd_phase_m - previous_sd_phase_m;
    const double predicted_delta_m = sd_range_rate_mps * dt_s;
    return std::abs(observed_delta_m - predicted_delta_m) > threshold_m;
}

inline double singleDifferenceRangeRateMps(double rover_doppler_hz,
                                           double base_doppler_hz,
                                           double wavelength_m) {
    if (!std::isfinite(rover_doppler_hz) ||
        !std::isfinite(base_doppler_hz) ||
        !std::isfinite(wavelength_m) ||
        wavelength_m <= 0.0) {
        return 0.0;
    }
    return -(rover_doppler_hz - base_doppler_hz) * wavelength_m;
}

// ---------------------------------------------------------------------------
// Doppler slip test when the rover and the base advanced over different spans.
//
// The single-difference phase is rover(t_rover) - base(t_base). Between two
// detector calls it changes by
//     rover_range_rate * rover_span - base_range_rate * base_span,
// each receiver's range rate being -wavelength * Doppler. The legacy
// prediction, single-difference range rate * rover_span, equals that only when
// both spans are the same. They differ when the base epochs are not
// time-matched with the rover epochs and the two kinds alternate: a base epoch
// that keeps its own measurement time (a millisecond before the rover epoch)
// followed by one interpolated to the rover time advances 0.199 s / 0.201 s
// while the rover advances 0.2 s, about one cycle of false slip at a Doppler of
// 1 kHz.
// ---------------------------------------------------------------------------

// Spans (s) closer than this are the same interval. The legacy expression is
// used for them, so time-matched data keeps bit-identical results.
inline constexpr double kDopplerSpanMatchToleranceS = 1.0e-6;

// True when the base span is known and differs from the rover span by more than
// kDopplerSpanMatchToleranceS. An unknown base span (first call, not finite, not
// positive) is never "different": the legacy prediction applies.
inline bool dopplerSpansDiffer(double rover_span_s, double base_span_s) {
    return std::isfinite(rover_span_s) &&
           std::isfinite(base_span_s) &&
           base_span_s > 0.0 &&
           std::abs(rover_span_s - base_span_s) > kDopplerSpanMatchToleranceS;
}

// Predicted single-difference phase change (m) between two detector calls.
inline double predictedSingleDifferencePhaseChangeM(double rover_doppler_hz,
                                                    double base_doppler_hz,
                                                    double wavelength_m,
                                                    double rover_span_s,
                                                    double base_span_s) {
    if (!dopplerSpansDiffer(rover_span_s, base_span_s)) {
        // The very expression detectDopplerSlip() evaluates.
        return singleDifferenceRangeRateMps(rover_doppler_hz, base_doppler_hz, wavelength_m) *
               rover_span_s;
    }
    if (!std::isfinite(rover_doppler_hz) ||
        !std::isfinite(base_doppler_hz) ||
        !std::isfinite(wavelength_m) ||
        wavelength_m <= 0.0) {
        // No usable Doppler: the same convention as singleDifferenceRangeRateMps().
        return 0.0;
    }
    const double rover_range_rate_mps = -rover_doppler_hz * wavelength_m;
    const double base_range_rate_mps = -base_doppler_hz * wavelength_m;
    return rover_range_rate_mps * rover_span_s - base_range_rate_mps * base_span_s;
}

// detectDopplerSlip() with the rover and the base advancing over their own
// spans. When the spans match (or the base span is unknown) this calls
// detectDopplerSlip() with the legacy arguments, so the decision is the same
// in every bit.
inline bool detectDopplerSlipWithBaseSpan(double previous_sd_phase_m,
                                          double current_sd_phase_m,
                                          double rover_doppler_hz,
                                          double base_doppler_hz,
                                          double wavelength_m,
                                          double rover_span_s,
                                          double base_span_s,
                                          double threshold_m) {
    if (!dopplerSpansDiffer(rover_span_s, base_span_s)) {
        return detectDopplerSlip(previous_sd_phase_m,
                                 current_sd_phase_m,
                                 singleDifferenceRangeRateMps(
                                     rover_doppler_hz, base_doppler_hz, wavelength_m),
                                 rover_span_s,
                                 threshold_m);
    }
    // Same input guards as detectDopplerSlip(); the spans are finite here.
    if (!std::isfinite(previous_sd_phase_m) ||
        !std::isfinite(current_sd_phase_m) ||
        !std::isfinite(threshold_m) ||
        rover_span_s <= 0.0 ||
        threshold_m <= 0.0) {
        return false;
    }
    const double observed_delta_m = current_sd_phase_m - previous_sd_phase_m;
    const double predicted_delta_m = predictedSingleDifferencePhaseChangeM(
        rover_doppler_hz, base_doppler_hz, wavelength_m, rover_span_s, base_span_s);
    return std::abs(observed_delta_m - predicted_delta_m) > threshold_m;
}

// ---------------------------------------------------------------------------
// Common-mode Doppler residual removal.
//
// Some receivers steer (or smooth) the carrier phase with the receiver clock
// but report Doppler without the clock drift, or the other way round. The
// single-difference phase then drifts away from the Doppler prediction by the
// rover-minus-base clock drift: the same number of meters per second for every
// satellite and every signal (e.g. 244 m/s, about 1282 Hz on L1, changing in
// steps as the receiver steers its clock). Every satellite fails the Doppler
// test on every epoch and the ambiguities never converge.
//
// A slip is a per-satellite event, so the per-epoch median of the residuals
// over all satellites and signals estimates the common term; the test then
// compares each residual against that median. Without the common term the
// median is close to zero and the decision is practically unchanged.
// ---------------------------------------------------------------------------

// The median needs a clean majority; with fewer residuals than this the
// common term is not estimated (0 is returned) and the plain test applies.
inline constexpr std::size_t kDopplerCommonBiasMinSamples = 4;

// Observed minus Doppler-predicted single-difference phase change (m) between
// two detector calls, i.e. the quantity detectDopplerSlipWithBaseSpan()
// compares with its threshold (before taking the absolute value). NaN when
// the inputs fail the same guards (the detector then reports no slip).
inline double dopplerSlipResidualM(double previous_sd_phase_m,
                                   double current_sd_phase_m,
                                   double rover_doppler_hz,
                                   double base_doppler_hz,
                                   double wavelength_m,
                                   double rover_span_s,
                                   double base_span_s) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(previous_sd_phase_m) ||
        !std::isfinite(current_sd_phase_m) ||
        !std::isfinite(rover_span_s) ||
        rover_span_s <= 0.0) {
        return nan;
    }
    double predicted_delta_m = 0.0;
    if (!dopplerSpansDiffer(rover_span_s, base_span_s)) {
        const double sd_range_rate_mps =
            singleDifferenceRangeRateMps(rover_doppler_hz, base_doppler_hz, wavelength_m);
        if (!std::isfinite(sd_range_rate_mps)) {
            return nan;
        }
        predicted_delta_m = sd_range_rate_mps * rover_span_s;
    } else {
        predicted_delta_m = predictedSingleDifferencePhaseChangeM(
            rover_doppler_hz, base_doppler_hz, wavelength_m, rover_span_s, base_span_s);
    }
    return (current_sd_phase_m - previous_sd_phase_m) - predicted_delta_m;
}

// Median of the finite residuals (m), or 0 when fewer than
// kDopplerCommonBiasMinSamples of them are finite.
inline double dopplerCommonBiasM(std::vector<double> residuals_m) {
    residuals_m.erase(std::remove_if(residuals_m.begin(), residuals_m.end(),
                                     [](double value) { return !std::isfinite(value); }),
                      residuals_m.end());
    if (residuals_m.size() < kDopplerCommonBiasMinSamples) {
        return 0.0;
    }
    const std::size_t mid = residuals_m.size() / 2;
    std::nth_element(residuals_m.begin(), residuals_m.begin() + mid, residuals_m.end());
    const double upper = residuals_m[mid];
    if (residuals_m.size() % 2 == 1) {
        return upper;
    }
    const double lower = *std::max_element(residuals_m.begin(), residuals_m.begin() + mid);
    return 0.5 * (lower + upper);
}

// The Doppler slip test on a residual from dopplerSlipResidualM() after the
// common term from dopplerCommonBiasM() is taken out.
inline bool detectDopplerSlipFromResidual(double residual_m,
                                          double common_bias_m,
                                          double threshold_m) {
    if (!std::isfinite(residual_m) ||
        !std::isfinite(common_bias_m) ||
        !std::isfinite(threshold_m) ||
        threshold_m <= 0.0) {
        return false;
    }
    return std::abs(residual_m - common_bias_m) > threshold_m;
}

// The common-bias test with two predictions of the same phase change: one
// with the Doppler of the current sample, one with the Doppler of the previous
// sample (NaN when unknown), each against its own common term. A slip is
// reported only when every available prediction fails: a real phase slip
// spoils both, a one-epoch Doppler error only one.
inline bool detectDopplerSlipFromResiduals(double residual_m,
                                           double common_bias_m,
                                           double previous_doppler_residual_m,
                                           double previous_doppler_common_bias_m,
                                           double threshold_m) {
    if (!detectDopplerSlipFromResidual(residual_m, common_bias_m, threshold_m)) {
        return false;
    }
    if (!std::isfinite(previous_doppler_residual_m)) {
        return true;
    }
    return detectDopplerSlipFromResidual(previous_doppler_residual_m,
                                         previous_doppler_common_bias_m, threshold_m);
}

// True when a prediction is available (finite residual and common term) and
// its residual stays within the threshold after the common term is taken out.
inline bool predictionPasses(double residual_m, double common_bias_m, double threshold_m) {
    return std::isfinite(residual_m) && std::isfinite(common_bias_m) &&
           std::isfinite(threshold_m) && threshold_m > 0.0 &&
           std::abs(residual_m - common_bias_m) <= threshold_m;
}

// Phase change (m) over this span minus the previous phase change scaled to
// it: a Doppler-free prediction for a smooth phase. Both changes and spans in
// processing order (spans of the same, non-zero sign). NaN when the previous
// change is unknown.
inline double phaseRateSlipResidualM(double phase_change_m,
                                     double span_s,
                                     double previous_phase_change_m,
                                     double previous_span_s) {
    if (!std::isfinite(phase_change_m) || !std::isfinite(span_s) ||
        !std::isfinite(previous_phase_change_m) || !std::isfinite(previous_span_s) ||
        span_s == 0.0 || previous_span_s == 0.0 || (span_s > 0.0) != (previous_span_s > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return phase_change_m - previous_phase_change_m * (span_s / previous_span_s);
}

inline double singleDifferenceCodeMinusPhaseM(double rover_code_m,
                                              double base_code_m,
                                              double rover_phase_cycles,
                                              double base_phase_cycles,
                                              double wavelength_m) {
    if (!std::isfinite(rover_code_m) ||
        !std::isfinite(base_code_m) ||
        !std::isfinite(rover_phase_cycles) ||
        !std::isfinite(base_phase_cycles) ||
        !std::isfinite(wavelength_m) ||
        wavelength_m <= 0.0) {
        return 0.0;
    }
    const double sd_code_m = rover_code_m - base_code_m;
    const double sd_phase_m = (rover_phase_cycles - base_phase_cycles) * wavelength_m;
    return sd_code_m - sd_phase_m;
}

inline bool detectCodeSlip(double previous_code_minus_phase_m,
                           double current_code_minus_phase_m,
                           double threshold_m) {
    if (!std::isfinite(previous_code_minus_phase_m) ||
        !std::isfinite(current_code_minus_phase_m) ||
        !std::isfinite(threshold_m) ||
        threshold_m <= 0.0) {
        return false;
    }
    return std::abs(current_code_minus_phase_m - previous_code_minus_phase_m) > threshold_m;
}

}  // namespace libgnss::rtk_slip_detection
