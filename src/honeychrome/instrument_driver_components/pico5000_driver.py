import ctypes
import numpy as np
from picosdk.ps5000a import ps5000a as ps
from picosdk.functions import assert_pico_ok, PICO_STATUS_LOOKUP
import threading
import time

pico_lock = threading.Lock()

from honeychrome.settings import adc_channels, magnitude_ceiling, traces_cache_dtype, n_channels_trace, n_time_points_in_event, transfer_target_repeat_time, threshold_retrieved, peak_detection_channel_retrieved, adc_scale_uv

import logging
logger = logging.getLogger(__name__)

index_channel_a = adc_channels.index('FSC')
index_channel_b = adc_channels.index('B1')
inject_signal = True
nearly_floor_uint16 = 65536*0.01
nearly_ceiling_uint16 = 65536*0.99
half_uint16 = 65536*0.5
FSC_sense = -1
FL_sense = 1

# note timebases for ps5000aRunBlock command
# 3→8 ns
# 4→16 ns
# 5→24 ns

# Ranges and coupling modes for ps5000aSetChannel command
# PS5000A_10MV    ±10    mV
# PS5000A_20MV    ±20    mV
# PS5000A_50MV    ±50    mV
# PS5000A_100MV    ±100    mV
# PS5000A_200MV    ±200    mV
# PS5000A_500MV    ±500    mV
# PS5000A_1V    ±1    V
# PS5000A_2V    ±2    V
# PS5000A_5V    ±5    V
# PS5000A_10V    ±10    V
# PS5000A_20V    ±20    V
# PS5000A_50V    ±50    V
# type = 0 (AC)
# type = 1 (DC)
# ps5000aSetChannel(handle, channel, enabled, type, range, analogOffset)

# --- PICOSCOPE CONFIG ---
SAMPLE_INTERVAL_NS = 8  # Timebase 3 (31.25 MS/s)
TIMEBASE = 3  # 8ns at 14-bit
MAX_SEGMENTS = int(1000 * transfer_target_repeat_time)  # Number of pulses to capture per "Burst"
resolution = ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_14BIT"]
auto_trig_timeout = 10 #ms
A_range = 10000
B_range = 5000
A_range_text = '10V'
B_range_text = '5V'
deltaT = SAMPLE_INTERVAL_NS * 1e-9
analysis_decimation = 64 # e.g. 1024 x 8ns --> 8 us, 64 --> 0.5 us
deltaT_analysis = deltaT * analysis_decimation
PRE_TRIGGER = 14000 # e.g. 4000 x 8ns --> 32 us
# POST_TRIGGER = 2000 # e.g. 6000, or total window 8000 --> 64 us
# TOTAL_WINDOW = PRE_TRIGGER + POST_TRIGGER
TOTAL_WINDOW = int(analysis_decimation * n_time_points_in_event * 1.1)
POST_TRIGGER = TOTAL_WINDOW - PRE_TRIGGER

status = {}
chandle = ctypes.c_int16()

# HYSTERESIS_MV = 40  # FIX 5: 2 % of the +/-1 V span, as PicoScope 7; given in mV so it doesn't grow on the +/-10 V range
hyst_proportion = 0.3 # of threshold
pw_time = 3_000 # us
READY_TIMEOUT_S = 0.25  # FIX 6: longest wait for a capture before giving up (the lock is held meanwhile)

# PS5000A_THRESHOLD_DIRECTION values (ps5000aApi.h)
RISING, FALLING, RISING_LOWER, FALLING_LOWER = 2, 3, 7, 8

# FIX 8: picosdk declares PS5000A_CONDITION as (int32 source, int16 condition): 6 bytes. In ps5000aApi.h both
# fields are enums, so the driver reads 8-byte elements. One condition still works (the 2 missing bytes happen
# to be zero), but in an array every element after the first is misaligned: "channel AND PULSE_WIDTH_SOURCE"
# then arrives as source 0x11000 and the driver answers PICO_INVALID_CHANNEL (seen on a 5442B, Windows and Linux).
class PS5000A_CONDITION(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("source", ctypes.c_int32), ("condition", ctypes.c_int32)]


assert ctypes.sizeof(PS5000A_CONDITION) == 8

# inject test signal with AWG
def generate_test_signal():
    AWG_SIZE = 16384
    # WIDTHS_US = [5, 10, 20, 40]
    # AMPS_MV = [-50, -100, -200]
    WIDTHS_US = [10]
    AMPS_MV = [-150, -200]
    DC_LEVEL_MV = 200

    # Total time for the whole buffer to represent (e.g., 1.2 ms)
    TOTAL_PERIOD_US = 1200

    x = np.linspace(0, TOTAL_PERIOD_US, AWG_SIZE)
    buffer_full = np.zeros(AWG_SIZE)
    buffer_full = buffer_full + DC_LEVEL_MV / 200.0

    # Generate all 12 combinations
    current_pos_us = 50  # Start with a 50us offset
    spacing_us = TOTAL_PERIOD_US / (len(WIDTHS_US) + len(AMPS_MV) + 1)   # Space between peaks

    for w in WIDTHS_US:
        for a in AMPS_MV:
            # a is in mV. Normalize to 0.0 - 1.0 (Assume 2V AWG Range)
            norm_amp = a / 200.0  # Scaling relative to the 200mV max requested

            # Sigma for Gaussian: FWHM = 2.355 * sigma
            sigma = w / 2.355

            # Add peak to buffer
            peak = norm_amp * np.exp(-((x - current_pos_us) ** 2) / (2 * sigma ** 2))
            buffer_full += peak

            current_pos_us += spacing_us + w

    # Final scaling to 16-bit signed Int for the DAC
    # We scale so that 1.0 in our buffer equals the pkToPk voltage in SetSigGen
    awg_buffer = (np.clip(buffer_full, -1, 1) * 32767).astype(np.int16)

    # Convert frequency to Delta Phase (Helper logic)
    # Note: 5442B AWG update rate is 200 MHz
    awg_update_rate = 200_000_000
    frequency = 1.0 / (TOTAL_PERIOD_US * 1e-6)  # FIX 7: us -> s is 1e-6 (1e-2 made the buffer repeat every 12 s, peaks ~100 ms wide)
    delta_phase = int((frequency * AWG_SIZE * 4294967296.0) / awg_update_rate)
    return awg_buffer, delta_phase


from scipy import signal
sos_butter = signal.butter(4, 1.25e6, fs=1e9 / SAMPLE_INTERVAL_NS, output='sos')
def filter_and_decimate(trace):
    trace = signal.sosfiltfilt(sos_butter, trace)
    trace = trace[::analysis_decimation]
    trace = trace[:n_time_points_in_event]

    return trace


class Pico5000_Device:
    """
    Device driver must provide the following methods:
        find_and_connect_to_device
            no arguments
            return status, message
        disconnect
            no arguments
            no return
        initialise
            no arguments
            return status, message
        start_acquisition
            no arguments
            return status, message
        stop_acquisition
            no arguments
            return status, message
        get_state
            argument: list of parameters to get, if list is empty gets everything
            return status, message (where message is dict of parameters)
        set_state
            argument: dict of parameters to set
            return status, message
        flush_sip
            no arguments
            return status, message
        backflush_sip
            no arguments
            return status, message
        read_out_traces
            no arguments
            returns blob of traces
    """
    def __init__(self):
        self.buffer_list_a = []
        self.buffer_list_b = []
        self.name = 'Pico5000'
        self.threshold = threshold_retrieved # mV
        self.peak_detection_channel = peak_detection_channel_retrieved # should be FSC or B1
        self.baseline = 0

    def find_and_connect_to_device(self):
        # 1. Open and Power
        res = ps.ps5000aOpenUnit(ctypes.byref(chandle), None, resolution)
        error_name = PICO_STATUS_LOOKUP.get(res, "UNKNOWN")

        if res == 0:
            print(f"Connected! Handle: {chandle.value}")
        elif "POWER" in error_name or res == 284:
            status["changePower"] = ps.ps5000aChangePowerSource(chandle, res)
            assert_pico_ok(status["changePower"])
            print("Power switched to USB.")
        elif res == 3:  # PICO_NOT_FOUND
            raise RuntimeError('No Picoscope found')
        else:
            assert_pico_ok(res)

        # 2. Setup Channels & Trigger and Memory
        # Split the scope's internal RAM into 1000 slots
        nMaxSamples = ctypes.c_int32()
        status["memorySegments"] = ps.ps5000aMemorySegments(chandle, MAX_SEGMENTS, ctypes.byref(nMaxSamples))
        assert_pico_ok(status["memorySegments"])

        # Set number of captures to perform per RunBlock call
        status["setNoCaptures"] = ps.ps5000aSetNoOfCaptures(chandle, MAX_SEGMENTS)
        assert_pico_ok(status["setNoCaptures"])

        range_A = ps.PS5000A_RANGE[f"PS5000A_{A_range_text}"]
        range_B = ps.PS5000A_RANGE[f"PS5000A_{B_range_text}"]
        ps.ps5000aSetChannel(chandle, 0, 1, 1, range_A, 0.0)
        ps.ps5000aSetChannel(chandle, 1, 1, 1, range_B, 0.0)

        # 0 = Channel A, 1 = Channel B
        # Bandwidth Limit: 0 = Full, 1 = 20 MHz
        status["bwA"] = ps.ps5000aSetBandwidthFilter(chandle, 0, 1)
        status["bwB"] = ps.ps5000aSetBandwidthFilter(chandle, 1, 1)
        assert_pico_ok(status["bwA"])
        assert_pico_ok(status["bwB"])

        self.max_adc = ctypes.c_int16()
        ps.ps5000aMaximumValue(chandle, ctypes.byref(self.max_adc))

        self.set_pico_trigger(init=True)

        # Rapid Transfer Buffers
        # We create a list of buffers (one for each segment)
        # We use a list of ctypes arrays to hold the raw ADC data
        for i in range(MAX_SEGMENTS):
            # Create buffers for this specific segment
            buf_a = (ctypes.c_int16 * TOTAL_WINDOW)()
            buf_b = (ctypes.c_int16 * TOTAL_WINDOW)()

            # Tell the driver where to put data for segment 'i'
            # Channel A is 0, Channel B is 1
            ps.ps5000aSetDataBuffer(chandle, 0, ctypes.byref(buf_a), TOTAL_WINDOW, i, 0)
            ps.ps5000aSetDataBuffer(chandle, 1, ctypes.byref(buf_b), TOTAL_WINDOW, i, 0)

            self.buffer_list_a.append(buf_a)
            self.buffer_list_b.append(buf_b)

        self.initialised = False
        return 'OK', 'Picoscope 5000-series instrument connected'

    def disconnect(self):
        ps.ps5000aStop(chandle)
        ps.ps5000aCloseUnit(chandle)

    def set_pico_trigger(self, init=False):
        """Pulse-width trigger matching PicoScope 7:
        Positive pulse, Greater than 3 us, threshold 100 mV, hysteresis 2 % of full scale.

        How the PS5000A pulse-width trigger works:
          * The PWQ (pulse width qualifier) direction is the edge that STARTS the pulse-width counter.
          * The trigger direction is the edge that ENDS the pulse; the scope fires there,
            but only if the counter is past the limit.
          * Each channel has an upper and a lower threshold. The level trigger and the PWQ
            must not share one, so the PWQ uses the *_LOWER directions and thresholdLower
            is set to the same level.
        """
        with pico_lock:
            if self.peak_detection_channel == 'FSC':
                channel_range = A_range
                threshold_adc = int(((self.baseline + FSC_sense * self.threshold) / A_range) * self.max_adc.value)
                trigger_channel = ps.PS5000A_CHANNEL["PS5000A_CHANNEL_A"]
                positive_pulse = (FSC_sense != -1)
            else:
                channel_range = B_range
                threshold_adc = int(((self.baseline + FL_sense * self.threshold) / B_range) * self.max_adc.value)
                trigger_channel = ps.PS5000A_CHANNEL["PS5000A_CHANNEL_B"]
                positive_pulse = (FL_sense != -1)

            # FIX 5: hysteresis in mV on this channel's range (0.04 * max_adc was 40 mV on B's +/-1 V
            # but 400 mV on A's +/-10 V, four times the 100 mV threshold)
            # hysteresis_adc = max(1, int(HYSTERESIS_MV / channel_range * self.max_adc.value))
            hysteresis_adc = int(hyst_proportion * self.threshold / channel_range * self.max_adc.value)

            # Both thresholds at the same level: upper is used by the trigger, lower by the PWQ
            props = ps.PS5000A_TRIGGER_CHANNEL_PROPERTIES_V2(thresholdUpper=threshold_adc, thresholdUpperHysteresis=hysteresis_adc, thresholdLower=threshold_adc, thresholdLowerHysteresis=hysteresis_adc, channel=trigger_channel)
            # FIX 3: the V2 call takes 4 arguments; the auto-trigger time passed as a 5th was ignored.
            # It has its own call, in microseconds (auto_trig_timeout is in ms)
            status["setTriggerChannelPropertiesV2"] = ps.ps5000aSetTriggerChannelPropertiesV2(chandle, ctypes.byref(props), 1, 0)
            assert_pico_ok(status["setTriggerChannelPropertiesV2"])
            status["setAutoTrigger"] = ps.ps5000aSetAutoTriggerMicroSeconds(chandle, auto_trig_timeout * 1000)
            assert_pico_ok(status["setAutoTrigger"])

            if init:
                clear, add = 1, 2
                TRUE = ps.PS5000A_TRIGGER_STATE["PS5000A_CONDITION_TRUE"]
                # TD = ps.PS5000A_THRESHOLD_DIRECTION  # if a *_LOWER key is missing: RISING_LOWER=7, FALLING_LOWER=8
                LEVEL = ps.PS5000A_THRESHOLD_MODE["PS5000A_LEVEL"]

                timeIntervalns = ctypes.c_float()
                returnedMaxSamples = ctypes.c_int32()
                status["getTimebase2"] = ps.ps5000aGetTimebase2(chandle, TIMEBASE, TOTAL_WINDOW, ctypes.byref(timeIntervalns), ctypes.byref(returnedMaxSamples), 0)
                assert_pico_ok(status["getTimebase2"])
                logger.info(f'[Pico5000Driver] timeIntervalns = {timeIntervalns.value}')

                # FIX 2: trigger = channel event AND pulse-width qualifier, both in one AND group.
                # The qualifier alone fires part-way through pulses, and on pulses shorter than the limit
                # (seen on a 5244A: 2.5 us pulses fired a "> 3 us" trigger every time)
                conditions = (PS5000A_CONDITION * 2)(PS5000A_CONDITION(trigger_channel, TRUE), PS5000A_CONDITION(ps.PS5000A_CHANNEL["PS5000A_PULSE_WIDTH_SOURCE"], TRUE))  # FIX 8: 8-byte elements
                status["setTriggerChannelConditionsV2"] = ps.ps5000aSetTriggerChannelConditionsV2(chandle, conditions, 2, clear | add)
                assert_pico_ok(status["setTriggerChannelConditionsV2"])

                # Positive pulse: counter starts on RISING (lower threshold), fires on FALLING (upper)
                # Negative pulse: counter starts on FALLING (lower threshold), fires on RISING (upper)
                # FIX 1: 8,7 / 7,8 were FALLING_LOWER/RISING_LOWER, so both edges used the lower threshold
                # and RunBlock answered PICO_TRIGGER_ERROR. The trigger must use the upper one
                if positive_pulse:
                    trig_dir, pwq_dir = FALLING, RISING_LOWER
                else:
                    trig_dir, pwq_dir = RISING, FALLING_LOWER

                trigger_direction = ps.PS5000A_DIRECTION(trigger_channel, trig_dir, LEVEL)
                status["setTriggerChannelDirections"] = ps.ps5000aSetTriggerChannelDirectionsV2(chandle, ctypes.byref(trigger_direction), 1)
                assert_pico_ok(status["setTriggerChannelDirections"])

                # --- Pulse width qualifier ---
                pwq_condition = PS5000A_CONDITION(trigger_channel, TRUE)  # FIX 8
                status["setPWQualifierConditions"] = ps.ps5000aSetPulseWidthQualifierConditions(chandle, ctypes.byref(pwq_condition), 1, clear | add)
                assert_pico_ok(status["setPWQualifierConditions"])

                pwq_direction = ps.PS5000A_DIRECTION(trigger_channel, pwq_dir, LEVEL)
                status["setPWQualifierDirections"] = ps.ps5000aSetPulseWidthQualifierDirections(chandle, ctypes.byref(pwq_direction), 1)
                assert_pico_ok(status["setPWQualifierDirections"])

                # Width is counted in sample intervals of the current timebase
                min_pulse_width_samples = int(round(pw_time / timeIntervalns.value))  # 3 us
                status["setPWQualifierProperties"] = ps.ps5000aSetPulseWidthQualifierProperties(chandle, min_pulse_width_samples, min_pulse_width_samples, 2)  # PW_TYPE_GREATER_THAN
                assert_pico_ok(status["setPWQualifierProperties"])

            logger.info(f'[Pico5000Driver] setting trigger {self.peak_detection_channel}: '
                        f'baseline {self.baseline}, threshold {self.threshold}, '
                        f'threshold_adc {threshold_adc}, hysteresis_adc {hysteresis_adc}')


        # with pico_lock:
        #     if self.peak_detection_channel == 'FSC':
        #         threshold_adc = int(((self.baseline + FSC_sense*self.threshold) / A_range) * self.max_adc.value)
        #         # hysteresis_adc = int(0.1 * self.threshold / A_range * self.max_adc.value)
        #         hysteresis_adc = int(0.02 / A_range * self.max_adc.value)
        #         trigger_channel = 0
        #         direction = 1 if FSC_sense == -1 else 0
        #     else:
        #         threshold_adc = int(((self.baseline + self.threshold) / B_range) * self.max_adc.value)
        #         # hysteresis_adc = int(0.1 * self.threshold / B_range * self.max_adc.value)
        #         hysteresis_adc = int(0.02 / B_range * self.max_adc.value)
        #         trigger_channel = 1
        #         direction = 0
        #
        #     # simple trigger
        #     # ps.ps5000aSetSimpleTrigger(chandle, 1, trigger_channel, threshold_adc, direction, 0, auto_trig_timeout)
        #     # return
        #
        #     new_trigger_props = ps.PS5000A_TRIGGER_CHANNEL_PROPERTIES_V2(thresholdUpper=threshold_adc, thresholdUpperHysteresis=hysteresis_adc, thresholdLower=0, thresholdLowerHysteresis=hysteresis_adc, channel=trigger_channel)
        #     status["setTriggerChannelPropertiesV2"] = ps.ps5000aSetTriggerChannelPropertiesV2(chandle, ctypes.byref(new_trigger_props), 1, 0, auto_trig_timeout)
        #     assert_pico_ok(status["setTriggerChannelPropertiesV2"])
        #
        #     if init:
        #         clear = 1
        #         add = 2
        #
        #         timeIntervalns = ctypes.c_float()
        #         returnedMaxSamples = ctypes.c_int32()
        #         status["getTimebase2"] = ps.ps5000aGetTimebase2(chandle, TIMEBASE, TOTAL_WINDOW, ctypes.byref(timeIntervalns), ctypes.byref(returnedMaxSamples), 0)
        #         assert_pico_ok(status["getTimebase2"])
        #         logger.info(f'[Pico5000Driver] timeIntervalns = {timeIntervalns.value}')
        #
        #         ### set up complex trigger (pulse window with hysteresis)
        #         # trigger_condition = ps.PS5000A_CONDITION(trigger_channel, ps.PS5000A_TRIGGER_STATE["PS5000A_CONDITION_TRUE"])
        #         trigger_condition = ps.PS5000A_CONDITION(ps.PS5000A_CHANNEL["PS5000A_PULSE_WIDTH_SOURCE"], ps.PS5000A_TRIGGER_STATE["PS5000A_CONDITION_TRUE"])
        #         status["setTriggerChannelConditionsV2"] = ps.ps5000aSetTriggerChannelConditionsV2(chandle, ctypes.byref(trigger_condition), 1, (clear | add))
        #         assert_pico_ok(status["setTriggerChannelConditionsV2"])
        #
        #         direction_map = {0: ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_RISING"], 1: ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_FALLING"]}
        #         trigger_direction = ps.PS5000A_DIRECTION(trigger_channel, direction_map.get(direction), ps.PS5000A_THRESHOLD_MODE["PS5000A_LEVEL"])
        #         # trigger_direction = ps.PS5000A_DIRECTION(trigger_channel, ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_OUTSIDE"], ps.PS5000A_THRESHOLD_MODE["PS5000A_WINDOW"])
        #         status["setTriggerChannelDirections"] = ps.ps5000aSetTriggerChannelDirectionsV2(chandle, ctypes.byref(trigger_direction), 1)
        #         assert_pico_ok(status["setTriggerChannelDirections"])
        #
        #         # --- Configure the Pulse Width Qualifier ---
        #         # Define the minimum pulse width in sample counts (or use a time-based function)
        #         pwq_conditions = ps.PS5000A_CONDITION(trigger_channel, ps.PS5000A_TRIGGER_STATE["PS5000A_CONDITION_TRUE"])
        #         status["setPWQualifierConditions"] = ps.ps5000aSetPulseWidthQualifierConditions(chandle, ctypes.byref(pwq_conditions), 1, add)
        #         assert_pico_ok(status["setPWQualifierConditions"])
        #
        #         min_pulse_width_samples = 15_000//8  # 8ns units in timebase 3
        #         status["setPWQualifierProperties"] = ps.ps5000aSetPulseWidthQualifierProperties(chandle, min_pulse_width_samples, min_pulse_width_samples, 2) # PS5000A_PW_TYPE_GREATER_THAN = 2
        #         assert_pico_ok(status["setPWQualifierProperties"])
        #
        #         # pulse width directions
        #         pwq_direction_map = {1: ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_RISING"], 0: ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_FALLING"]}
        #         pwq_direction = ps.PS5000A_DIRECTION(trigger_channel, pwq_direction_map.get(direction), ps.PS5000A_THRESHOLD_MODE["PS5000A_LEVEL"])
        #         # pwq_direction = ps.PS5000A_DIRECTION(trigger_channel, ps.PS5000A_THRESHOLD_DIRECTION["PS5000A_ENTER"], ps.PS5000A_THRESHOLD_MODE["PS5000A_WINDOW"])
        #
        #         status["setPWQualifierDirections"] = ps.ps5000aSetPulseWidthQualifierDirections(chandle, ctypes.byref(pwq_direction), 1)
        #         assert_pico_ok(status["setPWQualifierDirections"])
        #
        #     logger.info(f'[Pico5000Driver] setting trigger {self.peak_detection_channel}: baseline {self.baseline} mV, threshold {self.threshold} (mV)')

    def initialise(self):
        # start arb sig generator
        if inject_signal:
            awg_buffer, delta_phase = generate_test_signal()
            status["setSigGen"] = ps.ps5000aSetSigGenArbitrary(chandle, 0,  # Offset (uV)
                400000,  # PkToPk (uV) -> 400mV (covers our 200mV peaks + headroom)
                delta_phase,  # startDeltaPhase
                delta_phase,  # stopDeltaPhase
                0, 0, awg_buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), len(awg_buffer), 0, 0, 0, 0, 0, 0, 0, 0)

        if not self.initialised:
            self.initialised = True
            return 'OK', 'Picoscope 5000-series initialised'
        else:
            self.initialised = False
            return 'OK', 'Picoscope 5000-series on standby'


    def start_acquisition(self):
        return 'OK', 'Picoscope 5000-series started acquisition'

    def stop_acquisition(self):
        return 'OK', 'Picoscope 5000-series stopped acquisition'

    def set_state(self, dict_of_parameter_value):
        message = {}
        for parameter, value in dict_of_parameter_value.items():

            if parameter == 'trigger':
                if 'threshold' in value:
                    self.threshold = value['threshold'] # mV
                    logger.info(f'[Pico5000Driver] set threshold {self.threshold} mV')

                if 'peak_detection_channel' in value:
                    self.peak_detection_channel = value['peak_detection_channel']  # should be FSC or B1
                    if self.peak_detection_channel in ['FSC', 'B1']:
                        logger.info(f'[Pico5000Driver] set peak detection channel {self.peak_detection_channel}')
                    else:
                        logger.info(f'[Pico5000Driver] incorrect peak detection channel {self.peak_detection_channel}, should by FSC or B1')

                self.set_pico_trigger(init=True)
                message['trigger'] = value

            if parameter == 'oscilloscope_trace':
                trace = value
                baselines = trace['baselines']
                if baselines is not None:
                    baseline = baselines[adc_channels.index(self.peak_detection_channel)]
                    baseline = baseline/adc_scale_uv
                    if not np.isnan(baseline):
                        old_baseline = self.baseline
                        if self.peak_detection_channel == 'FSC':
                            new_baseline = (nearly_ceiling_uint16 + FSC_sense * baseline) * adc_scale_uv/1000
                        else:
                            new_baseline = (baseline - nearly_floor_uint16) * adc_scale_uv/1000

                        if abs(old_baseline - new_baseline) > self.threshold * 0.2:
                            self.baseline = new_baseline  # FIX 4: set the baseline first; the trigger was one baseline behind
                            self.set_pico_trigger()

                        message['trigger_set'] = self.baseline


        return 'OK', message

    def get_state(self, list_of_parameters):
        message = {}
        if 'check_connection' in list_of_parameters:
            message['check_connection'] = 'connected'

        # return 'OK', {parameter:None for parameter in list_of_parameters}
        return 'OK', message

    def set_sample_flow_rate(self, data):
        return 'OK', 'Picoscope 5000-series doesn''t control sample pump'

    def flush_sip(self):
        return 'OK', 'Picoscope 5000-series doesn''t control flush'

    def backflush_sip(self):
        return 'OK', 'Picoscope 5000-series doesn''t control backflush'

    def read_out_traces(self):
        with pico_lock:
            # Start capturing MAX_SEGMENTS
            # FIX 6: check RunBlock (a trigger the scope refuses shows up here, as PICO_TRIGGER_ERROR) and
            # don't wait for ever: the loop holds pico_lock, so set_state() was locked out too
            status["runBlock"] = ps.ps5000aRunBlock(chandle, PRE_TRIGGER, POST_TRIGGER, TIMEBASE, None, 0, None, None)
            assert_pico_ok(status["runBlock"])

            ready = ctypes.c_int16(0)
            give_up = time.monotonic() + READY_TIMEOUT_S
            while ready.value == 0:
                ps.ps5000aIsReady(chandle, ctypes.byref(ready))
                if ready.value == 0:
                    if time.monotonic() > give_up:
                        ps.ps5000aStop(chandle)
                        raise TimeoutError(f'[Pico5000Driver] no capture within {READY_TIMEOUT_S} s (no qualifying pulses?)')
                    time.sleep(0.001)

            # Bulk Transfer
            overflow = (ctypes.c_int16 * MAX_SEGMENTS)()
            status["getValuesBulk"] = ps.ps5000aGetValuesBulk(chandle, ctypes.byref(ctypes.c_uint32(TOTAL_WINDOW)), 0, MAX_SEGMENTS - 1, 1, 0, ctypes.byref(overflow))
            assert_pico_ok(status["getValuesBulk"])

            # Get traces
            # Convert to Numpy Arrays (float32)
            # Using np.frombuffer is the fastest way to cast ctypes to numpy
            traces_a = np.array([np.frombuffer(b, dtype=np.int16) for b in self.buffer_list_a], dtype=np.float32)/self.max_adc*A_range*1000/adc_scale_uv
            traces_b = np.array([np.frombuffer(b, dtype=np.int16) for b in self.buffer_list_b], dtype=np.float32)/self.max_adc*B_range*1000/adc_scale_uv

            N = len(traces_a)
            traces = np.zeros((N, n_channels_trace, n_time_points_in_event), dtype=np.uint16)
            for n in range(N):
                if FSC_sense == -1:
                    traces[n, index_channel_a, :] = nearly_ceiling_uint16 - filter_and_decimate(traces_a[n])
                else:
                    traces[n, index_channel_a, :] = filter_and_decimate(traces_a[n]) + nearly_floor_uint16

                if FL_sense == -1:
                    traces[n, index_channel_b, :] = nearly_ceiling_uint16 - filter_and_decimate(traces_b[n])
                else:
                    traces[n, index_channel_b, :] = filter_and_decimate(traces_b[n]) + nearly_floor_uint16

            blob_of_traces_as_array = traces.reshape(-1)
            return blob_of_traces_as_array

if __name__ == '__main__':
    awg_buffer, delta_phase = generate_test_signal()

    pico_device = Pico5000_Device()
    pico_device.find_and_connect_to_device()
    pico_device.initialise()
    pico_device.start_acquisition()
    blob = pico_device.read_out_traces()
    traces = blob.reshape((-1, n_channels_trace, n_time_points_in_event))

    pico_device.disconnect()

    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(3)
    ax[0].plot(awg_buffer)
    ax[0].set_title('AWG buffer')
    ax[1].plot(traces[:,index_channel_a,:].T)
    ax[1].set_title('FSC')
    ax[2].plot(traces[:,index_channel_b,:].T)
    ax[2].set_title('B1')
    plt.show()

