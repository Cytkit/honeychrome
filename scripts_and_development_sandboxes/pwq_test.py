"""PS5000A pulse-width trigger test, straight on ps5000a.dll (no picosdk package needed).

Part 1 (API): tries each way of setting up a positive pulse-width trigger and prints every call's
status, to find what makes "channel AND PULSE_WIDTH_SOURCE" give PICO_INVALID_CHANNEL.
Part 2 (behaviour): the scope's own generator makes 0..300 mV square pulses; the trigger
(100 mV, 2 % hysteresis, > 3 us) must fire on pulses longer than 3 us, at their falling edge,
and never on shorter ones.

Part 1 runs on channels A and B whatever is connected; part 2 needs the scope's own generator
output wired to the channel named on the command line. Close PicoScope 7 first (it holds the scope).
The generator is only ever set to 0..300 mV, and switched off at the end.

Usage:  Windows: py pwq_test.py [A|B]        Linux: python3 pwq_test.py [A|B]     (default B)
Needs only Python and Pico's driver (ps5000a.dll, or /opt/picoscope/lib/libps5000a.so on Linux).
"""
import ctypes as C
import os
import sys
import time

if os.name == "nt":
    for d in (r"C:\Program Files\Pico Technology\SDK\lib", r"C:\Program Files\Pico Technology\PicoScope 7 T&M Stable"):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    ps = C.WinDLL("ps5000a.dll")
else:                                                           # Linux: Pico's libps5000a package
    ps = C.CDLL("/opt/picoscope/lib/libps5000a.so")

# --- Constants (ps5000aApi.h) ---
CH = {"A": 0, "B": 1}
PULSE_WIDTH_SOURCE = 0x10000000
CLEAR, ADD = 1, 2
TRUE = 1
RISING, FALLING, RISING_LOWER, FALLING_LOWER = 2, 3, 7, 8
LEVEL = 0
PW_GREATER = 2
RANGE_1V = 6
DC = 1
RES = {"8": 0, "12": 1, "14": 2, "15": 3, "16": 4}
SQUARE = 1
STATUS = {0: "OK", 0x10: "INVALID_CHANNEL", 0x11A: "POWER_SUPPLY_NOT_CONNECTED", 0x11E: "USB3_DEVICE_NON_USB3_PORT",
          0x16: "INVALID_TRIGGER_CHANNEL", 0x17: "INVALID_CONDITION_CHANNEL", 0x14: "INVALID_TIMEBASE",
          0x41: "TRIGGER_ERROR", 0x3: "NOT_FOUND", 0x13: "INVALID_PARAMETER"}


class Condition(C.Structure):
    _pack_ = 1
    _fields_ = [("source", C.c_int32), ("condition", C.c_int32)]


class Direction(C.Structure):
    _pack_ = 1
    _fields_ = [("source", C.c_int32), ("direction", C.c_int32), ("mode", C.c_int32)]


class Properties(C.Structure):
    _pack_ = 1
    _fields_ = [("thresholdUpper", C.c_int16), ("thresholdUpperHysteresis", C.c_uint16),
                ("thresholdLower", C.c_int16), ("thresholdLowerHysteresis", C.c_uint16), ("channel", C.c_int32)]


def name(st):
    return f"{st:#x} {STATUS.get(st, '')}".strip()


def info(handle, what):
    buf = C.create_string_buffer(80)
    need = C.c_int16()
    ps.ps5000aGetUnitInfo(handle, buf, 80, C.byref(need), what)
    return buf.value.decode(errors="replace")


def open_unit(resolution):
    handle = C.c_int16()
    st = ps.ps5000aOpenUnit(C.byref(handle), None, RES[resolution])
    if st in (0x11A, 0x11E):
        st = ps.ps5000aChangePowerSource(handle, st)
    if st != 0:
        sys.exit(f"Cannot open a 5000A: {name(st)}")
    return handle


def channels(handle, enabled):
    for letter, number in CH.items():
        on = 1 if letter in enabled else 0
        ps.ps5000aSetChannel(handle, number, on, DC, RANGE_1V, C.c_float(0.0))


def first_timebase(handle, at_least_ns, samples):
    interval = C.c_float()
    most = C.c_int32()
    for tb in range(0, 64):
        if ps.ps5000aGetTimebase2(handle, tb, samples, C.byref(interval), C.byref(most), 0) == 0 and interval.value >= at_least_ns:
            return tb, interval.value
    sys.exit("No timebase")


class Setup:
    """One way of building the trigger; the call order and directions are the variables."""

    def __init__(self, handle, channel, max_adc, interval_ns):
        self.h = handle
        self.ch = CH[channel]
        level = int(0.100 / 1.0 * max_adc)                      # 100 mV on +/-1 V
        self.hyst = int(0.04 * max_adc)                         # 2 % of the 2 V span = 40 mV
        self.level = level
        self.width = int(round(3000.0 / interval_ns))           # 3 us in sample intervals
        self.log = []

    def call(self, what, st):
        self.log.append(f"{what}={name(st)}")
        return st

    def properties(self):
        p = Properties(self.level, self.hyst, self.level, self.hyst, self.ch)
        self.call("props", ps.ps5000aSetTriggerChannelPropertiesV2(self.h, C.byref(p), 1, 0))
        self.call("auto", ps.ps5000aSetAutoTriggerMicroSeconds(self.h, C.c_uint64(0)))

    def conditions(self, pair):
        if pair:
            arr = (Condition * 2)(Condition(self.ch, TRUE), Condition(PULSE_WIDTH_SOURCE, TRUE))
            self.call("cond[ch&pws]", ps.ps5000aSetTriggerChannelConditionsV2(self.h, arr, 2, CLEAR | ADD))
        else:
            c = Condition(PULSE_WIDTH_SOURCE, TRUE)
            self.call("cond[pws]", ps.ps5000aSetTriggerChannelConditionsV2(self.h, C.byref(c), 1, CLEAR | ADD))

    def directions(self, trig):
        d = Direction(self.ch, trig, LEVEL)
        self.call("dir", ps.ps5000aSetTriggerChannelDirectionsV2(self.h, C.byref(d), 1))

    def pwq_props(self):
        self.call("pwqProps", ps.ps5000aSetPulseWidthQualifierProperties(self.h, self.width, self.width, PW_GREATER))

    def pwq_conditions(self):
        c = Condition(self.ch, TRUE)
        self.call("pwqCond", ps.ps5000aSetPulseWidthQualifierConditions(self.h, C.byref(c), 1, CLEAR | ADD))

    def pwq_directions(self, start):
        d = Direction(self.ch, start, LEVEL)
        self.call("pwqDir", ps.ps5000aSetPulseWidthQualifierDirections(self.h, C.byref(d), 1))


SCHEMES = {
    "ours: pwq RISING, trig FALLING_LOWER": (FALLING_LOWER, RISING),
    "chat: pwq RISING_LOWER, trig FALLING": (FALLING, RISING_LOWER),
}
ORDERS = {
    # Instrument Control's order (the guides'): conditions, directions, properties, then the qualifier
    "app order": lambda s, trig, start, pair: (s.conditions(pair), s.directions(trig), s.properties(),
                                               s.pwq_props(), s.pwq_conditions(), s.pwq_directions(start)),
    # The colleague's order: properties first, qualifier properties last
    "colleague order": lambda s, trig, start, pair: (s.properties(), s.conditions(pair), s.directions(trig),
                                                     s.pwq_conditions(), s.pwq_directions(start), s.pwq_props()),
}


def clear_trigger(handle):
    ps.ps5000aSetTriggerChannelConditionsV2(handle, None, 0, CLEAR)
    ps.ps5000aSetPulseWidthQualifierConditions(handle, None, 0, CLEAR)
    ps.ps5000aSetPulseWidthQualifierProperties(handle, 0, 0, 0)


def capture(handle, tb, pre, post, channel, wait_s=1.0):
    """Normal mode: None if nothing triggered, else the samples (pre-trigger samples first)."""
    indisposed = C.c_int32()
    st = ps.ps5000aRunBlock(handle, pre, post, tb, C.byref(indisposed), 0, None, None)
    if st != 0:
        return f"RunBlock {name(st)}"
    ready = C.c_int16(0)
    end = time.time() + wait_s
    while time.time() < end:
        ps.ps5000aIsReady(handle, C.byref(ready))
        if ready.value:
            break
        time.sleep(0.005)
    if not ready.value:
        ps.ps5000aStop(handle)
        return None
    n = pre + post
    buf = (C.c_int16 * n)()
    ps.ps5000aSetDataBuffer(handle, CH[channel], buf, n, 0, 0)
    got = C.c_uint32(n)
    over = C.c_int16()
    st = ps.ps5000aGetValues(handle, 0, C.byref(got), 1, 0, 0, C.byref(over))
    if st != 0:
        return f"GetValues {name(st)}"
    return list(buf)


def part1(channel):
    print("\n=== Part 1: which setups the driver accepts ===")
    for res in ("8", "12", "14", "15", "16"):
        handle = open_unit(res)
        channels(handle, channel)
        max_adc = C.c_int16()
        ps.ps5000aMaximumValue(handle, C.byref(max_adc))
        tb, interval = first_timebase(handle, 8.0, 4000)
        for order_name, order in ORDERS.items():
            for scheme_name, (trig, start) in SCHEMES.items():
                for pair in (True, False):
                    clear_trigger(handle)
                    s = Setup(handle, channel, max_adc.value, interval)
                    order(s, trig, start, pair)
                    ok = all(item.endswith("=0x0 OK") for item in s.log)
                    print(f"{res:>2}-bit ch {channel} | {order_name:15} | {scheme_name:38} | {'pair' if pair else 'pws only':8} | "
                          f"{'all OK' if ok else ' '.join(i for i in s.log if not i.endswith('OK'))}")
        ps.ps5000aCloseUnit(handle)


def part2(channel):
    print("\n=== Part 2: does it fire where PicoScope 7 does? ===")
    handle = open_unit("8")
    print(f"Scope {info(handle, 3)} {info(handle, 4)}, driver {info(handle, 0)}")
    channels(handle, channel)
    max_adc = C.c_int16()
    ps.ps5000aMaximumValue(handle, C.byref(max_adc))
    tb, interval = first_timebase(handle, 8.0, 8000)
    print(f"timebase {tb}: {interval} ns a sample; 3 us = {round(3000 / interval)} samples")
    pre, post = 4000, 4000
    for order_name, order in ORDERS.items():
        for scheme_name, (trig, start) in SCHEMES.items():
            for pair in (True, False):
                clear_trigger(handle)
                s = Setup(handle, channel, max_adc.value, interval)
                order(s, trig, start, pair)
                if not all(item.endswith("=0x0 OK") for item in s.log):
                    print(f"{order_name} | {scheme_name} | {'pair' if pair else 'pws only'}: setup refused, skipped")
                    continue
                print(f"{order_name} | {scheme_name} | {'pair' if pair else 'pws only'}:")
                for high_us in (5.0, 3.5, 2.5, 1.0):
                    freq = 1e6 / (2 * high_us)
                    ps.ps5000aSetSigGenBuiltInV2(handle, 150000, 300000, SQUARE, C.c_double(freq), C.c_double(freq),
                                                 C.c_double(0), C.c_double(0), 0, 0, 0, 0, 0, 0, 0)
                    time.sleep(0.1)
                    fired = 0
                    edges = {}
                    tries = 5
                    for _ in range(tries):
                        data = capture(handle, tb, pre, post, channel)
                        if isinstance(data, str):
                            print("   ", data)
                            break
                        if data is None:
                            continue
                        fired += 1
                        before = sum(data[pre - 20:pre - 5]) / 15 / max_adc.value * 1000
                        after = sum(data[pre + 5:pre + 20]) / 15 / max_adc.value * 1000
                        edge = "falling" if before > after + 50 else "rising" if after > before + 50 else "flat"
                        edges[edge] = edges.get(edge, 0) + 1
                    want = high_us > 3.0
                    verdict = "right" if (fired == tries if want else fired == 0) else "WRONG"
                    print(f"   pulses {high_us:3} us: fired {fired}/{tries} at {edges or '-'}  (should {'fire' if want else 'not fire'}) {verdict}")
    ps.ps5000aSetSigGenBuiltInV2(handle, 0, 0, SQUARE, C.c_double(1000), C.c_double(1000), C.c_double(0), C.c_double(0),
                                 0, 0, 0, 0, 0, 0, 0)
    ps.ps5000aCloseUnit(handle)


if __name__ == "__main__":
    ch = sys.argv[1].upper() if len(sys.argv) > 1 else "B"
    part1("A")
    part1("B")
    part2(ch)
