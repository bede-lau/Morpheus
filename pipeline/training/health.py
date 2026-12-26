"""Simulation-only monitor. No physical motor, power or transport interfaces."""
from dataclasses import dataclass
from math import isfinite


# G1 values are termination helper defaults, not certified limits. Stretch
# models a configured Dynamixel channel, not the telescoping stepper.
# Go2's threshold and the freshness window are synthetic test parameters.
LIMITS = {"g1": {"casing":85., "winding":120.},
          "go2":{"motor":70.}, "stretch":{"dynamixel":72.}}
MAX_AGE = .10


@dataclass(frozen=True)
class Sample:
    sequence: int
    boot: int
    sent: float
    temperatures: dict
    crc_ok: bool = True
    runstop: bool = False
    controller_ok: bool = True
    voltage_ok: bool = True


class Fault(RuntimeError):
    pass


class Monitor:
    """A fault stays latched for the lifetime of a trial, even after reboot."""
    def __init__(self, robot):
        self.robot = robot
        self.limits = LIMITS[robot]
        self.fault = None
        self.last = -1
        self.sent = -1.
        self.boot = None

    def trip(self, message):
        self.fault = self.fault or message
        raise Fault(self.fault)

    def check(self, sample, now, *, consume=True):
        if self.fault:
            self.trip(self.fault)
        if not isinstance(sample, Sample):
            self.trip("Controller signal missing")
        if sample.runstop is not False or sample.controller_ok is not True or sample.voltage_ok is not True:
            self.trip("Runstop, power or controller failure")
        if sample.crc_ok is not True:
            self.trip("Telemetry checksum failed")
        if (type(sample.sequence) is not int or type(sample.boot) is not int or sample.boot < 0
                or sample.sequence <= self.last or sample.sequence >= 2**32):
            self.trip("Invalid or replayed sample")
        if self.boot is not None and self.boot != sample.boot:
            self.trip("Controller reboot detected")
        def valid(x):
            return type(x) in (int,float) and -1e12 < x < 1e12 and isfinite(x)
        if (not valid(sample.sent) or not valid(now) or sample.sent < 0 or sample.sent <= self.sent
                or not 0 <= now-sample.sent < MAX_AGE):
            self.trip("Telemetry timing fault")
        temps = sample.temperatures
        if type(temps) is not dict or temps.keys() != self.limits.keys():
            self.trip("Missing temperature channel")
        for channel, limit in self.limits.items():
            t = temps[channel]
            if not valid(t) or t < -40:
                self.trip("Invalid temperature")
            if t >= limit:
                self.trip(f"Overtemperature on {channel}")
        if consume:
            self.consume(sample)

    def consume(self, sample):
        self.last, self.boot, self.sent = sample.sequence, sample.boot, sample.sent

    def simulated(self, now):
        # Heat is an injected sensor reading, never an estimate of actual
        # temperature from joint torque or a promise of hardware protection.
        return Sample(self.last+1, 1, now, {k:30. for k in self.limits})
