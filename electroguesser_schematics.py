"""Schemdraw renderers for the ElectroGuesser circuit examples."""

from __future__ import annotations

from functools import lru_cache
from math import atan2, degrees
from typing import Callable

import schemdraw
import schemdraw.elements as elm

Point = tuple[float, float]


def _drawing() -> schemdraw.Drawing:
    drawing = schemdraw.Drawing(show=False)
    drawing.config(unit=1.6, fontsize=11, lw=2)
    return drawing


def _wire(drawing: schemdraw.Drawing, *points: Point) -> None:
    for start, end in zip(points, points[1:]):
        drawing.add(elm.Line().at(start).to(end))


def _dot(drawing: schemdraw.Drawing, point: Point) -> None:
    drawing.add(elm.Dot().at(point))


def _text(drawing: schemdraw.Drawing, point: Point, label: str) -> None:
    drawing.add(elm.Label().at(point).label(label))


def _ground(drawing: schemdraw.Drawing, point: Point) -> None:
    drawing.add(elm.Ground().at(point))


def _label_location(start: Point, end: Point, loc: str) -> str:
    if start[0] != end[0] or loc not in ("left", "right"):
        return loc
    # Schemdraw rotates top/bottom labels to the sides of vertical elements.
    return {
        "left": "top",
        "right": "bottom",
    }[loc]


def _resistor(
    drawing: schemdraw.Drawing,
    start: Point,
    end: Point,
    label: str,
    value: str = "10k",
    loc: str = "top",
) -> None:
    location = _label_location(start, end, loc)
    drawing.add(elm.Resistor().at(start).to(end).label(f"{label} {value}", loc=location))


def _capacitor(
    drawing: schemdraw.Drawing,
    start: Point,
    end: Point,
    label: str,
    value: str = "10n",
    loc: str = "top",
) -> None:
    location = _label_location(start, end, loc)
    drawing.add(elm.Capacitor().at(start).to(end).label(f"{label} {value}", loc=location))


def _inductor(
    drawing: schemdraw.Drawing,
    start: Point,
    end: Point,
    label: str,
    value: str = "10mH",
    loc: str = "top",
) -> None:
    location = _label_location(start, end, loc)
    drawing.add(elm.Inductor().at(start).to(end).label(f"{label} {value}", loc=location))


def _diode(
    drawing: schemdraw.Drawing,
    anode: Point,
    cathode: Point,
    label: str,
) -> None:
    drawing.add(elm.Diode().at(anode).to(cathode).label(label, loc="top"))


def _zener(
    drawing: schemdraw.Drawing,
    anode: Point,
    cathode: Point,
    label: str,
) -> None:
    drawing.add(elm.Zener().at(anode).to(cathode).label(label, loc="top"))


def _source(drawing: schemdraw.Drawing, start: Point, end: Point, label: str = "Vin") -> None:
    angle = degrees(atan2(end[1] - start[1], end[0] - start[0]))
    source = elm.SourceSin().at(start).to(end).theta(angle)
    drawing.add(source.label(label, loc="top"))


def _grounded_source(
    drawing: schemdraw.Drawing,
    start: Point,
    end: Point,
    label: str = "Vin",
) -> None:
    _source(drawing, start, end, label)
    _wire(drawing, start, (start[0], start[1] - 1.2))
    _ground(drawing, (start[0], start[1] - 1.2))


def _antenna(drawing: schemdraw.Drawing, point: Point) -> None:
    drawing.add(elm.Antenna().at(point))
    _text(drawing, (point[0] - 0.5, point[1] - 0.6), "ANT")


def _bjt(drawing: schemdraw.Drawing, base: Point, label: str) -> dict[str, Point]:
    drawing.add(elm.BjtNpn().at(base).label(label, loc="right"))
    x, y = base
    return {
        "base": base,
        "collector": (x + 0.7517, y + 0.6967),
        "emitter": (x + 0.7517, y - 0.6967),
    }


def _opamp(drawing: schemdraw.Drawing, origin: Point, label: str = "U1") -> dict[str, Point]:
    drawing.add(elm.Opamp().at(origin).label(label, loc="bottom"))
    x, y = origin
    return {
        "plus": (x, y + 0.625),
        "minus": (x, y - 0.625),
        "out": (x + 2.1651, y),
        "vcc": (x + 0.7217, y + 0.84),
        "vee": (x + 0.7217, y - 0.84),
    }


def _common_emitter() -> schemdraw.Drawing:
    d = _drawing()
    _grounded_source(d, (0, 0), (2, 0))
    _capacitor(d, (2, 0), (3.2, 0), "C1", "10u")
    q = _bjt(d, (4, 0), "Q1")
    _wire(d, (3.2, 0), q["base"])
    _resistor(d, (4, 3.8), (4, 0), "R1", "47k", "left")
    _resistor(d, (4, 0), (4, -2.7), "R2", "10k", "left")
    _text(d, (4, 4.8), "VCC")
    _ground(d, (4, -2.7))
    _resistor(d, (q["collector"][0], 3.8), q["collector"], "RC", "4.7k", "right")
    _text(d, (q["collector"][0], 4.8), "VCC")
    _wire(d, q["collector"], (6.5, q["collector"][1]))
    _capacitor(d, (6.5, q["collector"][1]), (7.7, q["collector"][1]), "C2", "10u")
    _wire(d, (7.7, q["collector"][1]), (8.8, q["collector"][1]))
    _resistor(d, (8.8, q["collector"][1]), (8.8, -2.5), "RL", "1k", "right")
    _ground(d, (8.8, -2.5))
    _wire(d, q["emitter"], (5.2, q["emitter"][1]), (6.5, q["emitter"][1]))
    _resistor(d, (5.2, q["emitter"][1]), (5.2, -2.5), "RE", "1k", "left")
    _capacitor(d, (6.5, q["emitter"][1]), (6.5, -2.5), "CE", "100u", "right")
    _wire(d, (5.2, -2.5), (6.5, -2.5))
    _ground(d, (5.2, -2.5))
    _text(d, (8.8, 1.5), "Vout")
    return d


def _emitter_follower() -> schemdraw.Drawing:
    d = _drawing()
    _grounded_source(d, (0, 0), (2, 0))
    _capacitor(d, (2, 0), (3.2, 0), "C1", "10u")
    q = _bjt(d, (4, 0), "Q1")
    _wire(d, (3.2, 0), q["base"])
    _resistor(d, (4, 3.5), (4, 0), "R1", "47k", "left")
    _resistor(d, (4, 0), (4, -2.5), "R2", "10k", "left")
    _text(d, (4, 3.9), "VCC")
    _ground(d, (4, -2.5))
    _wire(d, q["collector"], (q["collector"][0], 3.5))
    _text(d, (q["collector"][0], 3.9), "VCC")
    _wire(d, q["emitter"], (6.2, q["emitter"][1]))
    _dot(d, (6.2, q["emitter"][1]))
    _resistor(d, (6.2, q["emitter"][1]), (6.2, -2.5), "RE", "1k", "left")
    _ground(d, (6.2, -2.5))
    _capacitor(d, (6.2, q["emitter"][1]), (7.5, q["emitter"][1]), "C2", "10u")
    _wire(d, (7.5, q["emitter"][1]), (8.5, q["emitter"][1]))
    _resistor(d, (8.5, q["emitter"][1]), (8.5, -2.5), "RL", "10k", "right")
    _ground(d, (8.5, -2.5))
    _text(d, (9.4, q["emitter"][1] + 0.55), "Vout")
    return d


def _differential_amplifier() -> schemdraw.Drawing:
    d = _drawing()
    q1 = _bjt(d, (3, 0), "Q1")
    q2 = _bjt(d, (7, 0), "Q2")
    _grounded_source(d, (0, 0), (2.5, 0), "Vin+")
    _wire(d, (2.5, 0), q1["base"])
    _source(d, (7, 0), (9.5, 0), "Vin-")
    _wire(d, (9.5, 0), (9.5, -1.2))
    _ground(d, (9.5, -1.2))
    _wire(d, q2["base"], (7, 0))
    _resistor(d, (q1["collector"][0], 3.5), q1["collector"], "RC1", "10k", "left")
    _resistor(d, (q2["collector"][0], 3.5), q2["collector"], "RC2", "10k", "right")
    _text(d, (5.4, 3.9), "VCC")
    _wire(d, (q1["collector"][0], 3.5), (q2["collector"][0], 3.5))
    _wire(d, q1["emitter"], (4.8, -1.5), (6.2, -1.5), q2["emitter"])
    _dot(d, (4.8, -1.5))
    _dot(d, (6.2, -1.5))
    _resistor(d, (5.5, -1.5), (5.5, -3.5), "RT", "2.2k", "right")
    _ground(d, (5.5, -3.5))
    _wire(d, q1["collector"], (1.8, q1["collector"][1]))
    _text(d, (1.8, q1["collector"][1] + 0.5), "Vout")
    return d


def _timer_555() -> schemdraw.Drawing:
    d = _drawing()
    _wire(d, (3, -1), (6, -1), (6, 1), (3, 1), (3, -1))
    _text(d, (4.5, 0), "555")
    _wire(d, (4.5, 1), (4.5, 2.4))
    _wire(d, (1.5, 2.4), (4.5, 2.4))
    _text(d, (1.5, 2.8), "VCC")
    _ground(d, (4.5, -2.4))
    _wire(d, (4.5, -1), (4.5, -2.4))
    _resistor(d, (2, 2.4), (2, 0.5), "RA", "10k", "left")
    _wire(d, (2, 0.5), (3, 0.5))
    _text(d, (2.55, 0.9), "DIS")
    _dot(d, (2.5, 0.5))
    _wire(d, (3, -0.5), (1.5, -0.5))
    _text(d, (2.35, -0.9), "TRIG / THR")
    _dot(d, (1.5, -0.5))
    _wire(d, (2.5, 0.5), (3.5, 0.5), (3.5, -1.4))
    _resistor(d, (3.5, -1.4), (1.5, -1.4), "RB", "22k", "bottom")
    _wire(d, (1.5, -1.4), (1.5, -0.5))
    _wire(d, (1.5, -0.5), (0.5, -0.5))
    _capacitor(d, (0.5, -0.5), (0.5, -2.4), "C1", "10u", "left")
    _ground(d, (0.5, -2.4))
    _wire(d, (6, 0.5), (8, 0.5))
    _text(d, (7, 0.9), "OUT")
    _resistor(d, (8, 0.5), (8, -2.4), "RL", "1k", "right")
    _ground(d, (8, -2.4))
    return d


def _rc_phase_shift() -> schemdraw.Drawing:
    d = _drawing()
    q = _bjt(d, (7, 0), "Q1")
    _resistor(d, (q["collector"][0], 4.3), q["collector"], "RC", "4.7k", "right")
    _text(d, (q["collector"][0], 5.4), "VCC")
    _resistor(d, (7, -0.7), (7, -2.8), "RE", "1k", "right")
    _ground(d, (7, -2.8))
    _wire(d, q["collector"], (8.5, q["collector"][1]), (8.5, 3.2), (1, 3.2))
    _capacitor(d, (1, 3.2), (2.2, 3.2), "C1", "10n")
    _capacitor(d, (2.2, 3.2), (3.4, 3.2), "C2", "10n")
    _capacitor(d, (3.4, 3.2), (4.6, 3.2), "C3", "10n")
    _wire(d, (4.6, 3.2), (5.4, 3.2), (5.4, 0), q["base"])
    for x, label in ((2.2, "R1"), (3.4, "R2"), (4.6, "R3")):
        _resistor(d, (x, 3.2), (x, 0.5), label, "10k", "left")
        _ground(d, (x, 0.5))
        _dot(d, (x, 3.2))
    _wire(d, (q["collector"][0], 4.3), (9, 4.3))
    _resistor(d, (9, 4.3), (9, 0), "RB", "100k", "right")
    _wire(d, (9, 0), q["base"])
    _text(d, (9, 5.4), "VCC")
    return d


def _colpitts() -> schemdraw.Drawing:
    d = _drawing()
    q = _bjt(d, (4, 0), "Q1")
    _resistor(d, (q["collector"][0], 3.6), q["collector"], "RC", "4.7k", "right")
    _text(d, (q["collector"][0], 4.8), "VCC")
    _resistor(d, (4, 3.6), (4, 0), "RB", "100k", "left")
    collector_y = q["collector"][1]
    emitter_y = q["emitter"][1]
    _wire(d, q["collector"], (6, collector_y))
    _inductor(d, (6, collector_y), (6, emitter_y), "L1", "10uH", "right")
    _wire(d, (6, emitter_y), q["emitter"])
    _wire(d, q["collector"], (7.5, collector_y))
    _capacitor(d, (7.5, collector_y), (7.5, 0), "C1", "1n", "right")
    _capacitor(d, (7.5, 0), (7.5, emitter_y), "C2", "1n", "right")
    _wire(d, (7.5, emitter_y), q["emitter"])
    _wire(d, q["base"], (5.5, 0), (7.5, 0))
    _dot(d, (7.5, 0))
    _wire(d, (4, 3.6), (4, 4))
    _text(d, (4, 4.4), "VCC")
    _resistor(d, q["emitter"], (4, -2.5), "RE", "1k", "left")
    _ground(d, (4, -2.5))
    _wire(d, (6.5, -3.3), (6.5, -4))
    _ground(d, (6.5, -4))
    return d


def _hartley() -> schemdraw.Drawing:
    d = _drawing()
    q = _bjt(d, (4, 0), "Q1")
    _resistor(d, (q["collector"][0], 3.7), q["collector"], "RC", "4.7k", "right")
    _text(d, (q["collector"][0], 4.8), "VCC")
    _inductor(d, (6, q["collector"][1]), (6, -0.8), "L1", "10uH", "right")
    _inductor(d, (6, -0.8), (6, -2.4), "L2", "10uH", "right")
    _capacitor(d, (6, -2.4), (6, -4), "C1", "1n", "right")
    _wire(d, q["collector"], (6, q["collector"][1]))
    _wire(d, (6, -0.8), (4.8, -0.8), q["emitter"])
    _resistor(d, q["emitter"], (4, -2.8), "RE", "1k", "left")
    _ground(d, (4, -2.8))
    _wire(d, (6, -4), (4, -4))
    _ground(d, (4, -4))
    _resistor(d, (4, 3.7), (4, 0), "RB", "100k", "left")
    _text(d, (4, 4.8), "VCC")
    return d


def _crystal_oscillator() -> schemdraw.Drawing:
    d = _drawing()
    q = _bjt(d, (4, 0), "Q1")
    d.add(elm.Resistor().at((q["collector"][0], 3.5)).to(q["collector"]))
    _text(d, (3.2, 4), "RC 4.7k")
    _text(d, (q["collector"][0], 4.6), "VCC")
    _resistor(d, (4, 3.5), (4, 0), "RB", "100k", "left")
    _capacitor(d, (q["collector"][0], q["collector"][1]), (7, q["collector"][1]), "C1", "22p")
    _wire(d, (7, q["collector"][1]), (7, 2.2))
    _wire(d, (7, 2.2), (6.1, 2.2))
    d.add(
        elm.Crystal()
        .at((6.1, 2.2))
        .to((4.8, 2.2))
        .label("Y1 8MHz", ofst=0.8)
    )
    _wire(d, (4.8, 2.2), (4, 2.2), (4, 0))
    _capacitor(
        d,
        (q["emitter"][0], q["emitter"][1]),
        (6, q["emitter"][1]),
        "C2",
        "22p",
        "bottom",
    )
    _wire(d, (6, q["emitter"][1]), (6, -2.5))
    _resistor(d, q["emitter"], (4, -2.5), "RE", "1k", "left")
    _ground(d, (4, -2.5))
    _ground(d, (6, -2.5))
    return d


def _am_detector() -> schemdraw.Drawing:
    d = _drawing()
    _antenna(d, (0, 0))
    _wire(d, (0, 0), (1.5, 0))
    _inductor(d, (1.5, 0), (1.5, -2.3), "L1", "10mH", "left")
    _capacitor(d, (3, 0), (3, -2.3), "C1", "100p", "right")
    _wire(d, (1.5, 0), (3, 0))
    _wire(d, (1.5, -2.3), (3, -2.3))
    _ground(d, (2.2, -2.3))
    _wire(d, (3, 0), (4.2, 0))
    _diode(d, (4.2, 0), (5.5, 0), "D1")
    _wire(d, (5.5, 0), (7.5, 0))
    _resistor(d, (7.5, 0), (7.5, -2.3), "RL", "10k", "right")
    _capacitor(d, (8.8, 0), (8.8, -2.3), "C2", "10n", "right")
    _wire(d, (7.5, -2.3), (8.8, -2.3))
    _ground(d, (8.1, -2.3))
    _text(d, (7.8, 0.6), "Audio out")
    return d


def _fm_discriminator() -> schemdraw.Drawing:
    d = _drawing()
    _antenna(d, (0, 0))
    _wire(d, (0, 0), (1.3, 0))
    transformer = d.add(elm.Transformer().at((2, -1.5)).label("T1", loc="bottom"))
    anchors = {
        name: (
            2 + (point.x if hasattr(point, "x") else point[0]),
            -1.5 + (point.y if hasattr(point, "y") else point[1]),
        )
        for name, point in transformer.anchors.items()
    }
    _wire(d, (1.3, 0), anchors["p1"])
    _wire(d, anchors["p2"], (2, -2.3))
    _ground(d, (2, -2.3))
    _wire(d, anchors["s1"], (5, 0.1))
    _wire(d, anchors["s2"], (5, -1.7))
    _diode(d, (5, 0.1), (6.3, 0.1), "D1")
    _diode(d, (5, -1.7), (6.3, -1.7), "D2")
    _wire(d, (6.3, 0.1), (7.3, 0.1), (7.3, -0.8))
    _wire(d, (6.3, -1.7), (7.3, -1.7), (7.3, -0.8))
    _dot(d, (7.3, -0.8))
    _resistor(d, (7.3, -0.8), (7.3, -3), "RL", "10k", "right")
    _capacitor(d, (8.6, -0.8), (8.6, -3), "C1", "10n", "right")
    _wire(d, (7.3, -3), (8.6, -3))
    _ground(d, (8, -3))
    _text(d, (7.5, -0.2), "Audio out")
    return d


def _lc_bandpass() -> schemdraw.Drawing:
    d = _drawing()
    _grounded_source(d, (0, 0), (1.8, 0))
    _wire(d, (1.8, 0), (3, 0))
    _inductor(d, (3, 0), (4.4, 0), "L1", "10mH")
    _wire(d, (4.4, 0), (5.8, 0))
    _capacitor(d, (5.8, 0), (7.2, 0), "C1", "10n")
    _wire(d, (7.2, 0), (8.5, 0))
    _resistor(d, (8.5, 0), (8.5, -2.6), "RL", "10k", "right")
    _ground(d, (8.5, -2.6))
    _text(d, (9.6, 0.6), "Vout")
    return d


def _active_lowpass() -> schemdraw.Drawing:
    d = _drawing()
    op = _opamp(d, (4.5, 0))
    _grounded_source(d, (0, -0.6), (1.8, -0.6))
    _resistor(d, (1.8, -0.6), (3.5, -0.6), "Rin", "10k")
    _wire(d, (3.5, -0.6), op["minus"])
    _dot(d, op["minus"])
    feedback = op["out"]
    _wire(d, feedback, (8.8, 0), (8.8, 3.8), (3.5, 3.8), (3.5, -0.6))
    _wire(d, (3.5, 2.4), (3.5, 3.8))
    _wire(d, (8.8, 2.4), (8.8, 3.8))
    _resistor(d, (3.5, 2.4), (8.8, 2.4), "Rf", "47k")
    _capacitor(d, (3.5, 3.8), (8.8, 3.8), "Cf", "10n")
    _wire(d, op["plus"], (4.5, -1.8))
    _ground(d, (4.5, -1.8))
    _wire(d, op["vcc"], (op["vcc"][0], 2.1))
    _text(d, (op["vcc"][0], 2.5), "VCC")
    _wire(d, op["vee"], (op["vee"][0], -2.1))
    _ground(d, (op["vee"][0], -2.1))
    _wire(d, feedback, (10, 0))
    _text(d, (10, 0.5), "Vout")
    return d


def _active_highpass() -> schemdraw.Drawing:
    d = _drawing()
    op = _opamp(d, (4.5, 0))
    _grounded_source(d, (0, 0.6), (1.8, 0.6))
    _capacitor(d, (1.8, 0.6), (3, 0.6), "C1", "10n")
    _wire(d, (3, 0.6), op["plus"])
    _resistor(d, (3, 0.6), (3, -1.5), "R1", "10k", "left")
    _ground(d, (3, -1.5))
    _wire(d, op["minus"], (4.5, -1.6), (6.5, -1.6), op["out"])
    _wire(d, op["vcc"], (op["vcc"][0], 2.1))
    _text(d, (op["vcc"][0], 2.5), "VCC")
    _wire(d, op["vee"], (op["vee"][0], -2.2))
    _ground(d, (op["vee"][0], -2.2))
    _wire(d, op["out"], (8, 0))
    _text(d, (8, 0.5), "Vout")
    return d


def _buck_converter() -> schemdraw.Drawing:
    d = _drawing()
    _text(d, (0, 2), "Vin")
    _wire(d, (0, 1.6), (0, 0))
    _switch(d, (0, 0), (2, 0), "SW1")
    _dot(d, (2, 0))
    _inductor(d, (2, 0), (4, 0), "L1", "100uH")
    _wire(d, (4, 0), (7.5, 0))
    _diode(d, (0, -2), (2, 0), "D1")
    _wire(d, (0, -2), (0, -3.2))
    _ground(d, (0, -3.2))
    _capacitor(d, (5.8, 0), (5.8, -2.4), "C1", "100u", "right")
    _resistor(d, (7.5, 0), (7.5, -2.4), "RL", "10", "right")
    _wire(d, (5.8, -2.4), (7.5, -2.4))
    _ground(d, (6.7, -2.4))
    _text(d, (7.5, 0.6), "Vout")
    return d


def _switch(drawing: schemdraw.Drawing, start: Point, end: Point, label: str) -> None:
    drawing.add(elm.Switch().at(start).to(end).label(label, loc="top"))


def _boost_converter() -> schemdraw.Drawing:
    d = _drawing()
    _text(d, (0, 2), "Vin")
    _wire(d, (0, 1.6), (0, 0))
    _inductor(d, (0, 0), (2, 0), "L1", "100uH")
    _dot(d, (2, 0))
    _switch(d, (2, 0), (2, -2.2), "SW1")
    _ground(d, (2, -2.2))
    _diode(d, (2, 0), (4, 0), "D1")
    _wire(d, (4, 0), (7.5, 0))
    _capacitor(d, (5.8, 0), (5.8, -2.4), "C1", "100u", "right")
    _resistor(d, (7.5, 0), (7.5, -2.4), "RL", "1k", "right")
    _wire(d, (5.8, -2.4), (7.5, -2.4))
    _ground(d, (6.7, -2.4))
    _text(d, (7.5, 0.6), "Vout")
    return d


def _bridge_rectifier() -> schemdraw.Drawing:
    d = _drawing()
    left, top, right, bottom = (1, 0), (4, 2.2), (7, 0), (4, -2.2)
    _source(d, (0, 0), left, "AC")
    _wire(d, (0, 0), (-0.6, 0), (-0.6, -3.2), (7, -3.2), right)
    _diode(d, left, top, "D1")
    _diode(d, right, top, "D2")
    _diode(d, bottom, left, "D3")
    _diode(d, bottom, right, "D4")
    _wire(d, top, (9, 2.2))
    _wire(d, bottom, (9, -2.2))
    _capacitor(d, (8, 2.2), (8, -2.2), "C1", "1000u", "left")
    _resistor(d, (9, 2.2), (9, -2.2), "RL", "1k", "right")
    _text(d, (5, 2.7), "Vout +")
    _text(d, (5, -2.7), "GND / Vout -")
    for point in (left, top, right, bottom):
        _dot(d, point)
    return d


def _zener_regulator() -> schemdraw.Drawing:
    d = _drawing()
    _text(d, (0, 1.6), "VCC")
    _wire(d, (0, 1), (0, 0))
    _resistor(d, (0, 0), (2.2, 0), "R1", "1k")
    _wire(d, (2.2, 0), (7.5, 0))
    _dot(d, (2.2, 0))
    _zener(d, (2.2, -2.2), (2.2, 0), "DZ1")
    _capacitor(d, (4.8, 0), (4.8, -2.2), "C1", "100u", "right")
    _resistor(d, (7.5, 0), (7.5, -2.2), "RL", "2.2k", "right")
    _wire(d, (2.2, -2.2), (4.8, -2.2), (7.5, -2.2))
    _ground(d, (4.8, -2.2))
    _text(d, (7.5, 0.6), "Vout")
    return d


def _schmitt_trigger() -> schemdraw.Drawing:
    d = _drawing()
    op = _opamp(d, (4, 0))
    _grounded_source(d, (0, -0.6), (2.7, -0.6), "Vin")
    _wire(d, (2.7, -0.6), op["minus"])
    _wire(d, op["plus"], (3, 0.625), (3, 2.2))
    _resistor(d, (3, 2.2), (6.4, 2.2), "R1", "100k")
    _wire(d, (6.4, 2.2), (6.4, 0), op["out"])
    _resistor(d, (3, 2.2), (3, 4), "R2", "100k", "left")
    _text(d, (1.3, 4.4), "VCC / 2")
    _wire(d, op["vcc"], (op["vcc"][0], 2.4))
    _text(d, (op["vcc"][0], 3.5), "VCC")
    _wire(d, op["vee"], (op["vee"][0], -2))
    _ground(d, (op["vee"][0], -2))
    _wire(d, op["out"], (8.5, 0))
    _text(d, (8.5, 0.5), "Vout")
    return d


def _diode_clipper() -> schemdraw.Drawing:
    d = _drawing()
    _grounded_source(d, (0, 0), (1.8, 0))
    _resistor(d, (1.8, 0), (3.7, 0), "R1", "1k")
    _wire(d, (3.7, 0), (7.5, 0))
    _dot(d, (3.7, 0))
    _diode(d, (5.5, 0), (5.5, -1.8), "D1")
    _diode(d, (6.5, -1.8), (6.5, 0), "D2")
    _wire(d, (5.5, 0), (6.5, 0))
    _wire(d, (5.5, -1.8), (6.5, -1.8))
    _resistor(d, (7.5, 0), (7.5, -1.8), "RL", "10k", "right")
    _wire(d, (6.5, -1.8), (7.5, -1.8))
    _dot(d, (5.5, 0))
    _dot(d, (6.5, 0))
    _ground(d, (6.5, -1.8))
    _text(d, (7.5, 0.6), "Vout")
    return d


def _photodiode_tia() -> schemdraw.Drawing:
    d = _drawing()
    op = _opamp(d, (4.5, 0))
    _photodiode(d, (1.2, 1.5), (3.5, 1.5), "PD1")
    _wire(d, (1.2, 1.5), (1.2, 3))
    _text(d, (1.2, 3.4), "VCC")
    _wire(d, (3.5, 1.5), (3.5, -0.625), op["minus"])
    _dot(d, op["minus"])
    _wire(d, op["out"], (8.7, 0), (8.7, 4), (3.5, 4), (3.5, -0.625))
    _wire(d, (3.5, 2.8), (3.5, 4))
    _wire(d, (8.7, 2.8), (8.7, 4))
    _resistor(d, (3.5, 2.8), (8.7, 2.8), "Rf", "100k")
    _capacitor(d, (3.5, 4), (8.7, 4), "Cf", "10p")
    _wire(d, op["plus"], (4.5, -1.8))
    _ground(d, (4.5, -1.8))
    _wire(d, op["vcc"], (op["vcc"][0], 2.1))
    _text(d, (op["vcc"][0], 2.5), "VCC")
    _wire(d, op["vee"], (op["vee"][0], -2.1))
    _ground(d, (op["vee"][0], -2.1))
    _wire(d, op["out"], (10, 0))
    _text(d, (10, 0.5), "Vout")
    return d


def _photodiode(drawing: schemdraw.Drawing, start: Point, end: Point, label: str) -> None:
    drawing.add(elm.Photodiode().at(start).to(end).label(label, loc="top"))


BUILDERS: dict[str, Callable[[], schemdraw.Drawing]] = {
    "common-emitter-audio-amplifier": _common_emitter,
    "emitter-follower-buffer": _emitter_follower,
    "differential-amplifier": _differential_amplifier,
    "555-astable-oscillator": _timer_555,
    "rc-phase-shift-oscillator": _rc_phase_shift,
    "colpitts-oscillator": _colpitts,
    "hartley-oscillator": _hartley,
    "crystal-oscillator": _crystal_oscillator,
    "am-envelope-detector": _am_detector,
    "fm-discriminator": _fm_discriminator,
    "lc-band-pass-filter": _lc_bandpass,
    "active-low-pass-filter": _active_lowpass,
    "active-high-pass-filter": _active_highpass,
    "buck-converter": _buck_converter,
    "boost-converter": _boost_converter,
    "full-wave-bridge-rectifier": _bridge_rectifier,
    "zener-voltage-regulator": _zener_regulator,
    "schmitt-trigger": _schmitt_trigger,
    "diode-clipper": _diode_clipper,
    "photodiode-transimpedance-amplifier": _photodiode_tia,
}

SCHEMATIC_IDS = tuple(BUILDERS)


@lru_cache(maxsize=len(BUILDERS))
def render_electroguesser_schematic(schematic_id: str) -> str:
    builder = BUILDERS.get(schematic_id)
    if builder is None:
        raise KeyError(schematic_id)
    return builder().get_imagedata("svg").decode("utf-8")
