"""FastAPI web server for uploading schematics + input/output files and evolving circuits."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from secrets import token_urlsafe
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from starlette.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from evolve_circuit import run_generic_evolution
from electroguesser_schematics import render_electroguesser_schematic
from generic_circuit import GenericCircuit
from schematic_svg import render_circuit_svg
from sim_runner import ngspice_available
from thermal_model import (
    AMBIENT_TEMPERATURE_C,
    BOARD_THERMAL_RESISTANCE_C_PER_W,
    COMPONENT_REFERENCES,
    MAX_SIMULATION_TEMPERATURE_C,
    MAX_TEMPERATURE_C,
    TEMPERATURE_COEFFICIENTS_PER_C,
    TRANSISTOR_UPGRADE_THRESHOLD_C,
)

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
STATIC_DIR = ROOT / "static"
EXAMPLES = {
    "audio-amplifier": {
        "title": "BJT Audio Amplifier",
        "category": "Amplifier",
        "description": "A common-emitter transistor amplifier optimized against an audio waveform.",
        "circuit": ROOT / "circuits" / "seed_bjt_amp.cir",
        "input": ROOT / "data" / "input.wav",
        "target": ROOT / "data" / "target.wav",
        "mode": "exact",
        "in_scale": 0.04,
        "out_scale": 1.0,
        "run_noise": True,
    },
    "fm-radio": {
        "title": "FM Radio Demodulator",
        "category": "Radio",
        "description": "An RLC bandpass, quadrature phase shifter, and diode envelope detector.",
        "circuit": ROOT / "circuits" / "seed_fm_radio.cir",
        "input": ROOT / "data" / "fm_tx.dat",
        "target": ROOT / "data" / "fm_audio_target.dat",
        "mode": "corr",
        "in_scale": 1.0,
        "out_scale": 1.0,
        "run_noise": False,
    },
    "rc-oscillator": {
        "title": "RC Phase-Shift Oscillator",
        "category": "RC oscillator",
        "description": "A transistor oscillator with a three-section RC feedback network; target steady frequency: 1 kHz.",
        "circuit": ROOT / "circuits" / "seed_rc_oscillator.cir",
        "input": None,
        "target": None,
        "mode": "frequency",
        "in_scale": 1.0,
        "out_scale": 1.0,
        "run_noise": False,
        "target_frequency_hz": 1000.0,
        "duration_s": 0.05,
        "fixed_parts": {"r_c", "r_e", "r_b1", "r_b2", "c_e", "c_kick", "c_out", "r_load"},
    },
    "crystal-oscillator": {
        "title": "Crystal-Controlled Oscillator",
        "category": "Crystal oscillator",
        "description": "A BJT Colpitts oscillator with a motional RLC crystal resonator; target steady frequency: 102.1 kHz.",
        "circuit": ROOT / "circuits" / "seed_crystal_oscillator.cir",
        "input": None,
        "target": None,
        "mode": "frequency",
        "in_scale": 1.0,
        "out_scale": 1.0,
        "run_noise": False,
        "target_frequency_hz": 102100.0,
        "duration_s": 0.005,
        "fixed_parts": {
            "r_c", "r_b1", "r_b2", "r_e", "r_m", "l_m", "c_m", "c_0",
            "c_kick", "c_out", "r_load",
        },
    },
}


def _oscillator_signal_text(example_id: str, kind: str) -> str:
    example = EXAMPLES[example_id]
    frequency = example["target_frequency_hz"]
    duration = example["duration_s"]
    sample_count = int(duration * frequency * 32) + 1
    rows = ["# time_s value_v"]
    for index in range(sample_count):
        time_s = duration * index / (sample_count - 1)
        if kind == "input":
            value = 0.2 if time_s <= 1.5 / frequency else 0.0
        else:
            value = 0.2 * math.sin(2.0 * math.pi * frequency * time_s)
        rows.append(f"{time_s:.9e} {value:.9e}")
    return "\n".join(rows) + "\n"

app = FastAPI(title="Analog Circuit Genetic Optimizer")
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_visitor_ids: set[str] = set()
_visitor_page_paths = {"/", "/tune", "/electroguesser"}


@app.middleware("http")
async def count_visitors(request: Request, call_next):
    response = await call_next(request)
    if (
        request.method == "GET"
        and request.url.path in _visitor_page_paths
        and response.status_code == 200
    ):
        visitor_id = request.cookies.get("site_visitor_id")
        if not visitor_id or len(visitor_id) > 64:
            visitor_id = token_urlsafe(16)
            response.set_cookie(
                "site_visitor_id",
                visitor_id,
                httponly=True,
                samesite="lax",
                secure=request.url.scheme == "https",
                path="/",
            )
        _visitor_ids.add(visitor_id)
    return response


def _changed_parts_map(changes: list[dict]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for ch in changes:
        part = ch.get("part")
        ctype = ch.get("type")
        if not part:
            continue
        if ctype in ("add_parallel", "add_series", "voltage_shifter"):
            mapping[part] = "added"
        elif ctype == "swap_device":
            mapping[part] = "swapped"
        elif ctype == "value_change":
            mapping.setdefault(part, "changed")
    return mapping


def _build_ai_prompt(result: dict) -> str:
    seed_m = result["seed_metrics"]
    best_m = result["best_metrics"]
    frequency_summary = ""
    if result["mode"] == "frequency":
        frequency_summary = (
            f"Seed steady frequency: {seed_m['frequency_hz']:.2f} Hz "
            f"(target {seed_m['target_frequency_hz']:.2f} Hz, "
            f"cycle variation {seed_m['frequency_stability_pct']:.2f}%).\n"
            f"Best steady frequency: {best_m['frequency_hz']:.2f} Hz "
            f"(target {best_m['target_frequency_hz']:.2f} Hz, "
            f"cycle variation {best_m['frequency_stability_pct']:.2f}%).\n"
        )
    steps_txt = "\n".join(
        f"- Step {s['step']} (Gen {s['generation']}, {s['operation']}): "
        f"loss {s['loss_before']} -> {s['loss_after']} | {s['summary']}"
        for s in result["improvement_steps"]
    ) or "- No steps improved beyond seed."
    overall_txt = "\n".join(f"- {c['summary']}" for c in result["overall_changes"]) or "- No net changes."
    return (
        "Explain the following automated analog circuit optimization in clear engineering terms.\n"
        f"Mode: {result['mode']}\n"
        f"Seed Metrics: loss={seed_m['loss']:.3f}, |corr|={seed_m['abs_corr']:.4f}, "
        f"SNR={seed_m['snr_db']:.2f} dB, RMSE={seed_m['rmse_mv']:.2f} mV, "
        f"heat={seed_m['heat_mw']:.2f} mW, size={seed_m['size_score']:.1f}\n"
        f"Best Metrics: loss={best_m['loss']:.3f}, |corr|={best_m['abs_corr']:.4f}, "
        f"SNR={best_m['snr_db']:.2f} dB, RMSE={best_m['rmse_mv']:.2f} mV, "
        f"heat={best_m['heat_mw']:.2f} mW, size={best_m['size_score']:.1f}\n\n"
        f"Thermal evaluation: estimated board temperature {best_m['temperature_c']:.2f} C "
        f"({best_m['temperature_rise_c']:.2f} C above ambient), with hottest transistor "
        f"junction at {best_m['max_junction_temperature_c']:.2f} C.\n"
        f"{frequency_summary}\n"
        f"Improvement Steps:\n{steps_txt}\n\n"
        f"Overall Net Changes:\n{overall_txt}\n\n"
        f"Final Evolved Netlist:\n{result['best_netlist_clean']}"
    )


def _generate_local_explanation(history_data: dict, question: str) -> str:
    """Answer user questions about what changed in the evolved circuit using recorded diffs."""
    q = question.lower().strip()
    steps = history_data.get("improvement_steps", [])
    overall = history_data.get("overall_changes", [])
    seed_m = history_data.get("seed_metrics", {})
    best_m = history_data.get("best_metrics", {})

    lines = [
        f"Summary of improvements (loss {seed_m.get('loss', 0):.3f} -> {best_m.get('loss', 0):.3f}, "
        f"RMSE {seed_m.get('rmse_mv', 0):.2f} -> {best_m.get('rmse_mv', 0):.2f} mV, "
        f"|corr| {seed_m.get('abs_corr', 0):.4f} -> {best_m.get('abs_corr', 0):.4f}, "
        f"SNR {seed_m.get('snr_db', 0):.2f} -> {best_m.get('snr_db', 0):.2f} dB, "
        f"heat {seed_m.get('heat_mw', 0):.2f} -> {best_m.get('heat_mw', 0):.2f} mW, "
        f"estimated board temperature {seed_m.get('temperature_c', AMBIENT_TEMPERATURE_C):.2f} -> "
        f"{best_m.get('temperature_c', AMBIENT_TEMPERATURE_C):.2f} C, hottest transistor junction "
        f"{seed_m.get('max_junction_temperature_c', AMBIENT_TEMPERATURE_C):.2f} -> "
        f"{best_m.get('max_junction_temperature_c', AMBIENT_TEMPERATURE_C):.2f} C):"
    ]
    if "frequency_hz" in seed_m and "frequency_hz" in best_m:
        lines.append(
            f"Steady frequency {seed_m['frequency_hz']:.2f} -> {best_m['frequency_hz']:.2f} Hz "
            f"(target {best_m['target_frequency_hz']:.2f} Hz; cycle variation "
            f"{seed_m['frequency_stability_pct']:.2f} -> {best_m['frequency_stability_pct']:.2f}%):"
        )

    if "step" in q and any(ch.isdigit() for ch in q):
        digits = "".join(ch for ch in q if ch.isdigit())
        idx = int(digits)
        matched = [s for s in steps if s["step"] == idx]
        if matched:
            s = matched[0]
            lines.append(
                f"\nStep {s['step']} (Generation {s['generation']}, op={s['operation']}): "
                f"reduced loss from {s['loss_before']} to {s['loss_after']}."
            )
            for c in s["changes"]:
                lines.append(f"- {c['summary']}")
            return "\n".join(lines)

    if overall:
        lines.append("\nNet component & topology changes from uploaded schematic:")
        for c in overall:
            ctype = c.get("type")
            reason = ""
            if ctype == "add_parallel" and c.get("kind") == "C":
                reason = " (adds AC bypass / high-frequency filtering or Miller compensation)"
            elif ctype == "add_series" and c.get("kind") == "L":
                reason = " (shapes frequency impedance / high-frequency choking)"
            elif ctype == "add_series" and c.get("kind") == "R":
                reason = " (adjusts branch impedance, damping, and DC bias current)"
            elif ctype == "swap_device":
                reason = " (changes gain, threshold/turn-on behavior, or noise figure)"
            elif ctype == "voltage_shifter":
                reason = " (shifts DC bias voltage to match the active device's operating point)"
            elif ctype == "value_change":
                reason = " (fine-tunes gain, resonant tuning, RC cutoff, or quiescent heat)"
            lines.append(f"- {c['summary']}{reason}")
    else:
        lines.append("\nNo component changes improved upon the original uploaded schematic.")

    if steps:
        lines.append(f"\nEvolution progressed through {len(steps)} improving milestone(s):")
        for s in steps:
            lines.append(
                f"  #{s['step']} (Gen {s['generation']}): loss {s['loss_before']} -> {s['loss_after']} | {s['summary']}"
            )
    return "\n".join(lines)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "home.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="home.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/tune", response_class=HTMLResponse)
def circuit_tuning_page() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/electroguesser", response_class=HTMLResponse)
def electroguesser_page() -> HTMLResponse:
    html_path = STATIC_DIR / "electroguesser.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="electroguesser.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/visitor-count")
def visitor_count() -> dict[str, int]:
    return {"visitors": len(_visitor_ids)}


@app.get("/api/electroguesser/schematics/{schematic_id}")
def electroguesser_schematic(schematic_id: str) -> Response:
    try:
        svg = render_electroguesser_schematic(schematic_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="ElectroGuesser schematic not found") from exc
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/thermal-components")
def download_thermal_components() -> Response:
    references = {
        "model": (
            "Approximate steady-state board and per-BJT junction feedback; not a full "
            "electrothermal solver."
        ),
        "power_basis": "Average DC-supply power over the latter half of the transient simulation.",
        "ambient_temperature_c": AMBIENT_TEMPERATURE_C,
        "board_thermal_resistance_c_per_w": BOARD_THERMAL_RESISTANCE_C_PER_W,
        "maximum_temperature_c": MAX_TEMPERATURE_C,
        "maximum_semiconductor_simulation_temperature_c": MAX_SIMULATION_TEMPERATURE_C,
        "high_power_transistor_upgrade_threshold_c": TRANSISTOR_UPGRADE_THRESHOLD_C,
        "high_power_component_cost_model": (
            "Relative cost tiers only; not current retail pricing."
        ),
        "transistor_temperature_model": (
            "Estimated per-BJT dissipation times representative junction-to-ambient thermal "
            "resistance; the hottest estimated junction sets ngspice temperature."
        ),
        "temperature_coefficients_per_c": TEMPERATURE_COEFFICIENTS_PER_C,
        "references": COMPONENT_REFERENCES,
    }
    return Response(
        content=json.dumps(references, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="thermal_component_references.json"'
        },
    )


@app.get("/api/examples")
def list_examples() -> list[dict]:
    examples = []
    for example_id, example in EXAMPLES.items():
        circuit = GenericCircuit.from_cir(example["circuit"])
        if example["input"] is None:
            filenames = {
                "circuit": example["circuit"].name,
                "input": f"{example_id}_startup.dat",
                "target": f"{example_id}_frequency_target.dat",
            }
        else:
            filenames = {
                kind: example[kind].name
                for kind in ("circuit", "input", "target")
            }
        examples.append(
            {
                "id": example_id,
                "title": example["title"],
                "category": example["category"],
                "description": example["description"],
                "mode": example["mode"],
                "in_scale": example["in_scale"],
                "out_scale": example["out_scale"],
                "run_noise": example["run_noise"],
                "target_frequency_hz": example.get("target_frequency_hz"),
                "schematic": render_circuit_svg(circuit, title=f"{example['title']} (Before)"),
                "downloads": {
                    kind: f"/api/examples/{example_id}/{kind}"
                    for kind in ("circuit", "input", "target")
                },
                "filenames": filenames,
            }
        )
    return examples


@app.get("/api/examples/{example_id}/{file_kind}")
def download_example_file(example_id: str, file_kind: str) -> Response:
    example = EXAMPLES.get(example_id)
    if not example or file_kind not in ("circuit", "input", "target"):
        raise HTTPException(status_code=404, detail="Example file not found")
    if example["input"] is None and file_kind in ("input", "target"):
        filename = f"{example_id}_{'startup' if file_kind == 'input' else 'frequency_target'}.dat"
        return PlainTextResponse(
            _oscillator_signal_text(example_id, file_kind),
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    path = example[file_kind]
    return FileResponse(path=path, filename=path.name)


@app.post("/api/evolve")
async def evolve_endpoint(
    circuit_file: Optional[UploadFile] = File(None),
    input_file: Optional[UploadFile] = File(None),
    output_file: Optional[UploadFile] = File(None),
    preset: str = Form(""),
    mode: str = Form("exact"),
    in_scale: float = Form(1.0),
    out_scale: float = Form(1.0),
    pop_size: int = Form(12),
    generations: int = Form(10),
    run_noise: bool = Form(True),
) -> dict:
    if not ngspice_available():
        raise HTTPException(
            status_code=503,
            detail=(
                "The ngspice simulator is unavailable. Install ngspice in the runtime image "
                "or set the NGSPICE_EXE environment variable."
            ),
        )

    run_id = datetime.now().strftime("web_%Y%m%d_%H%M%S_%f")
    run_dir = RUNS_DIR / run_id
    upload_dir = run_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    fixed_parts: Optional[set[str]] = None

    if preset in ("rc-oscillator", "crystal-oscillator") and not circuit_file:
        example = EXAMPLES[preset]
        cir_path = example["circuit"]
        in_path = upload_dir / f"{preset}_startup.dat"
        out_path = upload_dir / f"{preset}_frequency_target.dat"
        in_path.write_text(_oscillator_signal_text(preset, "input"), encoding="ascii")
        out_path.write_text(_oscillator_signal_text(preset, "target"), encoding="ascii")
        mode = "frequency"
        in_scale = 1.0
        out_scale = 1.0
        run_noise = False
        fixed_parts = example["fixed_parts"]
    elif preset == "amp" and not circuit_file:
        cir_path = ROOT / "circuits" / "seed_bjt_amp.cir"
        in_path = ROOT / "data" / "input.wav"
        out_path = ROOT / "data" / "target.wav"
        mode = "exact"
        in_scale = 0.04
        run_noise = True
    elif preset == "fm" and not circuit_file:
        cir_path = ROOT / "circuits" / "seed_fm_radio.cir"
        in_path = ROOT / "data" / "fm_tx.dat"
        out_path = ROOT / "data" / "fm_audio_target.dat"
        mode = "corr"
        in_scale = 1.0
        run_noise = False
    else:
        if not (circuit_file and input_file and output_file):
            raise HTTPException(
                status_code=400,
                detail="Please upload circuit (.cir), input data, and target output data (or select a preset).",
            )
        cir_path = upload_dir / (circuit_file.filename or "circuit.cir")
        in_path = upload_dir / (input_file.filename or "input.dat")
        out_path = upload_dir / (output_file.filename or "output.dat")
        cir_path.write_bytes(await circuit_file.read())
        in_path.write_bytes(await input_file.read())
        out_path.write_bytes(await output_file.read())

        # Rewrite relative '../models/transistors.lib' if user uploaded a .cir referencing repo models
        cir_text = cir_path.read_text(encoding="utf-8", errors="ignore")
        lib_abs = (ROOT / "models" / "transistors.lib").resolve()
        if "../models/transistors.lib" in cir_text:
            cir_text = cir_text.replace("../models/transistors.lib", str(lib_abs))
            cir_path.write_text(cir_text, encoding="utf-8")
        if mode == "frequency":
            for example in EXAMPLES.values():
                if example["circuit"].name == (circuit_file.filename or ""):
                    fixed_parts = example.get("fixed_parts")
                    break

    pop_size = max(6, min(int(pop_size), 36))
    generations = max(2, min(int(generations), 25))

    result = run_generic_evolution(
        circuit_path=cir_path,
        input_path=in_path,
        output_path=out_path,
        out_dir=run_dir,
        in_scale=float(in_scale),
        out_scale=float(out_scale),
        mode=mode,
        run_noise=bool(run_noise),
        fixed_parts=fixed_parts,
        pop_size=pop_size,
        generations=generations,
        workers=4,
    )

    changed_map = _changed_parts_map(result["overall_changes"])
    svg_before = render_circuit_svg(result["seed_circuit"], title="Uploaded Circuit (Before)")
    svg_after = render_circuit_svg(
        result["best_circuit"],
        title="Improved Circuit (After Evolution)",
        changed_parts=changed_map,
    )
    ai_prompt = _build_ai_prompt(result)

    return {
        "run_id": run_id,
        "elapsed_s": result["elapsed_s"],
        "mode": result["mode"],
        "seed_metrics": result["seed_metrics"],
        "best_metrics": result["best_metrics"],
        "improvement_steps": result["improvement_steps"],
        "overall_changes": result["overall_changes"],
        "svg_before": svg_before,
        "svg_after": svg_after,
        "waveforms": result["waveforms"],
        "best_netlist_clean": result["best_netlist_clean"],
        "ai_prompt": ai_prompt,
        "ai_explanation": _generate_local_explanation(result, "what changed?"),
        "downloads": {
            "circuit": f"/api/runs/{run_id}/circuit",
            "output": f"/api/runs/{run_id}/output",
            "history": f"/api/runs/{run_id}/history",
        },
    }


class AskRequest(BaseModel):
    run_id: str
    question: str


@app.post("/api/ask")
def ask_about_run(req: AskRequest) -> dict:
    hist_path = RUNS_DIR / req.run_id / "evolution_history.json"
    if not hist_path.exists():
        raise HTTPException(status_code=404, detail="Run history not found")
    data = json.loads(hist_path.read_text(encoding="utf-8"))
    return {"answer": _generate_local_explanation(data, req.question)}


@app.get("/api/runs/{run_id}/circuit")
def download_circuit(run_id: str) -> FileResponse:
    p = RUNS_DIR / run_id / "best_circuit.cir"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Circuit file not found")
    return FileResponse(path=p, filename=f"{run_id}_best_circuit.cir", media_type="text/plain")


@app.get("/api/runs/{run_id}/output")
def download_output(run_id: str) -> FileResponse:
    for name in ("best_output.wav", "best_output.dat"):
        p = RUNS_DIR / run_id / name
        if p.exists():
            return FileResponse(path=p, filename=f"{run_id}_{name}")
    raise HTTPException(status_code=404, detail="Output file not found")


@app.get("/api/runs/{run_id}/history")
def download_history(run_id: str) -> FileResponse:
    p = RUNS_DIR / run_id / "evolution_history.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="History JSON not found")
    return FileResponse(path=p, filename=f"{run_id}_history.json", media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
