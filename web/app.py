import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import yaml
from flask import Flask, abort, jsonify, render_template, request, send_file

app = Flask(__name__)
RUNS_DIR = (Path(__file__).parent.parent / "runs").resolve()

deletion_jobs = {}
_size_cache = {}
_CACHE_TTL = 30


def get_dir_size(path: Path) -> int:
    cache_key = str(path)
    now = time.time()
    if cache_key in _size_cache and now - _size_cache[cache_key][1] < _CACHE_TTL:
        return _size_cache[cache_key][0]
    try:
        result = subprocess.run(
            ["du", "-sb", str(path)], capture_output=True, text=True, timeout=120
        )
        size = int(result.stdout.split()[0])
    except Exception:
        size = 0
    _size_cache[cache_key] = (size, now)
    return size


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1e12:
        return f"{size_bytes / 1e12:.1f} TB"
    if size_bytes >= 1e9:
        return f"{size_bytes / 1e9:.1f} GB"
    if size_bytes >= 1e6:
        return f"{size_bytes / 1e6:.1f} MB"
    if size_bytes >= 1e3:
        return f"{size_bytes / 1e3:.1f} KB"
    return f"{size_bytes} B"


def safe_path(*parts) -> Path:
    path = (RUNS_DIR / "/".join(parts)).resolve()
    if not str(path).startswith(str(RUNS_DIR)):
        abort(403, "Invalid path")
    if not path.exists():
        abort(404, "Path not found")
    return path


def parse_step(name: str) -> int | None:
    m = re.search(r"step_(\d+)", name)
    return int(m.group(1)) if m else None


def start_deletion_job(path: Path, description: str) -> str:
    job_id = str(uuid.uuid4())[:8]
    size = get_dir_size(path)
    deletion_jobs[job_id] = {
        "status": "running",
        "description": description,
        "path": str(path),
        "size": size,
        "size_human": format_size(size),
        "started_at": time.time(),
        "error": None,
    }

    def do_delete():
        try:
            if path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
            deletion_jobs[job_id]["status"] = "completed"
        except Exception as e:
            deletion_jobs[job_id]["status"] = "failed"
            deletion_jobs[job_id]["error"] = str(e)

    thread = threading.Thread(target=do_delete, daemon=True)
    thread.start()
    return job_id


# --- Routes ---


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/experiments")
def list_experiments():
    experiments = []
    for d in sorted(RUNS_DIR.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            runs = [r for r in d.iterdir() if r.is_dir()]
            experiments.append({
                "name": d.name,
                "num_runs": len(runs),
                "size": get_dir_size(d),
                "size_human": format_size(get_dir_size(d)),
            })
    return jsonify(experiments)


@app.route("/api/experiments/<name>/runs")
def list_runs(name):
    exp_path = safe_path(name)
    runs = []
    for d in sorted(exp_path.iterdir(), reverse=True):
        if d.is_dir():
            weights_path = d / "checkpoints" / "weights"
            state_path = d / "checkpoints" / "state"
            eval_path = d / "eval"
            runs.append({
                "timestamp": d.name,
                "size": get_dir_size(d),
                "size_human": format_size(get_dir_size(d)),
                "weights_size": get_dir_size(weights_path) if weights_path.exists() else 0,
                "weights_size_human": format_size(get_dir_size(weights_path)) if weights_path.exists() else "0 B",
                "state_size": get_dir_size(state_path) if state_path.exists() else 0,
                "state_size_human": format_size(get_dir_size(state_path)) if state_path.exists() else "0 B",
                "eval_size": get_dir_size(eval_path) if eval_path.exists() else 0,
                "eval_size_human": format_size(get_dir_size(eval_path)) if eval_path.exists() else "0 B",
                "has_checkpoints": weights_path.exists(),
                "has_eval": eval_path.exists(),
            })
    return jsonify(runs)


@app.route("/api/runs/<experiment>/<timestamp>/checkpoints")
def list_checkpoints(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    weights_path = run_path / "checkpoints" / "weights"
    state_path = run_path / "checkpoints" / "state"

    steps = {}

    if weights_path.exists():
        for f in weights_path.iterdir():
            if f.suffix == ".pt":
                step = parse_step(f.name)
                if step is not None:
                    steps.setdefault(step, {"step": step})
                    steps[step]["weight_size"] = f.stat().st_size
                    steps[step]["weight_size_human"] = format_size(f.stat().st_size)
                    steps[step]["has_weight"] = True

    if state_path.exists():
        for d in state_path.iterdir():
            if d.is_dir():
                step = parse_step(d.name)
                if step is not None:
                    steps.setdefault(step, {"step": step})
                    steps[step]["state_size"] = get_dir_size(d)
                    steps[step]["state_size_human"] = format_size(get_dir_size(d))
                    steps[step]["has_state"] = True

    result = sorted(steps.values(), key=lambda x: x["step"])
    for s in result:
        s.setdefault("has_weight", False)
        s.setdefault("has_state", False)
        s.setdefault("weight_size", 0)
        s.setdefault("weight_size_human", "0 B")
        s.setdefault("state_size", 0)
        s.setdefault("state_size_human", "0 B")
    return jsonify(result)


@app.route("/api/runs/<experiment>/<timestamp>/checkpoints/<int:step>", methods=["DELETE"])
def delete_checkpoint(experiment, timestamp, step):
    run_path = safe_path(experiment, timestamp)
    delete_type = request.args.get("type", "both")
    jobs = []

    step_str = f"step_{step:06d}"
    weight_file = run_path / "checkpoints" / "weights" / f"{step_str}.pt"
    state_dir = run_path / "checkpoints" / "state" / step_str

    if delete_type in ("weights", "both") and weight_file.exists():
        jobs.append(start_deletion_job(weight_file, f"Delete weight {step_str}"))

    if delete_type in ("state", "both") and state_dir.exists():
        jobs.append(start_deletion_job(state_dir, f"Delete state {step_str}"))

    if not jobs:
        abort(404, "Nothing to delete")
    return jsonify({"job_ids": jobs})


@app.route("/api/runs/<experiment>/<timestamp>/checkpoints/keep-last", methods=["POST"])
def keep_last_checkpoints(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    data = request.get_json()
    n = data.get("n", 1)
    delete_type = data.get("type", "both")

    weights_path = run_path / "checkpoints" / "weights"
    state_path = run_path / "checkpoints" / "state"
    jobs = []

    if delete_type in ("weights", "both") and weights_path.exists():
        weight_files = sorted(weights_path.glob("step_*.pt"), key=lambda f: parse_step(f.name) or 0)
        for f in weight_files[:-n]:
            jobs.append(start_deletion_job(f, f"Delete weight {f.stem}"))

    if delete_type in ("state", "both") and state_path.exists():
        state_dirs = sorted(
            [d for d in state_path.iterdir() if d.is_dir() and parse_step(d.name)],
            key=lambda d: parse_step(d.name) or 0,
        )
        for d in state_dirs[:-n]:
            jobs.append(start_deletion_job(d, f"Delete state {d.name}"))

    return jsonify({"job_ids": jobs, "deleted_count": len(jobs)})


@app.route("/api/runs/<experiment>/<timestamp>/states", methods=["DELETE"])
def delete_all_states(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    state_path = run_path / "checkpoints" / "state"
    if not state_path.exists():
        abort(404, "No states directory")
    job_id = start_deletion_job(state_path, f"Delete all states for {experiment}/{timestamp}")
    return jsonify({"job_id": job_id})


@app.route("/api/runs/<experiment>/<timestamp>", methods=["DELETE"])
def delete_run(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    job_id = start_deletion_job(run_path, f"Delete run {experiment}/{timestamp}")
    return jsonify({"job_id": job_id})


@app.route("/api/runs/<experiment>/<timestamp>/eval")
def list_eval_videos(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    eval_path = run_path / "eval"
    if not eval_path.exists():
        return jsonify([])

    videos_by_step = {}
    for f in sorted(eval_path.glob("*.mp4")):
        step = parse_step(f.name)
        if step is not None:
            videos_by_step.setdefault(step, [])
            videos_by_step[step].append({
                "filename": f.name,
                "size": f.stat().st_size,
                "size_human": format_size(f.stat().st_size),
            })

    result = [{"step": step, "videos": vids} for step, vids in sorted(videos_by_step.items())]
    return jsonify(result)


@app.route("/api/runs/<experiment>/<timestamp>/eval/video/<filename>")
def serve_video(experiment, timestamp, filename):
    run_path = safe_path(experiment, timestamp)
    video_path = run_path / "eval" / filename
    if not video_path.exists() or not video_path.suffix == ".mp4":
        abort(404)
    return send_file(video_path, mimetype="video/mp4", conditional=True)


@app.route("/api/runs/<experiment>/<timestamp>/config")
def get_config(experiment, timestamp):
    run_path = safe_path(experiment, timestamp)
    config_path = run_path / "config.yaml"
    if not config_path.exists():
        abort(404, "No config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return jsonify(config)


@app.route("/api/jobs")
def list_jobs():
    return jsonify(deletion_jobs)


@app.route("/api/jobs/<job_id>")
def get_job(job_id):
    if job_id not in deletion_jobs:
        abort(404)
    return jsonify(deletion_jobs[job_id])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
