"""Batch worker for ImageMasking.

Run by Slicer as:  PythonSlicer worker.py <job.json>
Prints one JSON object per line on stdout (progress/events) so the Slicer
module stays responsive and the user can leave the computer.
Sets whose output already matches their signature are skipped (resume).
Create the file <job.json>.stop to stop after the current image.

The markers of every set are read first, on the CPU and before SAM 2 is loaded, so
that problems with the marker target show within seconds. A set with "markers_only"
in its spec gets only that step: its masks stay as they are.
"""
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ImageMaskingLib import engine  # noqa: E402


def emit(**kw):
    print(json.dumps(kw), flush=True)


def main(job_path):
    with open(job_path) as f:
        job = json.load(f)
    options = job["options"]
    stop_file = job_path + ".stop"
    should_stop = lambda: os.path.exists(stop_file)  # noqa: E731

    todo, markers_only = [], []
    for s in job["sets"]:
        if s.get("markers_only") or options.get("markers_only"):
            markers_only.append(s)
            continue
        done = engine.read_done(s["out"])
        if done and done.get("signature") == s["signature"] and not options.get("force"):
            emit(type="set_skipped", set=s["name"], reason="already done with the same seeds and options")
        else:
            todo.append(s)
    emit(type="start", sets=[s["name"] for s in todo], images=sum(len(s["files"]) for s in todo),
         markers_only=[s["name"] for s in markers_only])
    if not todo and not markers_only:
        emit(type="all_done", seconds=0)
        return 0
    t0 = time.time()

    # ---- markers of every set, before the model is loaded
    try:
        import cv2
        cv2.setNumThreads(1)  # the photos of a set are read in parallel threads
    except Exception:
        pass
    workers = int(options.get("marker_workers") or min(8, os.cpu_count() or 1))
    markers = {}
    for s in markers_only + todo:
        if should_stop():
            break
        emit(type="markers_start", set=s["name"], images=len(s["files"]))
        try:
            result = engine.marker_step(s, options, should_stop=should_stop, workers=workers)
        except Exception as e:
            emit(type="markers_error", set=s["name"], message=str(e), trace=traceback.format_exc())
            continue
        if result is None:
            break
        markers[s["name"]] = result
        target = result.get("target") or {}
        emit(type="markers", set=s["name"], summary=engine.markerring.summary(result), status=target.get("status"),
             reason=target.get("reason"), warnings=target.get("warnings", []), channel=result.get("channel"),
             seen=bool(target.get("calibration")))
    if markers and not should_stop():
        try:
            chosen, others = engine.choose_scale_set(os.path.dirname(os.path.abspath(options["state_dir"])))
            if chosen:
                emit(type="log", message=f"Scale comes from {chosen} only ({chosen}/{engine.LAYOUT_FILE})"
                                         + (f"; not used for scale: {', '.join(others)}" if others else ""))
        except Exception as e:
            emit(type="log", message=f"The marker positions could not be saved: {e}")

    predictor = device = None
    if todo and not should_stop():
        device = options.get("device") or engine.best_device()
        emit(type="log", message=f"Loading {options['model']} on {device} ...")
        predictor = engine.build_video_predictor(options["model"], options["checkpoint"], device)

    for s in todo:
        if should_stop():
            break
        emit(type="set_start", set=s["name"], images=len(s["files"]), seeds=len(s["seeds"]))
        try:
            report = engine.run_set(
                s, options, predictor, device,
                log=lambda m: emit(type="log", message=m),
                progress=lambda k, n, name=s["name"]: emit(type="progress", set=name, done=k, total=n),
                should_stop=should_stop, markers=markers.get(s["name"]),
            )
            if report is not None:
                emit(type="set_done", set=s["name"], seconds=report["seconds"],
                     flagged=len(report["flagged"]), errors=len(report["errors"]))
        except Exception as e:
            emit(type="set_error", set=s["name"], message=str(e), trace=traceback.format_exc())
    if should_stop():
        emit(type="stopped")
        try:
            os.remove(stop_file)
        except OSError:
            pass
    emit(type="all_done", seconds=round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as e:  # e.g. model or package problems: tell Slicer, not only stderr
        emit(type="fatal", message=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        sys.exit(1)
