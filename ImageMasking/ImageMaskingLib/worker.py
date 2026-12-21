"""Batch worker for ImageMasking.

Run by Slicer as:  PythonSlicer worker.py <job.json>
Prints one JSON object per line on stdout (progress/events) so the Slicer
module stays responsive and the user can leave the computer.
Sets whose output already matches their signature are skipped (resume).
Create the file <job.json>.stop to stop after the current image.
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

    todo = []
    for s in job["sets"]:
        done = engine.read_done(s["out"])
        if done and done.get("signature") == s["signature"] and not options.get("force"):
            emit(type="set_skipped", set=s["name"], reason="already done with the same seeds and options")
        else:
            todo.append(s)
    emit(type="start", sets=[s["name"] for s in todo], images=sum(len(s["files"]) for s in todo))
    if not todo:
        emit(type="all_done", seconds=0)
        return 0

    device = options.get("device") or engine.best_device()
    t0 = time.time()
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
                should_stop=should_stop,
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
