"""Jobs sent to NodeODM nodes: the list the panel shows, the questions asked of a node, and the two pieces of
work that are done in a process of their own (no Slicer dependency).

    <python> jobs.py submit <request file>    uploads the files and creates the task
    <python> jobs.py fetch  <request file>    downloads the results, checks them, removes the task from the node

Both print one JSON object per line: {"progress": percent} while they work, then {"uuid": ...} (submit) or
{"model": path, "removed": bool} (fetch), or {"error": text}. Why a process: an upload or a download takes
minutes, and on Slicer's main thread the application would stand still for that long (see estimatejob.py for
why a thread is no use either).

A node is {"ip", "port", "token"}; the token is empty for a node without one.

A job is a dict:
    id             this module's own name for it (the node's uuid exists only once the upload is done)
    name           task name on the node, and of the results folder WebODM_<name>
    node           where it was sent
    uuid           the node's task, None while uploading
    state          one of the constants below
    progress       percent of the upload, of the task or of the download, according to the state
    note           why it failed, or what else the user should know
    images_folder  the masked photos it was made from
    output_folder  where the results go (absolute)
    created        local time, ISO
    record         what the task record beside the results needs (options, scale set, ...)
    undownloaded   True for a job that finished on the node but whose results could not be downloaded
Keys that start with "_" exist only while the panel is up and are not saved.
"""
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid as uuidlib

UPLOADING, QUEUED, RUNNING, DOWNLOADING = "uploading", "queued", "running", "downloading"
DONE, FAILED, CANCELED = "done", "failed", "canceled"
OPEN = (UPLOADING, QUEUED, RUNNING, DOWNLOADING)      # still on its way
ON_NODE = (QUEUED, RUNNING)                           # the node is asked about these

# NodeODM's status codes
_CODES = {10: QUEUED, 20: RUNNING, 30: FAILED, 40: DONE, 50: CANCELED}


class NodeError(Exception):
    """The node answered, with an error: its own, a proxy's, a refused token. It says nothing about a task."""


class NodeGone(NodeError):
    """The node answered that it does not have the task (any more). Only this means the task is gone."""


class NodeSilent(Exception):
    """The node did not answer."""


# ------------------------------------------------------------------ the list
def new_job(name, node, images_folder, output_folder, record=None, created=None):
    import datetime
    return {"id": uuidlib.uuid4().hex, "name": name, "node": dict(node), "uuid": None, "state": UPLOADING,
            "progress": 0, "note": "", "images_folder": images_folder, "output_folder": output_folder,
            "created": created or datetime.datetime.now().isoformat(timespec="seconds"), "record": record or {}}


def load(path):
    """The saved jobs, oldest first; an unreadable file is an empty list."""
    try:
        with open(path) as f:
            found = json.load(f)
        return [job for job in found if isinstance(job, dict) and job.get("id")]
    except Exception:
        return []


def save(path, jobs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kept = [{k: v for k, v in job.items() if not k.startswith("_")} for job in jobs]
    temporary = path + ".part"
    with open(temporary, "w") as f:
        json.dump(kept, f, indent=1)
    os.replace(temporary, path)


def after_restart(jobs):
    """What a new session can still know of the saved jobs: an upload that was under way is gone with the
    session that ran it; a download that was under way is started again when the node is asked next."""
    for job in jobs:
        if job["state"] == UPLOADING:
            job["state"], job["note"] = FAILED, "upload interrupted"
        elif job["state"] == DOWNLOADING:
            job["state"] = RUNNING
    return jobs


def node_text(node):
    return "%s:%s" % (node["ip"], node["port"])


def state_text(job):
    """What the State column says."""
    state, percent = job["state"], int(round(job.get("progress") or 0))
    if state == UPLOADING:
        text = "Uploading %d%%" % percent
    elif state == QUEUED:
        text = "Queued"
    elif state == RUNNING:
        text = "Running %d%%" % percent
    elif state == DOWNLOADING:
        text = "Downloading %d%%" % percent
    elif state == DONE:
        text = "Done"
    elif state == FAILED:
        text = "Failed"
    else:
        text = "Canceled"
    if job.get("note"):
        text += ": " + job["note"] if state in (FAILED, CANCELED, DONE) else " (%s)" % job["note"]
    return text


def model_file(output_folder):
    """The textured model of a results folder, or None."""
    folder = os.path.join(output_folder, "odm_texturing")
    try:
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".obj"))
    except OSError:
        return None
    return os.path.join(folder, names[0]) if names else None


# ------------------------------------------------------------------ the node
def _url(node, path, query=None):
    query = dict(query or {})
    if node.get("token"):
        query["token"] = node["token"]
    return "http://%s:%s%s%s" % (node["ip"], node["port"], path, "?" + urllib.parse.urlencode(query) if query else "")


def _ask(node, path, query=None, post=None, timeout=4):
    """The node's answer to one question, as parsed JSON."""
    data = json.dumps(post).encode() if post is not None else None
    request = urllib.request.Request(_url(node, path, query), data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            found = json.loads(answer.read().decode())
    except urllib.error.HTTPError as e:
        try:
            found = json.loads(e.read().decode())
        except Exception:
            raise NodeError("the node answered %s" % e.code)
    except Exception as e:
        raise NodeSilent(str(e))
    if isinstance(found, dict) and found.get("error"):
        raise NodeError(str(found["error"]))
    return found


def node_info(node, timeout=4):
    return _ask(node, "/info", timeout=timeout)


def _about_task(uuid, ask):
    """ask(), with the node's "<uuid> not found" told apart from every other error (NodeGone)."""
    try:
        return ask()
    except NodeError as e:
        if uuid and str(uuid) in str(e) and "not found" in str(e).lower():
            raise NodeGone(str(e))
        raise


def task_info(node, uuid, from_line=None, timeout=4):
    """{"state", "progress", "error", "name", "lines"}: lines is the task's output from from_line on (None = not asked)."""
    found = _about_task(uuid, lambda: _ask(node, "/task/%s/info" % uuid,
                                           {"with_output": from_line} if from_line is not None else None,
                                           timeout=timeout))
    status = found.get("status") or {}
    return {"state": _CODES.get(status.get("code"), RUNNING), "progress": found.get("progress") or 0,
            "error": status.get("errorMessage") or "", "name": found.get("name") or "",
            "lines": found.get("output") if from_line is not None else None}


def task_cancel(node, uuid, timeout=10):
    return _about_task(uuid, lambda: _ask(node, "/task/cancel", post={"uuid": uuid}, timeout=timeout))


def task_remove(node, uuid, timeout=30):
    """Delete the task and every file of it on the node."""
    return _about_task(uuid, lambda: _ask(node, "/task/remove", post={"uuid": uuid}, timeout=timeout))


def task_list(node, timeout=4):
    return [entry["uuid"] for entry in _ask(node, "/task/list", timeout=timeout) if entry.get("uuid")]


# ------------------------------------------------------------------ work in a process of its own
def _say(**what):
    sys.stdout.write(json.dumps(what) + "\n")
    sys.stdout.flush()


def _progress():
    """A progress callback that says a percentage only when it has moved by a whole percent."""
    last = [-1]

    def callback(percent):
        if int(percent) != last[0]:
            last[0] = int(percent)
            _say(progress=last[0])
    return callback


def _pyodm_node(node):
    from pyodm import Node
    return Node(node["ip"], int(node["port"]), node.get("token") or "")


def submit(request):
    """request: node, files, options, name, outputs."""
    task = _pyodm_node(request["node"]).create_task(
        files=request["files"], options=request["options"], name=request["name"], progress_callback=_progress(),
        # NodeODM's own step after ODM only builds a web point-cloud viewer.
        skip_post_processing=True, outputs=request.get("outputs") or [])
    _say(uuid=task.uuid)


def _into_place(part, out):
    """Move a complete download from its own folder to the results folder. Results of the same task that are
    already there are replaced, one entry at a time; nothing else in that folder is touched."""
    if not os.path.exists(out):
        os.rename(part, out)
        return
    for name in os.listdir(part):
        target = os.path.join(out, name)
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target)
        elif os.path.lexists(target):
            os.remove(target)
        shutil.move(os.path.join(part, name), target)
    os.rmdir(part)


def fetch(request):
    """request: node, uuid, out, remove. The results are downloaded into a folder of their own beside `out` and
    moved into place only when the model is among them, so that a model already in `out` can never make an
    incomplete download count as a finished one. The task is removed from the node only after that."""
    out = os.path.normpath(request["out"])
    part = out + ".part"
    if os.path.isdir(part):
        shutil.rmtree(part)                               # what an interrupted download left
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    task = _pyodm_node(request["node"]).get_task(request["uuid"])
    try:
        task.download_assets(part, progress_callback=_progress())
        if model_file(part) is None:
            raise RuntimeError("no model among the downloaded results")
        _into_place(part, out)
    except Exception:
        shutil.rmtree(part, ignore_errors=True)
        raise
    model = model_file(out)
    removed = False
    if request.get("remove"):
        try:
            removed = bool(task.remove())
        except Exception:
            removed = False
    _say(model=model, removed=removed)


if __name__ == "__main__":
    try:
        with open(sys.argv[2]) as f:
            {"submit": submit, "fetch": fetch}[sys.argv[1]](json.load(f))
    except Exception as e:
        _say(error="%s" % (str(e) or type(e).__name__))
        sys.exit(1)
