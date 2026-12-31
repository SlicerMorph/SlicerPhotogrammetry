"""The panel's estimate lines, worked out in a process of its own (no Slicer dependency).

    <python> estimatejob.py '<request as JSON>'      prints the result as JSON

Why a process: the work reads photos and masks, asks the node and asks Docker, which takes a second or more, so it
must not run on Slicer's main thread. A thread of Slicer's Python is no use either: while the application sits idle
its main thread keeps Python to itself, and such a thread stands still (the search of a small folder then ran into
its time limit and was reported as "very large"). A child process is not affected by either.

request: folder, ip, port, threads, quality, mesh_size,
         limits   None (no limits) or {"memory": GB or None, "disk": GB or None}; None = take what the node offers
         known    None, or {"key": [folder, photos, masks], "found": memory.survey() result} from an earlier answer,
                  used again when the folder still holds the same number of photos and masks
result:  texts    [memory text, memory style, disk text, disk style, what the limits cost, its style]
         tips     [memory, disk, limits]: the longer account behind each line, for its tooltip
         limits   [disk GB, memory GB] in use, or None
         key, found   for 'known' of the next request
         node     [memory installed GB, memory free GB, processors] of the node, or None when it does not answer
         sets     number of photo sets in the folder
"""
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ODMLib import memory, pipeline, scale

ALARM = "color: #c0392b; font-weight: bold;"
SEARCH_SECONDS = 5      # a folder that takes longer to list is not a folder of masked images


def node_resources(ip, port, timeout=2, token=""):
    """(memory installed GB, memory free GB, processors) of the node, or None when it does not answer."""
    try:
        query = "?token=" + urllib.parse.quote(token) if token else ""
        with urllib.request.urlopen("http://%s:%s/info%s" % (ip, port, query), timeout=timeout) as answer:
            info = json.loads(answer.read().decode())
        return info["totalMemory"] / 2.0 ** 30, info["availableMemory"] / 2.0 ** 30, info.get("cpuCores")
    except Exception:
        return None


def node_disk_free(ip, port):
    """(GB free, folder) where a node on this computer keeps its tasks, or (None, None): another computer's disk
    cannot be asked."""
    try:
        if ip not in ("127.0.0.1", "localhost"):
            return None, None
        container = pipeline.local_container_on_port(port)
        folder = pipeline.container_data_folder(container) if container else None
        if not folder:
            return None, None
        return shutil.disk_usage(folder).free / 2.0 ** 30, folder
    except Exception:
        return None, None


def resolve_limits(request, installed_gb, disk_free_gb):
    """(disk GB, memory GB): the user's value, else what the node offers; 0 = no limit."""
    offered_memory, offered_disk = memory.limits_for_node(installed_gb, disk_free_gb)
    return (request["disk"] if request.get("disk") is not None else offered_disk,
            request["memory"] if request.get("memory") is not None else offered_memory)


def survey(folder, known=None, limit_seconds=SEARCH_SECONDS):
    """(key, memory.survey() result or None) of the folder; `known` is used again when nothing was added or removed."""
    if not folder or not os.path.isdir(folder):
        return None, None
    photos, masks = scale.upload_files(folder, limit_seconds=limit_seconds)
    key = [folder, len(photos), len(masks)]
    if known and list(known.get("key") or []) == key:
        return key, known.get("found")
    return key, (memory.survey(photos, masks) if photos else None)


def run(request):
    texts = ["", "", "", "", "", ""]
    tips = ["", "", ""]
    limits = key = found = resources = None
    sets = 0
    try:
        resources = node_resources(request["ip"], request["port"], token=request.get("token") or "")
        installed, free = (resources[0], resources[1]) if resources else (None, None)
        disk_free, where = node_disk_free(request["ip"], request["port"])
        if request.get("limits") is not None:
            limits = list(resolve_limits(request["limits"], installed, disk_free))
        key, found = survey(request.get("folder"), request.get("known"))
        sets = len(scale.find_sets(request.get("folder")))
        if found:
            threads = int(request["threads"])
            if resources and resources[2]:
                threads = min(threads, int(resources[2]))
            # the thread count the task will be sent with: lowered when a step that grows with threads would not fit
            est = memory.for_node(found, threads, request["quality"], int(request["mesh_size"]), installed, limits)
            plain = memory.estimate(found, est["threads"], request["quality"], int(request["mesh_size"]), installed)
            plan = est["plan"]
            texts[0] = memory.summary(est, installed, free, limits[1] if limits else None)
            texts[1] = ALARM if memory.exceeds(est, installed, free) or (limits and limits[1] and est["peak_gb"] > limits[1]) else ""
            tips[0] = memory.memory_tooltip(est, installed, limits[1] if limits else None)
            need = memory.disk(found, request["quality"], est["in_groups"], plan["scale"] if plan else 1.0)
            texts[2] = memory.disk_summary(need, disk_free, where, limits[0] if limits else None)
            texts[3] = ALARM if disk_free is not None and need > disk_free else ""
            tips[1] = memory.disk_tooltip(disk_free, where, limits[0] if limits else None)
            if limits is not None:
                texts[4] = memory.fit_summary(est, plain) if plan else "Nothing: no limit is set."
                texts[5] = ALARM if plan and plan["cannot"] else ""
                tips[2] = memory.fit_tooltip(plan)
    except Exception as e:
        texts = ["could not be estimated (%s)" % e, "", "", "", "", ""]
    return {"texts": texts, "tips": tips, "limits": limits, "key": key, "found": found,
            "node": list(resources) if resources else None, "sets": sets}


if __name__ == "__main__":
    print(json.dumps(run(json.loads(sys.argv[1]))))
