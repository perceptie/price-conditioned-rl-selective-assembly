"""Independently decode the raw J5 NumPy files and validate them on the workstation."""
from array import array
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import sys
import zipfile


def member(archive, name):
    blob = archive.read(name + ".npy")
    if blob[:7] != b"\x93NUMPY\x01":
        raise ValueError("Expected NPY version 1.0")
    size = int.from_bytes(blob[8:10], "little")
    return ast.literal_eval(blob[10:10+size].decode()), blob[10+size:]


def numbers(archive, name, descriptor, code):
    header, raw = member(archive, name)
    assert header["descr"] == descriptor and header["shape"] == (10000,)
    result = array(code, raw)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def quantile(sorted_data, probability):
    position = (len(sorted_data)-1) * probability
    i = int(position)
    return sorted_data[i] + (sorted_data[math.ceil(position)]-sorted_data[i])*(position-i)


def check(base):
    lat = base / "latency"
    assert len(list(lat.glob("*/warm_*.complete.json"))) == 80
    assert len(list(lat.glob("*/cold_*.complete.json"))) == 140
    details = []
    for mode in ("static", "pd"):
        for engine, models in (("MASC",1),("LG-PPO",1),("LG-PPO",5)):
            cpu = lat / f"{engine}_{mode}_cpu_{models}_False" / f"{engine}_{mode}_cpu_{models}_0.npz"
            with zipfile.ZipFile(cpu) as archive:
                actions = member(archive, "action")
                prices = member(archive, "station_price")
                priorities = numbers(archive,"priority","<f8","d")
            for folder in sorted(lat.glob(f"{engine}_{mode}_*_{models}_*")):
                times = []
                errors = []
                for path in sorted(folder.glob("*.npz")):
                    with zipfile.ZipFile(path) as archive:
                        assert member(archive,"action") == actions and member(archive,"station_price") == prices
                        values = numbers(archive,"priority","<f8","d")
                        delta = [abs(a-b) for a,b in zip(values,priorities)]
                        assert all(d <= 1e-7+1e-5*abs(b) for d,b in zip(delta,priorities))
                        errors.append(max(delta))
                        totals = numbers(archive,"total_ns","<i8","q")
                        assert min(totals) > 0
                        times.extend(totals)
                assert len(times) == 50000
                times.sort()
                details.append({"configuration":folder.name,"decision_count":len(times),
                                "p50_p95_p99_us":[quantile(times,v)/1000 for v in (.5,.95,.99)],
                                "max_us":times[-1]/1000,"over_1200ms":sum(x>=1200000000 for x in times),
                                "max_priority_difference":max(errors)})
    count = sum(v["decision_count"] for v in details)
    assert count == 800000 and len(details) == 16
    record = {"verification_host":"local workstation","raw_actions_checked":count,"raw_prices_checked":count,
              "action_or_price_mismatches":0,"max_priority_difference":max(v["max_priority_difference"] for v in details),
              "priority_atol":1e-7,"priority_rtol":1e-5,"at_or_over_1200ms":sum(v["over_1200ms"] for v in details),
              "trace_sha256":hashlib.sha256((lat/"trace.json.gz").read_bytes()).hexdigest(),"configurations":details}
    destination = base / "resources/J5_local_raw_validation.json"
    if destination.exists():
        previous = json.loads(destination.read_text())
        previous.pop("utc")
        assert previous == record
    else:
        record["utc"] = datetime.now(timezone.utc).isoformat()
        destination.write_text(json.dumps(record,indent=2)+"\n")
    return destination

