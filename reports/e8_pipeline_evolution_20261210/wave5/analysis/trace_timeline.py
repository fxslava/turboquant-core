"""Join Wave 5 CAModel issue, admission and retirement logs and draw a Gantt."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import html
from itertools import accumulate, combinations
import json
from pathlib import Path
import re


ROW = re.compile(
    r"\[(\d+)\] \(PC: (0x[0-9a-f]+)\)\s+(\w+)\s+: "
    r"\(Binary: ([^)]+)\) \(ID:\s*(\d+)\)\s+(\w+)\s*(.*)"
)
CCU = re.compile(
    r"(\d+): \[(ISSUE|EXECUTE) INSTR\] instr\.name=(\w+) "
    r"instr\.pc=(0x[0-9a-f]+) instr\.id=(\d+)"
)
ROLE_NAME = re.compile(r"core(\d+)\.(cubecore|veccore)(\d+)\.instr_log\.dump")
ISA_SYMBOL = re.compile(r"^([\da-f]+) <([^>]+)>:")
ISA_OP = re.compile(r"^\s*([\da-f]+):\s+([\da-f]+)\s+([A-Z][\w.]*)\s*(.*)")
FLAG = re.compile(r"^PIPE:(\w+), TRIGGER PIPE:(\w+), FLAG ID:(\d+|0x[\da-f]+), #V:(\d+)")
TARGET = re.compile(r"\baddr:\s*(0x[\da-f]+)")
VF_ELAPSED = re.compile(r"vf_real_execute_time:\s*(\d+)")
CCU_HAZARD = re.compile(r"(\d+): \[ISSUE INSTR\] general hazard failed\.")
CCU_VF_DISPATCH = re.compile(r"(\d+) Pushing (VF(?:_SIMT)?) to peek_queue: pc:(0x[\da-f]+), id:(0x[\da-f]+)")
DMA_SOURCE = re.compile(r"\bSrc:(\w+), Dst:(\w+)")


@dataclass(frozen=True)
class Record:
    tick: int
    pc: int
    pipe: str
    binary: str
    identity: int
    opcode: str
    operands: str

    @property
    def key(self):
        return self.pc, self.pipe, self.identity, self.opcode, self.binary

    @property
    def ccu_key(self):
        return self.pc, self.identity, self.opcode


def rows(path):
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if line.endswith("\n") and (match := ROW.search(line)):
                tick, pc, pipe, binary, identity, opcode, operands = match.groups()
                yield Record(int(tick), int(pc, 16), pipe, binary.strip(), int(identity), opcode, operands)


def selected(record, include_scalar=False):
    return (
        record.opcode in {"END", "VF", "VF_SIMT", "DSB", "DCCI", "SET_FLAG"}
        or "WAIT_FLAG" in record.opcode
        or "CROSS_CORE" in record.opcode
        or record.opcode.startswith("PIPE_BAR")
        or record.pipe in {"MTE1", "MTE2", "MTE3", "FIX", "FIXP", "M", "CUBE", "MATRIX"}
           and record.opcode != "MOV_SPR_XN"
        or include_scalar and record.pipe == "SCALAR"
    )


def ccu_timings(path, identities, watched_pcs):
    """The immediately following same-tick failure belongs to an issue attempt."""
    attempts, issued, dispatch = {}, {}, {}
    pending = None
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if match := CCU.search(line):
                tick, action, opcode, pc, ident = match.groups()
                tick, key = int(tick), (int(pc, 16), int(ident), opcode)
                pending = None
                if key not in identities and key[0] not in watched_pcs:
                    continue
                if action == "EXECUTE":
                    issued.setdefault(key, tick)
                else:
                    attempts.setdefault(key, {"first": tick, "last_retry": None, "retries": 0})
                    pending = key, tick
                continue
            if match := CCU_VF_DISPATCH.search(line):
                tick, opcode, pc, ident = match.groups()
                key = int(pc, 16), int(ident, 16), opcode
                if key in identities or key[0] in watched_pcs:
                    dispatch.setdefault(key, int(tick))
            if (match := CCU_HAZARD.search(line)) and pending:
                key, tick = pending
                if int(match[1]) == tick:
                    attempts[key]["retries"] += 1
                    attempts[key]["last_retry"] = tick
                pending = None
    return attempts, issued, dispatch


class Isa:
    def __init__(self, path):
        self.symbols, self.instructions, self.encodings = {}, {}, {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if match := ISA_SYMBOL.match(line):
                self.symbols[int(match[1], 16)] = match[2]
            if match := ISA_OP.match(line):
                offset = int(match[1], 16)
                self.encodings[offset] = match[2]
                self.instructions[offset] = match[3], match[4]

    def matches(self, record, base):
        encoding = self.encodings.get(record.pc - base, "")
        return encoding.endswith(record.binary.removeprefix("0x"))

    def ccu_pipe(self, offset):
        op = self.instructions.get(offset, ("", ""))[0]
        if op.startswith("MOV_L1_TO_BT"):
            return "MTE1"
        if op.startswith("FIX_L0C"):
            return "FIXP"
        if op.startswith("MMAD"):
            return "Cube"
        if op.startswith("MOV_OUT_TO_L1_ALIGN_V2.b32"):
            return "MTE2"
        if op in {"VF", "VF_SIMT"}:
            return "PUSHQ"
        return None

    def vf_target(self, offset):
        # Both frozen objects use MOV reg,PC; MOVI; two NOPs; SHLI #2; ADD; VF.
        move_pc = self.instructions.get(offset - 24, ("", ""))
        move_offset = self.instructions.get(offset - 20, ("", ""))
        if move_pc[0] == "MOV" and move_pc[1].endswith(", PC") and move_offset[0] == "MOVI":
            if match := re.search(r"#(\d+)$", move_offset[1]):
                return offset - 24 + int(match[1]) * 4
        return None


def vf_phase(symbol):
    if "e8_fullorbit" in symbol:
        if "RankVF" in symbol and (axis := re.search(r"EEELj([0-7])EEE", symbol)):
            return f"orbit rank axis {axis[1]}" if axis[1] != "7" else "orbit sign axis 7"
        for token, phase in (
            ("CanonicalVF", "canonical sort"), ("MipsVF", "64-channel MIPS"),
            ("RestoreVF", "orbit restore"), ("LabelInitVF", "orbit rank initialization"),
            ("LabelVF", "packed label store"),
        ):
            if token in symbol:
                return phase
    for token, phase in (
        ("PrepareSeedsVF", "seed ranking"), ("SearchFiniteVF", "finite root search"),
        ("SearchPartitionsVF", "partitioned root search"), ("ReducePartitionsVF", "partition reduction"),
        ("CheckMemberVF", "top-1 membership"), ("CompactVF", "query compaction"),
        ("SearchCompactedVF", "compacted root search"), ("ReduceScatterVF", "partition reduction and scatter"),
        ("PrepareCanonicalVF", "canonical query pack"), ("CanonicalVF", "seed canonicalize"),
        ("MipsVF", "seed ranking"), ("RestoreVF", "seed restore"),
        ("TransposeQueryVF", "query layout"), ("QuerySoAVF", "query layout"),
        ("HadamardStepVF", "rotation"), ("ApplySignsVF", "rotation signs"),
        ("CastIntrinsicsImplVFIfDh", "prototype FP16 to FP32"), ("CastIntrinsics", "BF16 to FP32"),
        ("VecBinaryScalar", "rotation scaling"), ("NormalizeSum", "sigma reduce"),
        ("NormalizeScale", "sigma and reciprocal"), ("NormalizeDivide", "normalize"),
        ("SigmaPack", "sigma pack"), ("PaddingAndSigma", "sigma pack and padding"),
    ):
        if token in symbol:
            return phase
    return "unmapped VF"


def stage(record, isa, base):
    offset = record.pc - base
    compiled_op, _ = isa.instructions.get(offset, ("", ""))
    if record.opcode in {"VF", "VF_SIMT"}:
        match = TARGET.search(record.operands)
        target = int(match[1], 16) - base if match else isa.vf_target(offset)
        symbol = isa.symbols.get(target, "")
        return ("SIMT" if record.opcode == "VF_SIMT" else "SIMD", vf_phase(symbol), target, symbol)
    if record.opcode == "END":
        return "Scalar", "END", None, ""
    if "WAIT_FLAG" in record.opcode or "CROSS_CORE" in record.opcode or record.opcode == "SET_FLAG":
        return "Flags", record.opcode, None, ""
    if record.opcode.startswith(("DSB", "PIPE_BAR")):
        return "Barrier", record.opcode, None, ""
    if record.opcode == "DCCI":
        return "Scalar", "cache writeback", None, ""
    if record.pipe == "SCALAR":
        return "Scalar", "scalar instruction", None, ""
    dma = DMA_SOURCE.search(record.operands)
    direction = "→".join(dma.groups()) if dma else compiled_op or record.opcode
    if compiled_op.startswith("MMAD") or record.opcode.startswith("MMAD"):
        phase = "rotation MMAD" if "bf16" in compiled_op else "projection MMAD"
        return "Cube", phase, None, ""
    if record.pipe in {"FIX", "FIXP"} or compiled_op.startswith("FIX_L0C"):
        first_landing = min((address for address, info in isa.instructions.items()
                             if info[0].startswith("FIX_L0C")), default=None)
        phase = "rotation landing" if offset == first_landing else "projection landing"
        return "Fixpipe", phase, None, ""
    if record.pipe == "MTE2" and compiled_op == "MOV_OUT_TO_L1_ALIGN_V2.b32":
        return "MTE2", "bias GM→L1", None, ""
    if compiled_op.startswith("MOV_L1_TO_BT"):
        return "MTE1", "bias L1→BiasTable", None, ""
    return record.pipe, direction, None, ""


def intervals(members):
    union = []
    for low, high in sorted(members):
        if low >= high:
            continue
        if union and low <= union[-1][1]:
            union[-1][1] = max(union[-1][1], high)
        else:
            union.append([low, high])
    return union


def intersections(left, right):
    pos = other = 0
    while pos < len(left) and other < len(right):
        lo = max(left[pos][0], right[other][0])
        hi = min(left[pos][1], right[other][1])
        if lo < hi:
            yield lo, hi
        if left[pos][1] <= right[other][1]:
            pos += 1
        else:
            other += 1


def vector_record(record):
    return record.pipe.startswith("RVEC") and not re.search(r"\[prdctMask:0+\]", record.operands)


def vector_observations(path, windows):
    """Count records per interval with a single streaming histogram pass."""
    edges = sorted({edge for window in windows for edge in window})
    counts = [0] * (len(edges) + 1)
    execution_retirements = set()
    for record in rows(path):
        if vector_record(record):
            counts[bisect_right(edges, record.tick)] += 1
            if record.pipe == "RVECEX" and edges[0] <= record.tick < edges[-1]:
                execution_retirements.add(record.tick)
    before = dict(zip(edges, accumulate(counts)))
    return {window: before[window[1]] - before[window[0]] for window in windows}, execution_retirements


def flag_pairs(events):
    tokens, edges, missing = defaultdict(list), [], []
    completed = [item for item in events if item["retired"] is not None and item["flag_route"]]
    completed.sort(key=lambda item: (item["retired"], item["opcode"] != "SET_FLAG", item["id"]))
    for item in completed:
        route = tuple(item["flag_route"])
        if item["opcode"] == "SET_FLAG":
            tokens[route].append(item)
        elif tokens[route]:
            token = tokens[route].pop(0)
            edges.append({"route": route, "set_id": token["id"], "wait_id": item["id"],
                          "set_retired": token["retired"], "wait_retired": item["retired"]})
        else:
            missing.append(item["id"])
    return {"paired": edges, "waits_with_unobserved_set": missing,
            "sets_without_observed_wait": [item["id"] for queue in tokens.values() for item in queue]}


def read_role(path, isa, role, include_scalar=False):
    prefix = path.name.removesuffix(".instr_log.dump")
    stem = path.parent / prefix
    popped_path = stem.with_name(stem.name + ".instr_popped_log.dump")
    ccu_path = stem.with_name(stem.name + ".ccu_log.dump")
    admission, retirement, census = {}, {}, Counter()
    kernel_ends, last_vector = [], None
    base = first_admission = None
    for record in rows(popped_path):
        if base is None and record.opcode == "MOV_XD_SPR" and "SPR:PARA_BASE" in record.operands:
            base, first_admission = record.pc, record.tick
        if selected(record, include_scalar):
            admission.setdefault(record.key, record)
    if base is None:
        raise ValueError(f"{prefix}: missing first PARA_BASE admission")
    last_observed = first_admission
    for record in rows(path):
        last_observed = max(last_observed, record.tick)
        census[record.pipe] += 1
        if vector_record(record) and (last_vector is None or record.tick >= last_vector.tick):
            last_vector = record
        if record.opcode == "END":
            kernel_ends.append(record.tick)
        if selected(record, include_scalar) and (record.key not in retirement or retirement[record.key].tick < record.tick):
            retirement[record.key] = record
    observed = {row.ccu_key for row in (admission | retirement).values()}
    watched = {offset + base for offset in isa.instructions if isa.ccu_pipe(offset)}
    attempts, issued, dispatch = ccu_timings(ccu_path, observed, watched)
    ccu_only = {}
    for pc, identity, opcode in (attempts.keys() | issued.keys()) - observed:
        offset = pc - base
        pipe = isa.ccu_pipe(offset)
        if pipe:
            row = Record(0, pc, pipe, isa.encodings[offset], identity, opcode, "")
            ccu_only[row.key] = row
    records = []
    for key in admission.keys() | retirement.keys() | ccu_only.keys():
        pop, done = admission.get(key), retirement.get(key)
        record = done or pop or ccu_only[key]
        if not isa.matches(record, base):
            raise ValueError(f"{prefix}: trace opcode {record.opcode} at {hex(record.pc - base)} disagrees with supplied ISA")
        engine, phase, target, symbol = stage(record, isa, base)
        retry = attempts.get(record.ccu_key, {})
        accepted = issued.get(record.ccu_key)
        vf_dispatch = dispatch.get(record.ccu_key)
        duration = VF_ELAPSED.search(record.operands)
        flag = FLAG.search(record.operands) if record.opcode in {"SET_FLAG", "WAIT_FLAG"} else None
        low = pop.tick if pop else None
        high = done.tick if done else None
        ordered = low is not None and high is not None and low <= high
        window_start = retry.get("first", low)
        wait_window = ((window_start, high + 1) if "WAIT" in record.opcode
                       and window_start is not None and high is not None and window_start <= high else None)
        records.append({"role": role, "engine": engine, "phase": phase, "opcode": record.opcode,
                        "id": record.identity, "pc": hex(record.pc), "isa_offset": hex(record.pc - base),
                        "vf_target_offset": hex(target) if target is not None else None, "vf_symbol": symbol or None,
                        "first_issue_attempt": retry.get("first"), "ccu_execute": accepted, "ccu_vf_dispatch": vf_dispatch,
                        "popped": low, "retired": high, "ordered_join": ordered,
                        "ccu_only": (key in ccu_only),
                        "issue_to_retire_ticks": high - accepted if ordered and accepted is not None and accepted <= high else None,
                        "vf_dispatch_to_retire_ticks": high - vf_dispatch if high is not None and vf_dispatch is not None and vf_dispatch <= high else None,
                        "popped_to_retire_ticks": high - low if ordered else None,
                        "model_reported_vf_real_ticks": int(duration[1]) if duration else None,
                        "general_hazard_retries": retry.get("retries", 0), "last_retry": retry.get("last_retry"),
                        "wait_evidence_window": wait_window,
                        "flag_route": list(flag.groups()) if flag else None, "operands": record.operands})
    def observed_tick(item):
        return next(tick for tick in (item["popped"], item["retired"], item["ccu_execute"], item["first_issue_attempt"]) if tick is not None)

    records.sort(key=lambda item: (observed_tick(item), item["id"]))
    summary = {"trace_prefix": prefix, "entry_pc": hex(base), "first_admission": first_admission,
               "end_retirement": kernel_ends, "last_observed_retirement": last_observed,
               "last_vector_body_record": {"tick": last_vector.tick, "op": last_vector.opcode,
                                           "isa_offset": hex(last_vector.pc - base)} if last_vector else None,
               "record_counts_by_pipe": dict(census), "hard_events": flag_pairs(records)}
    return summary, records


def lane_overlap(events):
    activity, completion_ticks = defaultdict(list), defaultdict(set)
    for event in events:
        if event["ordered_join"] and event["engine"] in {"MTE1", "MTE2", "MTE3", "Cube", "Fixpipe", "SIMD", "SIMT"}:
            key = event["role"], event["engine"]
            activity[key].append((event["popped"], event["retired"]))
            completion_ticks[key].add(event["retired"])
    lanes = {key: intervals(value) for key, value in activity.items()}
    result = []
    for left, right in combinations(sorted(lanes), 2):
        windows = list(intersections(lanes[left], lanes[right]))
        common_ticks = len(completion_ticks[left] & completion_ticks[right])
        if windows or common_ticks:
            result.append({"lanes": [left, right], "in_flight_overlap_ticks": sum(b - a for a, b in windows),
                           "in_flight_intersections": windows, "same_tick_command_retirement_count": common_ticks,
                           "vector_records_in_overlaps": {}})
    return result


def attach_vector_evidence(paths, events, overlaps):
    execution_retirements = {}
    for role, path in paths.items():
        waits = [event for event in events if event["role"] == role and event["wait_evidence_window"]]
        vector_overlaps = [item for item in overlaps if any(
            key[0] == role and key[1] in {"SIMD", "SIMT"} for key in item["lanes"])]
        windows = {event["wait_evidence_window"] for event in waits}
        windows.update(window for item in vector_overlaps for window in item["in_flight_intersections"])
        if not windows:
            continue
        counts, execution_retirements[role] = vector_observations(path, windows)
        for event in waits:
            event["own_vector_records_during_wait_window"] = counts[event["wait_evidence_window"]]
        for item in vector_overlaps:
            item["vector_records_in_overlaps"][role] = sum(counts[window] for window in item["in_flight_intersections"])
    for item in overlaps:
        (left_role, left_engine), (right_role, right_engine) = item["lanes"]
        if left_role == right_role or not {left_engine, right_engine} <= {"SIMD", "SIMT"}:
            continue
        common_ticks = sorted(execution_retirements.get(left_role, set()) & execution_retirements.get(right_role, set()))
        item["same_tick_vector_execute_pipe_retirements_in_overlap"] = sum(
            bisect_right(common_ticks, high - 1) - bisect_right(common_ticks, low - 1)
            for low, high in item["in_flight_intersections"]
        )


def stage_summary(events):
    groups = defaultdict(list)
    for event in events:
        groups[event["role"], event["engine"], event["phase"]].append(event)
    result = []
    for (role, engine, phase), items in sorted(groups.items()):
        joined = [item for item in items if item["ordered_join"]]
        bounds = intervals((item["popped"], item["retired"]) for item in joined)
        issue_bounds = intervals((item["ccu_execute"], item["retired"]) for item in items
                                 if item["issue_to_retire_ticks"] is not None)
        first_attempt_bounds = intervals((item["first_issue_attempt"], item["retired"]) for item in items
                                         if item["first_issue_attempt"] is not None and item["retired"] is not None)
        dispatch_bounds = intervals((item["ccu_vf_dispatch"], item["retired"]) for item in items
                                     if item["vf_dispatch_to_retire_ticks"] is not None)
        wait_bounds = intervals(item["wait_evidence_window"] for item in items if item["wait_evidence_window"])
        service = [item["model_reported_vf_real_ticks"] for item in joined
                   if item["model_reported_vf_real_ticks"] is not None]
        result.append({"role": role, "engine": engine, "phase": phase, "joined": len(joined),
                       "unjoined": len(items) - len(joined),
                       "ccu_only": sum(item["ccu_only"] for item in items),
                       "observed_admissions": sum(item["popped"] is not None for item in items),
                       "observed_retirements": sum(item["retired"] is not None for item in items),
                       "last_observed_retirement": max((item["retired"] for item in items if item["retired"] is not None), default=None),
                       "first_admission": min((item["popped"] for item in joined), default=None),
                       "last_retirement": max((item["retired"] for item in joined), default=None),
                       "in_flight_union_ticks": sum(b - a for a, b in bounds),
                       "ccu_execute_to_retired_union_ticks": sum(b - a for a, b in issue_bounds),
                       "first_issue_attempt_to_retired_union_ticks": sum(b - a for a, b in first_attempt_bounds),
                       "ccu_vf_dispatch_to_retired_union_ticks": sum(b - a for a, b in dispatch_bounds),
                       "first_attempt_to_wait_retirement_union_ticks": sum(b - a for a, b in wait_bounds),
                       "sum_model_reported_vf_real_ticks": sum(service) if service else None,
                       "model_reported_vf_sample_count": len(service),
                       "general_hazard_retries": sum(item["general_hazard_retries"] for item in items)})
    return result


def runner_receipt(path):
    markers = {"teardown": False, "closed": None, "verified": None, "finalized": None,
               "cleanup": None, "model_ticks": [], "finalized_roles": []}
    if path is None:
        return markers
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("FINALIZED "):
                markers["closed"] = json.loads(line.split(" ", 1)[1])
            elif line.startswith("FINALIZED_ROLE "):
                markers["finalized_roles"].append(json.loads(line.split(" ", 1)[1]))
            elif line.startswith("[INFO] Total tick:"):
                markers["model_ticks"].append(int(line.split(":", 1)[1]))
            elif line.startswith("PHASE copyout_teardown_end ") and markers["closed"]:
                markers["teardown"] = True
            elif line.startswith("WAVE5_FULL_COMPLETE ") and markers["teardown"]:
                markers["verified"] = json.loads(line.split(" ", 1)[1])
            elif line.startswith("WAVE5_FINALIZED_TICKS ") and markers["verified"]:
                markers["finalized"] = json.loads(line.split(" ", 1)[1])
            elif line.startswith('{"shared_outer":'):
                markers["cleanup"] = json.loads(line)
    return markers


def role_sort(role):
    die, unit = role.split("/")
    return int(die.removeprefix("core")), 0 if unit == "AIC" else 1 + int(unit.removeprefix("AIV"))


def analyze(args):
    isa_folder = args.isa_dir or Path(__file__).resolve().parents[1] / (
        "slot-01/final-evidence" if args.lane == "01" else "slot-02/final-v7")
    instruction_sets = {"cubecore": Isa(isa_folder / "cube.isa"), "veccore": Isa(isa_folder / "vector.isa")}
    paths = {}
    for path in args.trace_dir.glob("core*.instr_log.dump"):
        if (match := ROLE_NAME.fullmatch(path.name)) and path.stat().st_size:
            die, kind, sub = match.groups()
            role = f"core{die}/" + ("AIC" if kind == "cubecore" else f"AIV{sub}")
            paths[role] = kind, path
    if not paths:
        raise ValueError("no nonempty per-role instruction retirement logs")
    sources = [path.with_name(path.name.replace(".instr_log.dump", suffix))
               for _, path in paths.values()
               for suffix in (".instr_log.dump", ".instr_popped_log.dump", ".ccu_log.dump")]
    snapshot = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in sources}
    roles, events = {}, []
    for role, (kind, path) in sorted(paths.items(), key=lambda item: role_sort(item[0])):
        roles[role], observed = read_role(path, instruction_sets[kind], role, args.include_scalar)
        events.extend(observed)
    overlaps = lane_overlap(events)
    attach_vector_evidence({role: pair[1] for role, pair in paths.items()}, events, overlaps)
    if any((p.stat().st_size, p.stat().st_mtime_ns) != stat for p, stat in snapshot.items()):
        raise ValueError("trace files changed during reading; retry against a stable trace")
    receipt = runner_receipt(args.host_log)
    cleanup = receipt["cleanup"] or {}
    verified = receipt["verified"] or {}
    closed = receipt["closed"] or {}
    per_die = defaultdict(set)
    for role in roles:
        die, unit = role.split("/")
        per_die[die].add(unit)
    lifecycle_complete = (receipt["teardown"] and receipt["finalized"] is not None
                          and all(closed.get(k) == 0 for k in ("destroyStream", "resetDevice", "finalize"))
                          and verified.get("completed") is True
                          and cleanup.get("shared_outer") == "PASS" and cleanup.get("child_exit") == 0)
    traces_complete = (all(units == {"AIC", "AIV0", "AIV1"} for units in per_die.values())
                       and all(len(item["end_retirement"]) == 1 for item in roles.values()))
    if not args.partial and not (lifecycle_complete and traces_complete):
        raise ValueError("completed mode needs final runner/wrapper markers and one retired END per MIX role; use --partial for a diagnostic capture")
    origin = min(item["first_admission"] for item in roles.values())
    return {"scope": "partial trace observations" if args.partial else "completed trace observations",
            "slot": args.lane, "run_directory": str(args.trace_dir), "origin_trace_tick": origin,
            "host_markers_complete": lifecycle_complete, "role_terminal_coverage_complete": traces_complete,
            "runner_outcome": None if args.partial else verified,
            "finalized_role_envelope": None if args.partial else receipt["finalized"],
            "finalized_role_markers": None if args.partial else receipt["finalized_roles"],
            "finalized_model_ticks": receipt["model_ticks"][0] if not args.partial and len(receipt["model_ticks"]) == 1 else None,
            "outer_receipt": cleanup,
            "roles": roles, "stages": stage_summary(events), "overlaps": overlaps, "events": events}


ENGINE_ORDER = ("Scalar", "Flags", "Barrier", "MTE2", "MTE1", "Cube", "Fixpipe", "SIMD", "SIMT", "MTE3")
COLORS = {"Scalar": "#526071", "Flags": "#826134", "Barrier": "#93654d", "MTE2": "#248579",
          "MTE1": "#668843", "Cube": "#8e4670", "Fixpipe": "#a95831", "SIMD": "#387bb4",
          "SIMT": "#6e509e", "MTE3": "#597e85"}
ORBIT_COLORS = {"canonical sort": "#4e86bd", "64-channel MIPS": "#5c408d",
                "orbit restore": "#187b80", "orbit rank initialization": "#48966b",
                "packed label store": "#bc5c31"}


def engine_sort(engine):
    return ENGINE_ORDER.index(engine) if engine in ENGINE_ORDER else len(ENGINE_ORDER)


def draw_svg(result, path, low, high):
    groups = defaultdict(list)
    for event in result["events"]:
        groups[event["role"], event["engine"]].append(event)
    keys = sorted(groups, key=lambda key: (role_sort(key[0]), engine_sort(key[1])))
    origin = result["origin_trace_tick"]
    start = origin if low is None else low
    observed_end = max(item["last_observed_retirement"] for item in result["roles"].values())
    finish = observed_end if high is None else high
    if finish <= start:
        raise ValueError("timeline window must have positive width")
    full_orbit = any(event["phase"] == "64-channel MIPS" for event in result["events"])
    left, top, row, plot_width = 170, 120 if full_orbit else 90, 27, 1050
    width, height = left + plot_width + 42, top + len(keys) * row + 46

    def x_coord(tick):
        return left + (tick - start) * plot_width / (finish - start)

    def label(x, y, value, size=12, extra=""):
        return f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{html.escape(str(value))}</text>'

    with path.open("w", encoding="utf-8") as output:
        def emit(line):
            output.write(line + "\n")

        emit(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">')
        emit('<title>Wave 5 CAModel trace timeline</title>')
        emit('<g font-family="Arial,sans-serif" fill="#182238">')
        emit(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
        emit(label(30, 34, f'Wave 5 slot {result["slot"]} · {result["scope"]}', 22))
        emit(label(30, 56, 'Bars show popped-to-retired windows. Dots show unpaired CCU attempts. Dashed ticks lack a popped or retired endpoint.'))
        if full_orbit:
            legend = [("Rotation and normalization", COLORS["SIMD"]), ("Canonical sort", ORBIT_COLORS["canonical sort"]),
                      ("64-channel MIPS", ORBIT_COLORS["64-channel MIPS"]), ("Orbit restore", ORBIT_COLORS["orbit restore"]),
                      ("Rank setup", ORBIT_COLORS["orbit rank initialization"]), ("Rank and sign", "#ca7a31"),
                      ("Label pack", ORBIT_COLORS["packed label store"])]
            next_x = 30
            for name, color in legend:
                emit(f'<rect x="{next_x}" y="74" width="10" height="10" fill="{color}"/>')
                emit(label(next_x + 15, 83, name, 11))
                next_x += 28 + 6 * len(name)
        for part in range(6):
            tick = start + (finish - start) * part // 5
            x = x_coord(tick)
            emit(f'<line x1="{x:.2f}" y1="{top - 16}" x2="{x:.2f}" y2="{height - 43}" stroke="#dde4ef"/>')
            emit(label(round(x), height - 23, f"{tick - origin:,}", 11, 'text-anchor="middle"'))
        for index, key in enumerate(keys):
            y = top + index * row
            role, engine = key
            color = COLORS.get(engine, "#526071")
            emit(label(22, y + 9, f"{role} · {engine}"))
            emit(f'<line x1="{left}" y1="{y + 15}" x2="{left + plot_width}" y2="{y + 15}" stroke="#f0f3f8"/>')
            for event in groups[key]:
                phase_color = ("#ca7a31" if event["phase"].startswith(("orbit rank axis", "orbit sign axis"))
                               else ORBIT_COLORS.get(event["phase"], color))
                begin, end = event["popped"], event["retired"]
                known = begin if begin is not None else end
                tooltip = html.escape(f'{event["phase"]} · {event["isa_offset"]} · popped {begin} · retired {end}')
                if event["ordered_join"] and begin < end and start < end and begin < finish:
                    x = x_coord(max(start, begin))
                    length = max(.45, x_coord(min(finish, end)) - x)
                    emit(f'<rect x="{x:.2f}" y="{y}" width="{length:.2f}" height="10" fill="{phase_color}"><title>{tooltip}</title></rect>')
                elif known is not None and start <= known <= finish and (begin == end or not event["ordered_join"]):
                    x = x_coord(known)
                    dash = '' if event["ordered_join"] else ' stroke-dasharray="2 2"'
                    emit(f'<line x1="{x:.2f}" y1="{y}" x2="{x:.2f}" y2="{y + 10}" stroke="{phase_color}"{dash}><title>{tooltip}</title></line>')
                elif known is None and (attempt := event["first_issue_attempt"]) is not None and start <= attempt <= finish:
                    x = x_coord(attempt)
                    emit(f'<circle cx="{x:.2f}" cy="{y + 5}" r="2" fill="{color}"><title>{tooltip} · CCU attempt {attempt}</title></circle>')
        emit(label(left, height - 6, 'Trace tick offset from earliest observed kernel admission', 11))
        emit('</g></svg>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--lane", choices=("01", "02"), required=True)
    parser.add_argument("--host-log", type=Path, help="Combined runner and shared_outer output")
    parser.add_argument("--partial", action="store_true", help="Permit missing terminal records and suppress finalized timing")
    parser.add_argument("--include-scalar", action="store_true", help="Join general scalar commands as well as dispatches and fences")
    parser.add_argument("--isa-dir", type=Path, help="Directory with the exact vector.isa and cube.isa")
    parser.add_argument("--output", type=Path, required=True, help="Output path prefix outside the trace directory")
    parser.add_argument("--from-tick", type=int, help="Absolute first trace tick to draw")
    parser.add_argument("--to-tick", type=int, help="Absolute last trace tick to draw")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.trace_dir.resolve()):
        parser.error("report outputs must stay outside the input trace directory")
    try:
        result = analyze(args)
        with args.output.with_suffix(".json").open("w", encoding="utf-8") as output:
            json.dump(result, output, indent=2, ensure_ascii=False)
            output.write("\n")
        draw_svg(result, args.output.with_suffix(".svg"), args.from_tick, args.to_tick)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
