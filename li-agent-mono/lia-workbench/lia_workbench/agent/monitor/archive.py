"""Native RRD event recovery and principal-scoped historical pages."""

from pathlib import Path

from ...record import read_records


def recover(root, *, unreadable=None):
    for path in sorted(Path(root).glob("run-*/records.rrd")):
        try:
            for record in read_records(path):
                value = record.data
                if value.get("event") == "harness.event":
                    yield value["envelope"]
                elif value.get("principal") and value.get("event"):
                    yield dict(
                        source="lia",
                        principal=value["principal"],
                        type=value["event"],
                        correlation={
                            key: value.get(key) or value.get("result", {}).get(key)
                            for key in (
                                "call_id",
                                "session_id",
                                "operation_id",
                                "recording_id",
                            )
                        },
                        data=value,
                        received_at=value.get(
                            "received_at", record.recorded_at_ns / 1e9
                        ),
                    )
        except Exception:
            if unreadable is not None:
                unreadable.append(path.parent.name.rsplit("-", 1)[-1])
            continue


def history(root, principal, *, offset=0, limit=100, visible_recordings=()):
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 200
    ):
        raise ValueError("invalid historical page")
    items, count = [], 0
    unreadable = []
    for event in recover(root, unreadable=unreadable):
        if event.get("principal") != principal:
            continue
        if offset <= count < offset + limit:
            items.append(event)
        count += 1
    incomplete = {
        path.parent.name.rsplit("-", 1)[-1]
        for path in Path(root).glob("run-*/records.rrd.partial")
    }
    return dict(
        events=items,
        offset=offset,
        total=count,
        persisted=True,
        ordering="recording file and producer sequence; not global execution order",
        completeness="readable finalized records only; volatile, incomplete and damaged records are excluded",
        incomplete_recordings=sorted(incomplete.intersection(visible_recordings)),
        unreadable_recordings=sorted(set(unreadable).intersection(visible_recordings)),
    )
