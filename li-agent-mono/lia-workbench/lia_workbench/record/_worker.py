"""Private process mapping snapshots to native Rerun records."""

import mmap
from copy import deepcopy
import os
from pathlib import Path
import select
import socket
import sys
import time

from .rrd import Writer
import pickle
from ._snapshot import read

PACKET_LIMIT = 64 * 1024


def serve(connection, arena, owner):
    file, preview, record = None, None, None
    try:
        config = pickle.loads(connection.recv(PACKET_LIMIT))
        path = Path(config["path"])
        if path.exists():
            raise FileExistsError(path)
        partial = path.with_name(path.name + ".partial")
        file = partial.open("xb")
        writer = Writer(partial, config["metadata"])
        if config["preview_dir"] is not None:
            from ..visualization import Preview

            preview = Preview(Path(config["preview_dir"]))
        connection.send(pickle.dumps({"kind": "ready", "pid": os.getpid()}))
        written = 0
        while os.getppid() == owner:
            if written > writer.flushed and time.monotonic() - writer.last_flush >= 2.0:
                writer.flush()
            if not select.select([connection], [], [], 0.1)[0]:
                continue
            packet = connection.recv(PACKET_LIMIT)
            if not packet:
                return
            message = pickle.loads(packet)
            if message["kind"] == "close":
                writer.close(message["metadata"], message["failed"])
                os.fsync(file.fileno())
                file.close()
                file = None
                if preview is not None:
                    preview.close()
                    preview = None
                if not message["failed"]:
                    os.link(partial, path)
                    partial.unlink()
                connection.send(pickle.dumps({"kind": "closed"}))
                return
            record = deepcopy(read(arena, message["start"] % len(arena)))
            if record.sequence != written:
                raise ValueError("record sequence is incomplete")
            writer.write(record)
            if preview is not None:
                preview.submit(record)
            record = None
            written += 1
            connection.send(pickle.dumps({"kind": "written", "end": message["end"]}))
    except BaseException as error:
        try:
            connection.send(
                pickle.dumps(
                    {
                        "kind": "error",
                        "type": type(error).__name__,
                        "message": str(error)[:4096],
                    }
                )
            )
        except OSError:
            pass
        raise
    finally:
        record = None
        if preview is not None:
            preview.close()
        if file is not None:
            file.close()


def main():
    connection_fd, memory_fd, capacity, owner = map(int, sys.argv[1:])
    with (
        socket.socket(fileno=connection_fd) as connection,
        mmap.mmap(memory_fd, capacity) as arena,
    ):
        os.close(memory_fd)
        serve(connection, arena, owner)


if __name__ == "__main__":
    main()
