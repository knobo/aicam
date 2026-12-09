#!/usr/bin/env python3
"""Holds the loopback open for `aicam --hold`, and keeps the card on it if
aicam dies.

Without this, aicam owned the ffmpeg that writes to the loopback. A segfault
in a native library, the OOM killer or a kill -9 took the pipe down with it,
ffmpeg saw EOF and closed the device, and the meeting fell back to the default
camera: the bare room, which is the one thing aicam is there to keep out of it.

So the ffmpeg belongs to this process instead, which is small enough to have
nothing to crash on: it moves aicam's frames from a FIFO to ffmpeg without
looking at them (splice, so they are not even copied), and counts the bytes.
When every writer is gone it finishes the frame that was cut short, so what
follows still lines up, and draws the card itself until an aicam turns up
again. Only SIGTERM, which aicam sends on a stop that was asked for, makes it
let go of the loopback.

Not covered: an aicam that hangs without dying holds the pipe open and the
last frame stays up; and if ffmpeg itself dies the loopback is gone with it.
"""

import fcntl
import os
import select
import signal
import subprocess
import sys
import time


def open_sink(device, width, height, fps):
    """ffmpeg takes raw RGB on stdin and negotiates the v4l2 format for us."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-f", "v4l2", "-pix_fmt", "yuv420p", device,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def close_pipe(proc, timeout=5):
    """Shut an ffmpeg down gently.

    A killed ffmpeg leaves v4l2loopback wedged (VIDIOC_G_FMT: Invalid argument
    on the next run), so let it see EOF, then SIGTERM, and only then give up.
    """
    if proc is None or proc.poll() is not None:
        return
    if getattr(proc, "guarded", False):
        # The guard takes EOF alone to mean we died, and would carry on with
        # its card. SIGTERM first is what tells it this was meant.
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def relay(src, out, frame, card, stopped, rate=20, alone=20):
    """Move frames of `frame` bytes from the FIFO `src` to `out` until
    stopped(), and fill in with card() whenever nobody is writing.

    Whole frames only ever reach `out`: one cut short by its writer dying is
    finished with the rest of a card, or everything after it would be shifted.
    Returns how far into a frame it was when it stopped.

    `src` must block: a splice from a non-blocking pipe does not wait for
    room in `out` either, and retrying it took a whole core.
    """
    poller = select.poll()
    poller.register(src, select.POLLIN)
    sent = 0                # bytes of the current frame that have gone out
    met = False             # whether anyone has ever written to us
    born = time.monotonic()
    while not stopped():
        events = poller.poll(50)
        flags = events[0][1] if events else 0
        if flags & select.POLLIN:
            met = True
            sent = (sent + os.splice(src, out.fileno(), 1 << 20)) % frame
        elif flags & select.POLLHUP or not met:
            # Every writer is gone - or none ever came, which the kernel does
            # not call a hang-up. One that is merely quiet, aicam restarting
            # itself say, still holds the FIFO open and gets no card from
            # here: it may be in the middle of a frame.
            if not (met or flags) and time.monotonic() - born > alone:
                break       # started for an aicam that died before it got here
            met = met or bool(flags)
            out.write(card()[sent:])
            out.flush()
            sent = 0
            time.sleep(1 / rate)
    return sent


def main():
    device, width, height, fps, fifo, pidfile = sys.argv[1:]
    width, height = int(width), int(height)
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    import bootscreen

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    # Ctrl-C in aicam's terminal is aicam's to act on; it tells us properly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # First, so a stop that comes while we are still starting finds us. With
    # the size: the loopback keeps the one its first aicam asked for.
    with open(pidfile, "w") as f:
        f.write(f"{os.getpid()} {width} {height}")
    ffmpeg = open_sink(device, width, height, fps)
    # ffmpeg takes over a second to fail against a wedged loopback device.
    time.sleep(1.5)
    if stopping or ffmpeg.poll() is not None:
        close_pipe(ffmpeg)      # told to stop before we were even up
        os.unlink(pidfile)
        sys.exit(0 if stopping else 1)
    if os.path.exists(fifo):
        os.unlink(fifo)         # left by a guard that was killed
    os.mkfifo(fifo, 0o600)
    # Opened without blocking, since nobody is writing yet, and then made to
    # block: see relay(). The FIFO having a reader is what says we are ready.
    src = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    os.set_blocking(src, True)
    for fd in (src, ffmpeg.stdin.fileno()):
        try:                    # a frame is 6 MB; 64 kB at a time is a lot of calls
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, 1 << 20)
        except OSError:
            pass
    base = bootscreen.card(width, height, quiet=True)

    def card():
        return bootscreen.advert(base, time.time()).tobytes()

    try:
        torn = relay(src, ffmpeg.stdin, width * height * 3, card,
                     lambda: stopping or ffmpeg.poll() is not None)
        if torn:        # stopped with aicam's last frame half through: finish it
            ffmpeg.stdin.write(card()[torn:])
    except BrokenPipeError:
        pass                    # ffmpeg is gone, and the loopback with it
    finally:
        # In this order: the FIFO first, so nobody attaches to a guard that is
        # going; the pidfile last, since for as long as it names us the next
        # aicam waits rather than open the loopback beside our ffmpeg.
        for last in (lambda: os.unlink(fifo), lambda: close_pipe(ffmpeg),
                     lambda: os.unlink(pidfile)):
            try:
                last()
            except OSError:
                pass


if __name__ == "__main__":
    main()
