"""aicam --hold: the loopback's ffmpeg has to survive aicam restarting itself."""

import os
import subprocess
import time

import aicam
import bootscreen


def test_held_sink_writes_to_and_closes_a_child_it_has_no_popen_for(tmp_path):
    out = tmp_path / "out.bin"
    # Popen only to start it; from here on it is known by fd and pid alone.
    # Like the guard it stands in for, it is told to stop before its pipe is
    # closed, and takes that as a goodbye rather than as being killed.
    child = subprocess.Popen(["sh", "-c", f"trap 'exit 0' TERM; cat > {out}"],
                             stdin=subprocess.PIPE)
    while not out.exists():         # the file is made after the trap is set
        time.sleep(0.01)
    sink = aicam.HeldSink(os.dup(child.stdin.fileno()), child.pid)
    child.stdin.close()
    assert sink.poll() is None
    sink.stdin.write(b"frame")
    aicam.close_pipe(sink)
    assert sink.returncode == 0
    assert out.read_bytes() == b"frame"


def test_restart_passes_itself_one_sink_and_the_latest_failure():
    argv = aicam.restart_argv(["aicam.py", "--hold", "--sink=3,9,640,480", "--failed=old"],
                              7, 42, (1920, 1080))
    assert argv == ["aicam.py", "--hold", "--no-preview", "--sink=7,42,1920,1080"]
    assert aicam.restart_argv(argv, 7, 42, (1920, 1080), "no camera")[-1] == "--failed=no camera"
    # A preview that was asked for comes back with the card, once.
    again = aicam.restart_argv(argv, 7, 42, (1920, 1080), preview=True)
    assert again == ["aicam.py", "--hold", "--preview", "--sink=7,42,1920,1080"]


def test_the_card_goes_to_a_preview_too_while_there_is_one():
    import io
    import types

    shown = []
    sink = types.SimpleNamespace(stdin=io.BytesIO())
    boot = bootscreen.BootScreen(sink, 320, 180, quiet=True)
    boot.also = types.SimpleNamespace(show=shown.append)
    boot.start()
    time.sleep(0.2)
    boot.also = None            # switched off: the card carries on without it
    time.sleep(0.2)
    boot.stop()
    out = sink.stdin.getvalue()
    assert shown and len(shown[0]) == 320 * 180 * 3
    assert out.startswith(b"".join(shown)) and len(out) > len(b"".join(shown))


def test_the_quiet_card_is_the_size_asked_for_and_says_nothing_of_starting():
    quiet, loud = bootscreen.card(640, 360, quiet=True), bootscreen.card(640, 360)
    assert quiet.shape == loud.shape == (360, 640, 3)
    assert (quiet != loud).any()


def test_the_emblem_turns_on_the_card_and_never_touches_its_square():
    base = bootscreen.card(640, 360, quiet=True)
    then, now = bootscreen.advert(base, 1.0), bootscreen.advert(base, 1.5)
    assert then.shape == base.shape and then.dtype == base.dtype
    assert (then != base).any() and (then != now).any()
    above = int(360 * 0.8)                  # where the emblem is, and the name is not
    assert (bootscreen.advert(base, 1.0, 0.0)[:above] == base[:above]).all()   # not faded in
    # Cut off at the edge it would show as a box on the card.
    for t in range(60):
        e = bootscreen.emblem(288, t * 0.37)
        assert not (e[0].any() or e[-1].any() or e[:, 0].any() or e[:, -1].any())


def test_a_second_aicam_on_the_same_loopback_is_refused(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    aicam.lock_output("/dev/video99")
    with pytest.raises(SystemExit, match="already running on /dev/video99"):
        aicam.lock_output("/dev/video99")
    aicam.lock_output("/dev/video98")       # another loopback is another matter


def test_the_name_turns_into_its_own_mirror_image():
    import math
    base = bootscreen.card(640, 360, quiet=True)
    low = slice(int(360 * 0.8), None)       # the strip the name is in
    def name(t):
        """What the name adds to the card at time t, cropped to its own columns."""
        added = bootscreen.advert(base, t, 0.0)[low].astype(int) - base[low]
        columns = added.any(axis=(0, 2)).nonzero()[0]
        return added[:, columns[0]:columns[-1] + 1] if len(columns) else added[:, :0]

    front, back = name(0.0), name(math.pi / bootscreen.SPIN)
    assert front.size                                   # there from the first frame
    assert not name(math.pi / 2 / bootscreen.SPIN).size     # edge on, it is nothing
    assert (back == front[:, ::-1]).all()


def test_the_card_fits_an_upright_loopback_too():
    for width, height in ((720, 1280), (480, 640), (1920, 1080)):
        base = bootscreen.card(width, height, quiet=True)
        assert bootscreen.advert(base, 2.0).shape == (height, width, 3)


def test_the_guard_finishes_a_torn_frame_and_fills_in_until_someone_writes_again(tmp_path):
    import threading
    import guard
    frame = 1000
    fifo = str(tmp_path / "frames.fifo")
    os.mkfifo(fifo)
    src = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    os.set_blocking(src, True)
    read_end, write_end = os.pipe()
    stop = threading.Event()
    out = os.fdopen(write_end, "wb")
    thread = threading.Thread(target=guard.relay, daemon=True, args=(
        src, out, frame, lambda: b"c" * frame, stop.is_set), kwargs={"rate": 200})
    thread.start()

    def frames(until):
        """Read whole frames off the far end until one of them is `until`."""
        seen = []
        while not seen or seen[-1] != until:
            data = b""
            while len(data) < frame:
                data += os.read(read_end, frame - len(data))
            seen.append(data)
        return seen

    # Nobody has written yet: the loopback gets the card meanwhile.
    card = b"c" * frame
    assert frames(card) == [card]

    # An aicam that dies 400 bytes into its second frame.
    writer = open(fifo, "wb")
    writer.write(b"a" * frame + b"b" * 400)
    writer.close()
    seen = [f for f in frames(b"b" * 400 + b"c" * 600) if f != card]
    assert seen == [b"a" * frame, b"b" * 400 + b"c" * 600]

    # The next one starts on a frame boundary, and is let through whole.
    writer = open(fifo, "wb")
    writer.write(b"d" * frame)
    writer.flush()
    assert set(frames(b"d" * frame)) <= {card, b"d" * frame}
    # Quiet but still there - restarting itself, say - it gets no card on top.
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    writer.close()


def test_a_guard_nobody_ever_writes_to_gives_up(tmp_path):
    import guard
    fifo = str(tmp_path / "frames.fifo")
    os.mkfifo(fifo)
    src = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    os.set_blocking(src, True)
    with open(os.devnull, "wb") as out:
        began = time.monotonic()
        assert guard.relay(src, out, 10, lambda: b"c" * 10, lambda: False,
                           rate=200, alone=0.3) == 0
    assert 0.3 <= time.monotonic() - began < 3
