"""What the panel shows of an aicam that is not running yet: held and waiting,
loading, failed, or not there at all.

A ControlServer stands in for aicam.py, so it needs neither CUDA nor a camera,
only a display for Tk.
"""

import os
import subprocess
import sys

import pytest

tk = pytest.importorskip("tkinter")

import control  # noqa: E402
import gui  # noqa: E402

needs_display = pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="no X display")


@pytest.fixture
def aicam(tmp_path):
    """What answers on the socket; set `.state` to what aicam would say."""
    server = control.ControlServer(str(tmp_path / "aicam.sock"))
    yield server
    server.close()


@pytest.fixture
def stand_in():
    """A process to be aicam's pid: the panel signals that pid, and it must
    never be the test run's own."""
    proc = subprocess.Popen(["sleep", "60"])
    yield proc
    proc.kill()
    proc.wait()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))     # no real guard's files
    monkeypatch.setattr(gui, "LOG", str(tmp_path / "aicam.log"))
    root = tk.Tk()
    p = gui.Panel(root, socket_path=str(tmp_path / "aicam.sock"))
    yield p
    if p.proc is not None:
        p.proc.kill()
        p.proc.wait()
    root.destroy()


def test_every_stage_is_something_aicam_prints():
    with open(os.path.join(os.path.dirname(gui.__file__), "aicam.py")) as f:
        source = f.read()
    assert [s for s in gui.STAGES if s not in source] == []


@needs_display
def test_progress_keeps_the_furthest_stage(aicam, panel):
    aicam.state = {"phase": "loading", "hold": True, "pid": 1}
    with open(gui.LOG, "w") as log:
        log.write("aicam: loading rvm\naicam: loaded MiDaS_small\n"
                  "Downloading control socket\naicam: camera gave 640x480\n"
                  "Using cache found in hub\n")
    panel.refresh()
    # Lines aicam did not write as aicam: neither count as a stage nor show.
    assert panel.progress["value"] == 2
    assert panel.stage["text"] == "camera gave 640x480"
    assert panel.run_button["text"] == "✕ ABORT START"


@needs_display
def test_a_failed_launch_says_why(panel):
    with open(gui.LOG, "w") as log:
        panel.proc = subprocess.Popen(
            [sys.executable, "-c",
             "import sys\nsys.exit('aicam: ffmpeg could not open /dev/video10.\\n"
             "the loopback device is\\nwedged. Reload the module:\\n  sudo modprobe')"],
            stderr=log)
    panel.proc.wait()
    panel.refresh()
    assert panel.stage["text"] == ("failed: the loopback device is\n"
                                   "wedged. Reload the module:\nsudo modprobe")
    assert panel.stage.winfo_manager() == "grid"
    assert panel.run_button["text"] == "▶ START"


@needs_display
def test_waiting_offers_engage_and_nothing_goes_live(aicam, panel):
    aicam.state = {"phase": "waiting", "hold": True, "output": "/dev/video10"}
    panel.refresh()
    assert panel.run_button["text"] == "▶ ENGAGE"
    assert panel.live_button.winfo_manager() == ""
    assert panel.header.mode == "WAITING"
    # The PREVIEW switch is the card's window here, and follows aicam.
    assert not panel.preview.get()
    aicam.state = {**aicam.state, "preview": True}
    panel.refresh()
    assert panel.preview.get()

    panel.toggle_run()
    # aicam has not got round to saying "loading" yet: no flicker back to
    # ENGAGE, and a second click is not a second engage.
    panel.refresh()
    assert panel.run_button["text"] == "✕ ABORT START"
    panel.toggle_run()
    assert aicam.drain() == [{"engage": True}]


@needs_display
def test_a_card_has_no_look_to_copy_into_the_startup_defaults(aicam, panel):
    gui.settings.save({"background": "shapes:dusk"})
    for phase in ("waiting", "loading", "stopping"):
        aicam.state = {"phase": phase, "hold": True}
        panel.startup_from_running()
        assert gui.settings.load() == {"background": "shapes:dusk"}

    aicam.state = {"phase": "live", "hold": True, "preview": True, "mirror": True,
                   "background": None}
    panel.startup_from_running()
    assert gui.settings.load() == {"background": None, "mirror": True}


@needs_display
def test_a_start_that_failed_at_once_is_not_shown_as_loading(aicam, panel, stand_in):
    aicam.state = {"phase": "waiting", "hold": True, "pid": stand_in.pid}
    panel.refresh()
    panel.toggle_run()
    # It restarts itself, and says nothing while it does.
    there, panel.socket_path = panel.socket_path, "/nonexistent/aicam.sock"
    panel.refresh()
    assert panel.run_button["text"] == "◌ STARTING"      # not START: one is on its way
    panel.socket_path = there
    aicam.state = {"phase": "waiting", "hold": True, "failed": "could not open /dev/video0"}
    panel.refresh()
    assert panel.header.mode == "FAILED"
    assert panel.stage["text"] == "failed: could not open /dev/video0"
    assert panel.run_button["text"] == "▶ ENGAGE"

    # Trying again: the old failure is still what aicam says for a moment.
    panel.toggle_run()
    panel.refresh()
    assert panel.header.mode == "BOOTING"
    assert not panel.progress.fault


@needs_display
def test_standby_shows_the_way_out_and_live_the_way_back(aicam, panel):
    aicam.state = {"phase": "standby", "hold": True}
    panel.refresh()
    assert panel.header.mode == "STANDBY"
    assert panel.live_button["text"] == "● GO LIVE"
    assert panel.live_button.winfo_manager() == "grid"
    panel.toggle_live()
    assert aicam.drain() == [{"live": True}]

    aicam.state = {"phase": "live", "hold": True}
    panel.refresh()
    assert panel.header.mode == "LIVE"
    assert panel.telemetry.winfo_manager() == "grid"    # not the boot log
    assert panel.boot.winfo_manager() == ""
    assert panel.live_button["text"] == "◼ OFF AIR"
    panel.toggle_live()
    panel.toggle_run()
    assert aicam.drain() == [{"live": False}, {"disengage": True}]


@needs_display
@pytest.mark.parametrize("phase, answer, sent, closed", [
    ("waiting", None, [{"quit": True}], True),      # a card alone goes, unasked
    ("standby", True, [{"quit": True}], True),
    ("live", False, [], True),                      # left in the meeting
    ("live", None, [], False),                      # cancelled: nothing happens
])
def test_closing_the_panel_asks_about_a_running_aicam(aicam, panel, monkeypatch,
                                                      phase, answer, sent, closed):
    aicam.state = {"phase": phase, "hold": True}
    panel.refresh()
    asked, destroyed = [], []
    with monkeypatch.context() as m:    # undone here, so the fixture can really destroy
        m.setattr(gui.messagebox, "askyesnocancel",
                  lambda *a, **k: asked.append(k["detail"]) or answer)
        m.setattr(panel.root, "destroy", lambda: destroyed.append(True))
        panel.close()
    assert aicam.drain() == sent
    assert bool(destroyed) == closed
    assert bool(asked) == (phase != "waiting")


@needs_display
def test_the_virtual_camera_switch_follows_aicam_and_turns_it_off(aicam, panel, stand_in):
    aicam.state = {"phase": "waiting", "hold": True, "pid": stand_in.pid}
    panel.refresh()
    assert panel.stream.get()
    panel.stream.set(False)
    panel.toggle_stream()
    assert aicam.drain() == [{"quit": True}]
    assert stand_in.poll() is None      # asked over the socket, not signalled
    # Still there while it tidies up: stopping, not starting, and not back on.
    panel.refresh()
    assert not panel.stream.get()
    panel.socket_path = "/nonexistent/aicam.sock"
    panel.refresh()
    assert panel.run_button["text"] == "◌ STOPPING"

    # Gone: the switch says so, and on again would start one.
    stand_in.kill()
    stand_in.wait()
    panel.refresh()
    assert not panel.stream.get()
    assert panel.run_button["text"] == "▶ START"
    started = []
    panel.launch = lambda: started.append(True)
    panel.stream.set(True)
    panel.toggle_stream()
    assert started == [True]


@needs_display
def test_an_aicam_that_died_is_replaced_behind_its_guard(aicam, panel, stand_in, tmp_path):
    aicam.state = {"phase": "live", "hold": True, "pid": stand_in.pid, "output": "/dev/video77"}
    panel.refresh()
    # It dies: silent, gone, and nobody asked. Its guard is still holding the
    # loopback; a process that calls itself guard.py will do for one.
    stand_in.kill()
    stand_in.wait()
    panel.socket_path = "/nonexistent/aicam.sock"
    guard = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "guard.py"])
    with open(control.guard_paths("/dev/video77")[1], "w") as f:
        f.write(f"{guard.pid} 1920 1080")
    started = []
    panel.launch = lambda failed=None: started.append(failed)
    try:
        panel.refresh()
        assert len(started) == 1 and started[0].startswith("aicam died")
        # A file whose number is somebody else's by now is not a guard.
        with open(control.guard_paths("/dev/video77")[1], "w") as f:
            f.write(f"{os.getpid()} 1920 1080")
        assert control.guard_pid("/dev/video77") is None
    finally:
        guard.kill()
        guard.wait()

    # Without a guard there is no card out and nothing to get behind.
    os.unlink(control.guard_paths("/dev/video77")[1])
    panel.pid = stand_in.pid
    panel.refresh()
    assert len(started) == 1
    assert panel.run_button["text"] == "▶ START"


@needs_display
def test_closing_under_the_question_asks_once_and_a_vanished_aicam_does_not_stop_it(
        aicam, panel, stand_in, monkeypatch):
    aicam.state = {"phase": "loading", "hold": True, "pid": stand_in.pid}
    panel.refresh()
    stand_in.kill()
    stand_in.wait()                 # gone since the last poll: the signal finds nobody
    asked, destroyed = [], []

    def ask(*_a, **_k):
        asked.append(True)
        panel.close()               # a second click on the cross while it is up
        return True

    with monkeypatch.context() as m:
        m.setattr(gui.messagebox, "askyesnocancel", ask)
        m.setattr(panel.root, "destroy", lambda: destroyed.append(True))
        panel.close()
    assert asked == [True] and destroyed == [True]


@needs_display
def test_an_engage_nobody_heard_leaves_the_button_to_press_again(aicam, panel):
    aicam.state = {"phase": "waiting", "hold": True}
    panel.refresh()
    real, panel.socket_path = panel.socket_path, "/nonexistent/aicam.sock"
    panel.toggle_run()
    assert not panel.launching
    panel.socket_path = real
    panel.refresh()
    assert panel.run_button["text"] == "▶ ENGAGE"
    panel.toggle_run()
    assert aicam.drain() == [{"engage": True}]


def test_the_line_naming_the_saved_defaults_is_no_stage_reached():
    said = ["aicam: startup defaults from /x/settings.json: gestures, mirror"]
    assert gui.Panel._stage_reached(said) == 0
    assert gui.Panel._stage_reached(said + ["aicam: gestures active (wave)"]) == 3
