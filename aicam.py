#!/usr/bin/env python3
"""aicam - a GPU-accelerated virtual webcam for Linux.

Reads a real camera, separates you from the background with RobustVideoMatting
on CUDA, applies depth-aware effects, and writes the result to a v4l2loopback
device that Teams, Meet, Zoom or anything else sees as an ordinary webcam.

Copyright (C) 2026 Knut Boehmer
Licensed under the GNU General Public License v3.0 or later; see LICENSE.
"""

import argparse
import fcntl
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import torch

# Run via shebang from any directory, so our own modules must be found explicitly.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import control  # noqa: E402
import desktop  # noqa: E402
import drawing  # noqa: E402
import effects  # noqa: E402
import history  # noqa: E402
import overlays  # noqa: E402
import scenery  # noqa: E402
import bootscreen  # noqa: E402
import particles  # noqa: E402
import settings as startup  # noqa: E402
import telemetry  # noqa: E402
import weather  # noqa: E402
from control import ControlServer  # noqa: E402
from guard import close_pipe, open_sink  # noqa: E402,F401
from depth import DepthEstimator  # noqa: E402
from scenes import SCENES  # noqa: E402

HERE = os.path.dirname(os.path.realpath(__file__))
TUNABLE = {"aperture", "light", "rim", "highlights", "blur", "keep_near", "downsample",
           "parallax", "parallax_period", "frame_zoom", "ink_width",
           "weather_amount", "aurora", "shooting_stars", "figure_size", "figure_count"}


# ---------------------------------------------------------------- input and output

def is_device(source):
    """True for /dev/videoN, false for a file or a URL."""
    return re.fullmatch(r"/dev/video(\d+)", str(source)) is not None


class StillCapture:
    """One image, served as an endless video.

    OpenCV opens an image file happily, hands over exactly one frame, and then
    cannot seek back to it - so the pipeline would report the camera lost on
    frame two. A still is the most convenient input there is for a demo or a
    bug report: nothing to film, nothing to license, and the same frame every
    run. It gets its own capture rather than a special case in the loop.
    """

    def __init__(self, path):
        self.frame = cv2.imread(path)
        if self.frame is None:
            raise RuntimeError(f"could not read {path}")

    def isOpened(self):
        return True

    def read(self):
        # A copy, because the pipeline is free to write into what it is given.
        return True, self.frame.copy()

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.frame.shape[1]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.frame.shape[0]
        return 0

    def set(self, *_args):
        return False

    def release(self):
        pass


def is_still(path):
    """An image rather than a clip, decided by asking OpenCV to decode it."""
    return not is_device(path) and os.path.isfile(path) and cv2.imread(path) is not None


def open_camera(device, width, height, fps):
    # This OpenCV build only accepts an index on the V4L2 backend, not a path,
    # and pinning that backend makes it refuse a file outright - it says as much
    # in a warning and returns a closed capture. So anything that is not a
    # camera goes to whatever backend can read it. A clip as the input is how
    # you get a demo that renders the same frames twice, and how you test a
    # change against footage instead of against whatever the room looks like.
    if is_still(device):
        cap = StillCapture(device)
    elif is_device(device):
        cap = cv2.VideoCapture(int(device[len("/dev/video"):]), cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(device, cv2.CAP_ANY)
    if not cap.isOpened():
        # Raised, not exited: muting closes the camera and unmuting reopens it,
        # and losing that race to another app must not take the pipeline down.
        raise RuntimeError(f"could not open {device}")
    if is_device(device):
        # Meaningless for a file, and setting them logs warnings on some builds.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
    # Do NOT set CAP_PROP_BUFFERSIZE=1 here. It looks like a latency win, but a
    # one-frame queue makes the consumer miss every other frame and halves the
    # rate to exactly 15 fps. Measured: default and 4 give 29.9, 1 gives 15.0.
    # The GPU drains the queue anyway (~140 fps), so the default costs nothing.
    return cap, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


WEDGED = ("aicam: ffmpeg could not open {}.\n"
          "If it printed VIDIOC_G_FMT: Invalid argument, the loopback device is\n"
          "wedged. Reload the module:\n"
          "  sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback")


class HeldSink:
    """The loopback as --hold has it: the FIFO into guard.py, and the guard's
    pid. Not a Popen, because the guard may be one an earlier aicam started,
    or one this aicam started before restart(); just enough of one for
    close_pipe and the code that writes frames."""

    guarded = True      # close_pipe: say goodbye before closing, see guard.py

    def __init__(self, fd, pid):
        self.stdin, self.pid, self.returncode = os.fdopen(fd, "wb"), pid, None

    def poll(self):
        if self.returncode is None:
            try:
                pid, status = os.waitpid(self.pid, os.WNOHANG)
                if pid:
                    self.returncode = os.waitstatus_to_exitcode(status)
            except ChildProcessError:       # a guard we found, not one we started
                if not os.path.exists(f"/proc/{self.pid}"):
                    self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        deadline = time.monotonic() + (timeout or 0)
        while self.poll() is None:
            if timeout is not None and time.monotonic() > deadline:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            time.sleep(0.05)
        return self.returncode

    def terminate(self):
        os.kill(self.pid, signal.SIGTERM)

    def kill(self):
        os.kill(self.pid, signal.SIGKILL)


def hold_sink(device, width, height, fps):
    """The guard holding the loopback, and the size it holds it at.

    The one already there if an aicam before us died and left it showing its
    card - the meeting has been looking at that, and now gets us without the
    device ever having closed - and otherwise a new one.
    """
    fifo, pidfile = control.guard_paths(device)
    started, deadline = None, time.monotonic() + 15
    while True:
        if control.guard_pid(device):
            try:
                # Opens only if something is reading: a guard that is ready.
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError:
                # Alive and not reading: still starting, or told to stop and
                # on its way out. Either way its ffmpeg has the loopback, and
                # a second one beside it is what wedges the device. Wait.
                pass
        elif started is None:
            # Its own session: Ctrl-C in our terminal is ours to act on.
            started = subprocess.Popen(
                [sys.executable, os.path.join(HERE, "guard.py"), device,
                 str(width), str(height), str(fps), fifo, pidfile],
                start_new_session=True)
        elif started.poll() is not None:
            sys.exit(WEDGED.format(device))
        try:
            if time.monotonic() > deadline:
                sys.exit(WEDGED.format(device))
            time.sleep(0.1)
        except BaseException:           # Ctrl-C too, before anything holds it for us
            if started is not None:
                started.terminate()
            raise
    os.set_blocking(fd, True)
    with open(pidfile) as f:
        pid, width, height = map(int, f.read().split())
    return HeldSink(fd, pid), width, height


def restart_argv(argv, fd, pid, size, failed=None, preview=False):
    """Our own command line again, with the loopback we are handing ourselves
    and whether the preview was asked for, which no saved default knows."""
    argv = [a for a in argv if not a.startswith(("--sink=", "--failed="))
            and a not in ("--preview", "--no-preview")]
    argv.append("--preview" if preview else "--no-preview")
    argv.append(f"--sink={fd},{pid},{size[0]},{size[1]}")
    if failed:
        argv.append(f"--failed={failed}")
    return argv


def restart(sink, size, failed=None, preview=False):
    """--hold: back to waiting, as a fresh Python in the same process.

    Every model and the CUDA context go with the old image, which nothing
    short of that frees. The guard holding the loopback is another process
    and our end of its FIFO comes along, so the meeting sees a still card for
    the two seconds this takes and never loses the device. The caller has
    stopped everything else that writes to it.
    """
    sink.stdin.flush()
    fd = sink.stdin.fileno()
    os.set_inheritable(fd, True)
    # OpenCV opens the camera without close-on-exec. One caught half open by
    # an ABORT START is released by nobody, and would come along and keep the
    # camera busy for every start after this.
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{name}").startswith("/dev/video"):
                os.set_inheritable(int(name), False)
        except OSError:
            pass
    # Ignored signals stay ignored across exec: an ABORT START that arrives
    # while Python is starting again would otherwise kill it, loopback and all.
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable,
                              *restart_argv(sys.argv, fd, sink.pid, size, failed, preview)])


class Preview:
    """ffplay fed from its own thread, so a window nobody looks at can't slow the stream.

    GNOME stops frame callbacks to a covered window, ffplay then stops reading,
    and a blocking write in the main loop held the camera at ~4 fps. A frame
    that arrives while the last one is still being written is dropped instead.
    """

    def __init__(self, proc):
        self.proc = proc
        self._frames = queue.Queue(maxsize=1)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            frame = self._frames.get()
            try:
                self.proc.stdin.write(frame)
            except (OSError, ValueError):
                return      # window closed; the stream carries on

    def poll(self):
        return self.proc.poll()

    def show(self, frame):
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            pass

    def close(self):
        # Not close_pipe: closing stdin waits on a write ffplay may never finish,
        # and ffplay holds no loopback device that a hard stop could wedge.
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=5)


def open_preview(width, height, fps):
    """Preview through ffplay.

    cv2.imshow is not an option: opencv-python-headless is built with GUI: NONE
    and raises "function is not implemented" regardless of what you do.
    """
    cmd = [
        # -autoexit: if aicam dies the window goes with it, instead of
        # sitting there with your last frame in it.
        "ffplay", "-hide_banner", "-loglevel", "error", "-autoexit",
        "-fflags", "nobuffer", "-flags", "low_delay",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-window_title", "aicam preview", "-i", "-",
    ]
    # SDL names the window's class after the binary, so GNOME shows "ffplay"
    # with no icon. As "aicam" it matches the desktop entry, like the panel.
    env = dict(os.environ, SDL_VIDEO_X11_WMCLASS="aicam", SDL_VIDEO_WAYLAND_WMCLASS="aicam")
    try:
        return Preview(subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env))
    except FileNotFoundError:
        # Toggled live as well as at startup, so a missing ffplay must not be fatal.
        print("aicam: preview needs ffplay (apt install ffmpeg)", file=sys.stderr)
        return None


# ---------------------------------------------------------------- snapshots

def _xdg_pictures():
    return subprocess.run(["xdg-user-dir", "PICTURES"], capture_output=True,
                          text=True, check=True, timeout=2).stdout


def pictures_dir(run=_xdg_pictures, fallback="~/Pictures"):
    """Where a snapshot goes when no path was given: where the desktop keeps pictures."""
    try:
        found = run().strip()
    except (OSError, subprocess.SubprocessError):
        found = ""
    directory = found or os.path.expanduser(fallback)
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return os.path.expanduser("~")
    return directory


def open_new_snapshot(directory, now=None, suffix=".png"):
    """aicam-<time>.png in `directory`, opened for writing, never one that exists.

    Exclusive create rather than an exists() check: two snapshots in the same
    second are encoded on two threads, and both would see the name as free.
    """
    stem = os.path.join(directory, time.strftime("aicam-%Y%m%d-%H%M%S", time.localtime(now)))
    n = 1
    while True:
        try:
            return open(stem + (f"-{n}" if n > 1 else "") + suffix, "xb")
        except FileExistsError:
            n += 1


def save_snapshot(rgb, target, done, warn, run=_xdg_pictures):
    """Write one output frame as a PNG. Runs on a thread of its own: encoding
    1080p takes tens of milliseconds, a whole frame. A disk that is full or a
    path that is wrong is said, never raised - it would take the camera down."""
    try:
        ok, png = cv2.imencode(".png", rgb[:, :, ::-1])     # cv2 wants BGR
        if not ok:
            raise ValueError("could not encode the frame")
        f = open(target, "wb") if isinstance(target, str) else \
            open_new_snapshot(pictures_dir(run))
        with f:
            f.write(png.tobytes())
        done(f.name)
    except (OSError, ValueError, cv2.error) as exc:
        warn(f"snapshot failed: {exc}")


# ---------------------------------------------------------------- recording

# out: what the loopback gets. green: you alone on #00FF00, for a chroma key.
# alpha: you alone with a real alpha channel - VP9 in WebM, ~100 MB a minute,
# which OBS's media source and browsers play transparent. ProRes 4444 was
# measured at ~5 GB a minute, which is no use for a loop you keep.
RECORD_MODES = {"out": ".mp4", "green": ".mp4", "alpha": ".webm"}
GREEN = (0.0, 1.0, 0.0)


def _xdg_videos():
    return subprocess.run(["xdg-user-dir", "VIDEOS"], capture_output=True,
                          text=True, check=True, timeout=2).stdout


def record_command(mode, path, width, height, fps):
    """ffmpeg reading raw frames on stdin and encoding them for `mode`.

    Timestamps come from the wall clock and the output is resampled to a
    constant `fps`, so a stretch where aicam ran slow still plays back at the
    speed it happened - a loop of you must not look sped up.
    """
    # niced: the encoder takes every core it can get, and the camera must keep its 30 fps.
    cmd = ["nice", "-n", "10", "ffmpeg", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-use_wallclock_as_timestamps", "1",
           "-pix_fmt", "rgba" if mode == "alpha" else "rgb24",
           "-s", f"{width}x{height}", "-i", "-",
           "-fps_mode", "cfr", "-r", str(fps)]
    if mode == "alpha":
        # Realtime VP9 measured 3.5x faster than 30 fps at 1080p.
        cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-deadline", "realtime",
                "-cpu-used", "8", "-row-mt", "1", "-b:v", "0", "-crf", "32"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    return cmd + ["-y", path]


def record_frame(mode, fgr, pha):
    """The subject alone, for the modes that leave the room out. Straight
    (not premultiplied) colour under the alpha, which is what VP9 carries."""
    if mode == "alpha":
        return torch.cat([fgr, pha], dim=1)
    green = torch.tensor(GREEN, device=fgr.device, dtype=fgr.dtype).view(1, 3, 1, 1)
    return fgr * pha + green * (1 - pha)


def to_host(frame):
    """(1, C, H, W) floats in 0..1 on the GPU -> (H, W, C) uint8 on the host."""
    frame = (frame.clamp(0, 1) * 255).round().to(torch.uint8)
    return frame[0].permute(1, 2, 0).contiguous().cpu().numpy()


class Recorder:
    """ffmpeg fed from its own thread, like the preview, but a recording should
    not lose frames to a hiccup: two seconds are queued before any is dropped.
    The camera never waits on the encoder."""

    def __init__(self, mode, path, width, height, fps, warn):
        if mode not in RECORD_MODES:
            raise ValueError(f"unknown record mode {mode!r}")
        self.mode, self.path, self.warn = mode, path, warn
        self.dropped = 0
        self.proc = subprocess.Popen(record_command(mode, path, width, height, fps),
                                     stdin=subprocess.PIPE)
        self._frames = queue.Queue(maxsize=2 * fps)
        self._pump_thread = threading.Thread(target=self._pump, daemon=True)
        self._pump_thread.start()

    def _pump(self):
        while (frame := self._frames.get()) is not None:
            try:
                self.proc.stdin.write(frame)
            except (OSError, ValueError):
                self.warn(f"recording stopped: ffmpeg exited ({self.path})")
                return

    def write(self, frame):
        try:
            self._frames.put_nowait(frame.tobytes())
        except queue.Full:
            if self.dropped == 0:
                self.warn("recording falls behind, dropping frames")
            self.dropped += 1

    def close(self):
        """Blocks until ffmpeg has written the file; call it off the render loop."""
        self._frames.put(None)
        self._pump_thread.join(timeout=30)
        close_pipe(self.proc, timeout=30)


def new_recording_path(mode, target, run=_xdg_videos):
    """`target` if a path was given, else aicam-<time> in the desktop's videos dir."""
    if isinstance(target, str):
        return target
    with open_new_snapshot(pictures_dir(run, fallback="~/Videos"),
                           suffix=RECORD_MODES[mode]) as f:
        return f.name


# ------------------------------------------------------- live control messages

def apply_overlay_message(msg, overlay, device):
    """Apply an overlay / overlay_layer message and return the overlay to use.

    A layer on its own moves the clip that is already playing, keeping the same
    object so the footage does not jump back to its first frame.
    """
    if "overlay" not in msg:
        if "overlay_layer" in msg and overlay is not None:
            layer = msg["overlay_layer"]
            if layer not in overlays.LAYERS:
                raise ValueError(f"unknown overlay layer {layer!r}")
            overlay.layer = layer
        return overlay

    fresh = None
    if msg["overlay"]:
        # Opened before the old one is closed, so a bad path leaves you with the
        # clip you already had rather than nothing at all.
        fresh = overlays.VideoOverlay(msg["overlay"], device,
                                      mode=msg.get("overlay_mode", "luma"),
                                      layer=msg.get("overlay_layer", "front"))
    if overlay is not None:
        overlay.close()
    return fresh


def apply_background_message(msg, background, device, dtype,
                             width=None, height=None, fps=30, history_path=None):
    """Apply a background message and return the background source to use.

    The frame size travels with the message because a screen grab has to be
    scaled to it by ffmpeg rather than by us.
    """
    fresh = overlays.open_background(msg["background"], device, dtype,
                                     width=width, height=height, fps=fps) \
        if msg["background"] else None
    if fresh is not None:
        # Only after it opened: a typo never reaches the recent list.
        history.remember(msg["background"], history_path)
        # A rendered background that only changed its wall or its sky keeps
        # its figures where they were.
        if hasattr(fresh, "inherit"):
            fresh.inherit(background)
    if background is not None:
        background.close()
    return fresh


def open_panel(spec, panel, device, dtype, width, height, fps):
    """Pull a window out of the screen and into the frame, or drop the one held.

    Reopening the same window is a no-op rather than a restart: the pinch that
    grabs a panel already on screen must not blink it.
    """
    if panel is not None and (spec is None or spec == panel.source.path):
        if spec is None:
            panel.close()
            return None
        return panel
    if panel is not None:
        panel.close()
    if spec is None:
        return None
    return desktop.FloatingWindow(spec, device, dtype, width, height, fps=fps)


# ---------------------------------------------------------------- arguments

def build_parser():
    p = argparse.ArgumentParser(description="GPU-accelerated virtual webcam")
    p.add_argument("--input", default="/dev/video0",
                   help="/dev/videoN, or a video file to run instead of a camera")
    p.add_argument("--output", default="/dev/video10")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)

    p.add_argument("--mode", default="blur", choices=["blur", "cinematic"],
                   help="blur = uniform defocus; cinematic = depth-graded bokeh and studio light")
    p.add_argument("--background", metavar="IMAGE|VIDEO|desktop|shapes",
                   help="replace the background with an image, a video file, the "
                        "screen (desktop, desktop:HDMI-4, desktop:left, desktop:right, "
                        "desktop:window:<title>), or rendered 3D shapes that keep "
                        "clear of you (shapes, shapes:dusk, shapes:studio; shapes:christmas and "
                        "shapes:easter for the seasons' figures, shapes:season to "
                        "pick by the date), or with nothing floating in them: "
                        "shapes:snow, shapes:stars, shapes:aurora. Or a mix of your "
                        "own, a wall, figures and sky joined by +: "
                        "shapes:night+stars+christmas+snow (see README)")
    p.add_argument("--figure-size", type=float, default=1.0, metavar="0.4-2",
                   help="rendered backgrounds: how big the figures are, 1 being as designed")
    p.add_argument("--figure-count", type=float, default=None, metavar="0-24",
                   help="rendered backgrounds: how many figures are showing "
                        "(default: as many as the background brings)")
    p.add_argument("--weather", default=None, choices=list(weather.KINDS),
                   help="something falling through the picture, behind you and in "
                        "front, whatever the background is")
    p.add_argument("--weather-amount", type=float, default=1.0, metavar="0-2",
                   help="how much of it falls, 1 being as designed; also the snow "
                        "of shapes:snow and shapes:christmas")
    p.add_argument("--aurora", type=float, default=1.0, metavar="0-2",
                   help="shapes:aurora: how strong the northern lights are")
    p.add_argument("--shooting-stars", type=float, default=0.6, metavar="PER_MINUTE",
                   help="shapes:stars and shapes:aurora: how often a shooting star "
                        "crosses, on average (0 = never)")
    p.add_argument("--settle", action=argparse.BooleanOptionalAction, default=True,
                   help="--weather snow: let it settle on you while you sit still")
    p.add_argument("--blur", type=float, default=40.0, help="blur mode: background defocus")

    p.add_argument("--aperture", type=float, default=45.0,
                   help="cinematic: maximum bokeh radius, i.e. how shallow the focus is")
    # Off by default. The effect is built for point lights - lamps, fairy lights -
    # which bloom into discs. A large bright area such as a window or an open door
    # simply floods and turns white.
    p.add_argument("--highlights", type=float, default=0.0,
                   help="cinematic: bloom point lights into bokeh discs (try 0.8 in the evening)")
    p.add_argument("--keep-near", type=float, default=0.35, metavar="THRESHOLD",
                   help="cinematic + --background: how much in front of you survives replacement")
    p.add_argument("--light", type=float, default=0.25, help="cinematic: virtual key light (0 = off)")
    p.add_argument("--rim", type=float, default=0.4, help="cinematic: rim light (0 = off)")

    p.add_argument("--parallax", type=float, default=0.0, metavar="PERCENT",
                   help="virtual camera move through the depth map, as a percentage "
                        "of frame width (0 = off, 2-4 is plenty)")
    p.add_argument("--parallax-period", type=float, default=12.0, metavar="SECONDS",
                   help="how long one parallax orbit takes")

    p.add_argument("--overlay", metavar="VIDEO", help="mix in a video file")
    p.add_argument("--overlay-mode", default="luma", choices=["luma", "chroma"],
                   help="luma = bright-on-black footage; chroma = green screen")
    p.add_argument("--overlay-z", type=float, default=None,
                   help="place the overlay at this depth so you can occlude it")
    p.add_argument("--overlay-layer", default="front", choices=list(overlays.LAYERS),
                   help="front = over the finished frame; back = behind you, "
                        "mixed into the background so you cover it")

    p.add_argument("--gestures", action=argparse.BooleanOptionalAction, default=True,
                   help="trigger reactions with hand gestures (needs mediapipe)")
    p.add_argument("--gesture-hold", type=float, default=0.8, metavar="SECONDS",
                   help="how long a gesture must be held still before it fires")
    p.add_argument("--auto-frame", action=argparse.BooleanOptionalAction, default=False,
                   help="crop and zoom to follow you around the frame")
    p.add_argument("--frame-zoom", type=float, default=1.6, metavar="FACTOR",
                   help="auto-frame: how far in it may crop (1 = no zoom)")
    p.add_argument("--gesture-face-guard", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="ignore gestures made with the hand over the face")
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=False,
                   help="flip the camera left to right, so reaching right moves "
                        "right on screen; backgrounds and held windows are not "
                        "flipped, so text in them stays readable")
    p.add_argument("--ink", default=drawing.DEFAULT_INK, choices=sorted(drawing.PALETTE),
                   help="colour of air-drawn strokes")
    p.add_argument("--tool", default=drawing.DEFAULT_TOOL, choices=list(drawing.TOOLS),
                   help="what a pinch does while drawing: pen, laser, line, "
                        "rect or eraser")
    p.add_argument("--ink-width", type=float, default=7.0, metavar="PX",
                   help="thickness of air-drawn strokes")
    p.add_argument("--pinch", type=float, default=None, metavar="RATIO",
                   help="how tight a pinch has to be, as fingertip gap over hand "
                        "size; watch `pinch_gap` in aicamctl state to tune it")
    p.add_argument("--gesture-model", default=os.path.join(HERE, "models", "hand_landmarker.task"))
    p.add_argument("--particles", type=int, default=3000, help="particle pool size")
    p.add_argument("--socket", default=None, help="control socket path")
    p.add_argument("--no-control", action="store_true", help="do not open a control socket")
    p.add_argument("--no-settings", action="store_true",
                   help="ignore the startup defaults in ~/.config/aicam/settings.json")

    p.add_argument("--downsample", type=float, default=0.25,
                   help="resolution the matting model works at, as a fraction of full")
    # Measured at 1080p with downsample 0.25: resnet50 142 fps, mobilenetv3 139.
    # The network runs at 480x270 where the GPU has slack, so the larger model is
    # free here and gives cleaner edges. mobilenetv3 is for weaker machines.
    p.add_argument("--variant", default="resnet50", choices=["resnet50", "mobilenetv3"])
    # Measured on an RTX 4070 SUPER at 1080p: fp32 ~149 fps, fp16 ~130 fps. The
    # model is too small for half precision to pay for its conversion cost.
    p.add_argument("--fp16", action="store_true", help="half precision (measured slower, halves VRAM)")
    p.add_argument("--preview", action=argparse.BooleanOptionalAction, default=False,
                   help="show a window while running")
    p.add_argument("--stats", action="store_true", help="print frame rate")
    p.add_argument("--hold", action="store_true",
                   help="how the panel starts it: open the loopback with a card on "
                        "it and wait - no camera, no models - for `aicamctl engage`; "
                        "then keep the card out, with the picture in a preview "
                        "window, until `aicamctl live`. `aicamctl disengage` goes "
                        "back to waiting without ever letting go of the loopback")
    p.add_argument("--sink", help=argparse.SUPPRESS)      # restart() to itself
    p.add_argument("--failed", help=argparse.SUPPRESS)    # likewise: why it is waiting again
    return p


# ---------------------------------------------------------------- main

def read_args():
    parser = build_parser()
    used = {}
    # Twice: once to learn whether to read the saved defaults at all, then for
    # real with them in place, so a flag on the command line still wins.
    if not parser.parse_known_args()[0].no_settings:
        used = startup.apply(parser, startup.load())
        if used:
            print(f"aicam: startup defaults from {startup.default_path()}: "
                  + ", ".join(sorted(used)), file=sys.stderr)
    return parser.parse_args(), used


class Disengage(BaseException):
    """SIGUSR1 while loading: the panel's ABORT START. Not an Exception, for
    the reason KeyboardInterrupt is not: a loader's own `except Exception`
    would take it for a model that failed to load and carry on."""


def lock_output(device):
    """One aicam to a loopback, or exit. Two writers on one is what wedges it.

    The control socket says the same, but not in the seconds a held aicam
    spends restarting itself, when it has none. The lock is on an fd that
    restart() carries across, so it is held for as long as the loopback is.
    """
    path = os.path.join(os.path.dirname(control.default_socket_path()),
                        f"aicam-{os.path.basename(device)}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"aicam: already running on {device} (aicamctl stop)")
    os.set_inheritable(fd, True)


def main():
    args, used = read_args()
    started = time.monotonic()
    if args.hold and args.no_control:
        sys.exit("aicam: --hold waits for a command, so it needs the control socket")

    if not args.no_control:
        try:
            control.send({"query": "state"}, args.socket, timeout=1.0)
            sys.exit("aicam: already running (aicamctl stop, or --no-control)")
        except ConnectionError:
            pass    # nobody there, the socket is ours

    if not os.path.exists(args.output):
        sys.exit(
            f"aicam: {args.output} does not exist. The loopback module is not loaded:\n"
            f"  sudo modprobe v4l2loopback devices=1 "
            f"video_nr={args.output.rsplit('video', 1)[-1]} "
            f'card_label="AI Cam" exclusive_caps=1'
        )
    if not torch.cuda.is_available():
        sys.exit("aicam: no CUDA device found")

    device = torch.device("cuda")
    dtype = torch.float16 if args.fp16 else torch.float32

    def camera():
        try:
            got = open_camera(args.input, args.width, args.height, args.fps)
        except RuntimeError as exc:
            sys.exit(f"aicam: {exc}")
        if got[1:] != (args.width, args.height):
            print(f"aicam: camera gave {got[1]}x{got[2]}", file=sys.stderr)
        return got

    # The camera and the loopback come first, before any model: the device then
    # shows up in the meeting at once, with a card saying it is starting, rather
    # than ten seconds later. Opening the camera is also the likeliest thing to
    # fail, and better said before the wait than after it.
    #
    # Held, the loopback comes before the camera too, which is not opened until
    # someone engages. Its size then has to be the one asked for rather than the
    # one the camera gives, and it stays that for as long as the loopback is open.
    cap = None
    if args.sink:
        fd, pid, width, height = map(int, args.sink.split(","))
        sink = HeldSink(fd, pid)
    else:
        lock_output(args.output)
        if args.hold:
            sink, width, height = hold_sink(args.output, args.width, args.height, args.fps)
        else:
            # A guard left holding its card by a held aicam that died: its
            # ffmpeg has the loopback, and ours must not open beside it.
            if control.stop_guard(args.output):
                waited = time.monotonic()
                while control.guard_pid(args.output) and time.monotonic() - waited < 10:
                    time.sleep(0.1)
            cap, width, height = camera()
            sink = open_sink(args.output, width, height, args.fps)
            # ffmpeg takes over a second to fail against a wedged loopback device, so
            # a shorter check lets it through and we crash later on the first write.
            time.sleep(1.5)
            if sink.poll() is not None:
                cap.release()
                sys.exit(WEDGED.format(args.output))
    size = (width, height)
    boot = bootscreen.BootScreen(sink, width, height, quiet=args.hold,
                                 fade=not args.sink).start()
    # Until there is a picture, a preview shows what the meeting sees: the
    # card. `keep` is whether one was asked for, as opposed to opened by
    # --hold for the picture, and goes with us back to waiting.
    keep = args.preview
    boot.also = preview = open_preview(width, height, args.fps) if keep else None

    # From the sink on, nothing may kill ffmpeg outright: that leaves the
    # loopback wedged. While loading, SIGTERM and Ctrl-C unwind through the
    # except below, which closes it; in the loop they only set `stop`, and the
    # loop closes it. SIGUSR1 is the panel's ABORT START and, held, means back
    # to waiting rather than gone.
    stop = again = False
    quitting = False        # a stop that was asked for: no going back to waiting

    def abort_boot(signum, _frame):
        raise Disengage if signum == signal.SIGUSR1 else KeyboardInterrupt

    def handle_signal(signum, _frame):
        nonlocal stop, again, quitting
        stop, again = True, signum == signal.SIGUSR1
        quitting = quitting or not again

    def quit_waiting():
        """A stop sent while nothing was reading the socket: during a model
        load, or the tidying up before a restart. It must not be lost."""
        nonlocal quitting
        if server is not None and any(m.get("quit") for m in server.drain()):
            quitting = True
        return quitting

    def on_signals(handler, usr1=None):
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                signal.signal(signum, handler)
            signal.signal(signal.SIGUSR1, usr1 or handler)
        except ValueError:
            pass    # not the main thread; the caller owns shutdown

    # Up before the models, so the panel can tell waiting from loading from
    # running, and so there is something to tell `engage`.
    server = None if args.no_control else ControlServer(args.socket)
    about = {"hold": args.hold, "pid": os.getpid(), "output": args.output}
    if args.hold:
        # Nothing to abort while waiting, so an ABORT START that comes late is
        # ignored rather than taken for a stop.
        on_signals(handle_signal, signal.SIG_IGN)
        engaged = False
        while not (stop or engaged or sink.poll() is not None):
            # Closed by hand counts as switched off.
            keep = keep and preview is not None and preview.poll() is None
            for msg in server.drain():
                stop = stop or bool(msg.get("quit"))
                engaged = engaged or bool(msg.get("engage"))
                if "preview" in msg and bool(msg["preview"]) != keep:
                    keep = not keep
                    if preview is not None:
                        preview.close()
                    boot.also = preview = open_preview(width, height, args.fps) if keep else None
            server.state = {"phase": "waiting", "failed": args.failed,
                            "preview": keep, **about}
            time.sleep(0.05)
        if not engaged:
            boot.stop()
            if preview is not None:
                preview.close()
            server.close()
            close_pipe(sink)
            print("aicam: stopped", file=sys.stderr)
            sys.exit(0 if stop else "aicam: the guard let go of the loopback")
        # Read again: the panel's STARTUP DEFAULTS may have changed while we waited.
        args, used = read_args()
    if server:
        server.state = {"phase": "loading", "preview": keep, **about}

    on_signals(abort_boot)
    detector = background_source = None
    try:
        if cap is None:
            cap, width, height = camera()
        boot.say("loading the matting model")
        print(f"aicam: loading {args.variant} on {torch.cuda.get_device_name(0)}", file=sys.stderr)
        matting = torch.hub.load("PeterL1n/RobustVideoMatting", args.variant, trust_repo=True)
        matting = matting.eval().to(device, dtype)

        boot.say("loading depth")
        depth_model = DepthEstimator(device, dtype)
        print("aicam: loaded MiDaS_small for depth", file=sys.stderr)

        if args.gestures:
            boot.say("loading hand tracking")
            try:
                from gestures import GestureDetector, GESTURE_SCENES
                detector = GestureDetector(args.gesture_model, pinch_on=args.pinch,
                                           hold=args.gesture_hold,
                                           face_guard=args.gesture_face_guard)
                print(f"aicam: gestures active ({', '.join(GESTURE_SCENES)})", file=sys.stderr)
            except ImportError:
                print("aicam: mediapipe not available, gestures off "
                      "(use .venv/bin/python, or --no-gestures)", file=sys.stderr)
            except Exception as exc:
                print(f"aicam: gestures off ({exc})", file=sys.stderr)

        if args.background:
            boot.say("opening the background")
        try:
            background_source = overlays.open_background(
                args.background, device, dtype,
                width=width, height=height, fps=args.fps) if args.background else None
            if background_source is not None:
                history.remember(args.background)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            # A saved default that has gone away - a deleted file, a window that
            # is closed today - is not worth a camera that will not start. One
            # typed on the command line is: that was asked for just now.
            if "background" not in used or args.background != used["background"]:
                raise SystemExit(f"aicam: {exc}")
            print(f"aicam: saved background unavailable, starting without it: {exc}",
                  file=sys.stderr)
            background_source = None
    except BaseException as exc:
        # Aborted or failed while loading: take the card down and close the
        # loopback properly, so the next start does not find it wedged. A
        # second Ctrl-C must not cut that short, so from here they only flag.
        on_signals(handle_signal)
        boot.stop()
        if preview is not None:
            preview.close()
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()
        quit_waiting()
        if server is not None:
            server.close()
        if args.hold and not quitting and not isinstance(exc, KeyboardInterrupt) \
                and sink.poll() is None:
            # Held, the loopback outlives a start that failed or was aborted.
            failed = None
            if isinstance(exc, SystemExit):
                failed = str(exc.code).removeprefix("aicam: ")
                print(exc.code, file=sys.stderr)
            elif not isinstance(exc, Disengage):
                failed = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            restart(sink, size, failed, keep)
        close_pipe(sink)
        if isinstance(exc, (KeyboardInterrupt, Disengage)):
            print("aicam: aborted while starting", file=sys.stderr)
            sys.exit(0)
        raise
    on_signals(handle_signal)
    boot.stop()

    # Held, nothing reaches the loopback but the card until `live` says so, and
    # the preview is how the picture gets looked at first.
    live = not args.hold
    card = bootscreen.card(*size, quiet=True)
    failed = None
    if preview is not None and (preview.poll() is not None or (width, height) != size):
        preview.close()     # gone, or the camera's size is not the card's
        preview = None
    if preview is None and (keep or args.hold):
        preview = open_preview(width, height, args.fps)
    if server:
        print(f"aicam: control socket at {server.path}", file=sys.stderr)
    gpu = telemetry.GpuPoller() if server else None
    budget = telemetry.Budget()
    events = telemetry.EventLog()

    def warn(text):
        """Said on stderr for the terminal, and in the event log for the panel."""
        print(f"aicam: {text}", file=sys.stderr)
        events.add(f"error: {text}")

    snapshot = None         # a snapshot asked for: True, or the path to write it to
    last_snapshot = None

    def snapped(path):
        nonlocal last_snapshot
        last_snapshot = path
        events.add(f"snapshot: {os.path.basename(path)}")

    recorder = None         # a Recorder while a recording runs
    last_recording = None

    def stop_recording():
        nonlocal recorder
        if recorder is None:
            return
        rec_, recorder = recorder, None
        events.add(f"record: stopped {os.path.basename(rec_.path)}")
        # ffmpeg drains its queue and writes the moov atom; that is seconds, not a frame.
        threading.Thread(target=rec_.close, daemon=True).start()

    pool = particles.ParticleSystem(device, capacity=args.particles)
    canvas = drawing.Canvas(device)
    draw_mode = False
    ink = args.ink
    tool = args.tool
    active = []
    falling = weather.Weather(args.weather, device) if args.weather else None
    settle = args.settle
    settled = weather.Settled()
    overlay = None
    if args.overlay:
        overlay = overlays.VideoOverlay(args.overlay, device, mode=args.overlay_mode,
                                        z=args.overlay_z, layer=args.overlay_layer)

    settings = {k: getattr(args, k) for k in TUNABLE}
    if settings["figure_count"] is None:
        settings["figure_count"] = float(getattr(background_source, "natural", 7))
    for problem in scenery.registries()["problems"]:
        print(f"aicam: {scenery.default_path()}: skipped {problem}", file=sys.stderr)
    print(f"aicam: {args.input} -> {args.output} ({width}x{height}), Ctrl-C to stop",
          file=sys.stderr)

    # RVM is recurrent: the state carried between frames is what keeps the matte
    # steady over time instead of shimmering around hair and shoulders.
    rec = [None] * 4
    muted = False
    panel = None            # the window being held in the frame, if any
    mirror = args.mirror
    # Reactions can be switched off while the hand tracker keeps running: the
    # pinch pointer is a pointing device, not a party trick, and a false
    # confetti is a different annoyance from losing the ability to drag a window.
    gestures_on = detector is not None
    auto_frame = args.auto_frame
    framer = effects.AutoFramer()
    was_pinching = False

    # Muting releases the camera outright, so the lamp goes out - a mute you
    # cannot see is not a mute. Nothing arrives from the device then, and the
    # loopback still has to be fed, so the loop runs on black frames and paces
    # itself. Note the cost: with the camera closed no hand is visible, so only
    # the panel and aicamctl can unmute again.
    blank = np.zeros((height, width, 3), np.uint8)

    def set_muted(on):
        nonlocal cap, muted
        if on == muted:
            return
        if on:
            cap.release()
            cap = None
        else:
            try:
                cap = open_camera(args.input, args.width, args.height, args.fps)[0]
            except RuntimeError as exc:
                warn(f"{exc}, staying muted")
                return
        muted = on
        events.add("mute: on" if on else "mute: off")


    def start(name):
        if name in SCENES:
            active.append(SCENES[name](device))
            return True
        # Not a scene but fired like one: across the night sky, if that is the
        # background, and otherwise nothing.
        if name == "shooting_star" and hasattr(background_source, "shoot"):
            return background_source.shoot()
        return False

    frames, fps_now, t0 = 0, 0.0, time.monotonic()
    last = time.monotonic()

    try:
        with torch.no_grad():
            while not stop:
                # Only the frames that feed a state update, every 15th.
                budget.start(server is not None and frames % 15 == 14)
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok and not is_device(args.input):
                        # A clip that ran out. Rewind rather than stop: an input
                        # file is there to be watched for as long as you like.
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok:
                        print("aicam: lost the camera feed", file=sys.stderr)
                        events.add("camera feed lost")
                        failed = "lost the camera feed"
                        break
                else:
                    # The camera used to do the pacing. Sleep out whatever is
                    # left of the frame budget instead, or ffmpeg is handed
                    # black frames as fast as the GPU can make them.
                    frame = blank
                    idle = 1.0 / args.fps - (time.monotonic() - last)
                    if idle > 0:
                        time.sleep(idle)
                # Includes waiting for the camera, so a fast pipeline shows a long
                # capture: the frame rate is the camera's, not ours.
                budget.lap("capture", "cpu")

                now = time.monotonic()
                dt = min(now - last, 0.1)      # clamp so a hiccup cannot teleport particles
                last = now

                # Flipped here, before anything reads it: matting, depth and the
                # hand tracker all then work in the same coordinates as the output,
                # so a hand moving right moves right on screen. The background and
                # any held window are composited later and stay unflipped, which is
                # what keeps their text readable.
                if mirror:
                    frame = cv2.flip(frame, 1)

                if detector is not None:
                    detector.submit(frame)
                    for gesture in detector.poll():
                        if not gestures_on:
                            continue    # drained anyway, so nothing fires late
                        from gestures import GESTURE_SCENES
                        if start(GESTURE_SCENES.get(gesture, "")):
                            events.add(f"gesture: {GESTURE_SCENES[gesture]}")

                if server is not None:
                    for msg in server.drain():
                        if msg.get("quit") or msg.get("disengage"):
                            stop, again = True, not msg.get("quit")
                            quitting = quitting or bool(msg.get("quit"))
                        if "live" in msg:
                            live = bool(msg["live"])
                            events.add("live: on" if live else "live: off, card out")
                        if "mirror" in msg:
                            mirror = bool(msg["mirror"])
                        if "auto_frame" in msg:
                            auto_frame = bool(msg["auto_frame"])
                            framer.reset()
                        if "gestures" in msg:
                            gestures_on = bool(msg["gestures"]) and detector is not None
                        if "mute" in msg:
                            set_muted(bool(msg["mute"]))
                        if "preview" in msg:
                            keep = bool(msg["preview"])
                            if msg["preview"] and (preview is None or preview.poll() is not None):
                                preview = open_preview(width, height, args.fps)
                                events.add("preview: on")
                            elif not msg["preview"] and preview is not None:
                                preview.close()
                                preview = None
                                events.add("preview: off")
                        if "weather" in msg:
                            kind = msg["weather"]
                            if kind is None or kind in weather.KINDS:
                                falling = weather.Weather(kind, device) if kind else None
                                events.add(f"weather: {kind or 'off'}")
                            else:
                                warn(f"unknown weather {kind!r} "
                                     f"(have {', '.join(weather.KINDS)})")
                        if "settle" in msg:
                            settle = bool(msg["settle"])
                        if "trigger" in msg and start(msg["trigger"]):
                            events.add(f"trigger: {msg['trigger']}")
                        if msg.get("snapshot"):
                            snapshot = msg["snapshot"]
                        if "record" in msg:
                            stop_recording()
                            mode = msg["record"]
                            if mode:
                                try:
                                    path = new_recording_path(mode, msg.get("path"))
                                    recorder = Recorder(mode, path, width, height,
                                                        args.fps, warn)
                                    last_recording = path
                                    events.add(f"record: {mode} {os.path.basename(path)}")
                                except (KeyError, ValueError, OSError) as exc:
                                    warn(f"record failed: {exc}")
                        if msg.get("clear"):
                            active.clear()
                            pool.alive[:] = False
                            events.add("clear")
                        if "draw" in msg:
                            draw_mode = bool(msg["draw"]) and detector is not None
                            events.add("draw: on" if draw_mode else "draw: off")
                            if msg["draw"] and detector is None:
                                warn("nothing to draw with - hand tracking "
                                     "is off (needs mediapipe and --gestures)")
                            if not draw_mode:
                                canvas.end()
                        if "ink" in msg and msg["ink"] in drawing.PALETTE:
                            ink = msg["ink"]
                            canvas.end()      # a colour change starts a new stroke
                        if "tool" in msg and msg["tool"] in drawing.TOOLS:
                            tool = msg["tool"]
                            canvas.end()
                        if msg.get("erase"):
                            canvas.clear()
                        if msg.get("undo"):
                            canvas.undo()
                        if "set" in msg:
                            for k, v in msg["set"].items():
                                if k in TUNABLE:
                                    settings[k] = float(v)
                        if "overlay" in msg or "overlay_layer" in msg:
                            try:
                                overlay = apply_overlay_message(msg, overlay, device)
                                events.add(f"overlay: {history.label(overlay.path)}, "
                                           f"{overlay.layer}" if overlay else "overlay: off")
                            except (FileNotFoundError, ValueError) as exc:
                                warn(exc)
                        if "window" in msg:
                            try:
                                panel = open_panel(msg["window"], panel, device, dtype,
                                                   width, height, args.fps)
                                events.add(f"window: {panel.label}" if panel else "window: off")
                            except (ValueError, RuntimeError) as exc:
                                warn(exc)
                        if "background" in msg:
                            try:
                                cast = getattr(getattr(background_source, "recipe", None),
                                               "cast", None)
                                background_source = apply_background_message(
                                    msg, background_source, device, dtype,
                                    width=width, height=height, fps=args.fps)
                                # Other figures: as many as they bring. The same
                                # ones keep the number the slider was left at.
                                if hasattr(background_source, "recipe") and \
                                        background_source.recipe.cast != cast:
                                    settings["figure_count"] = float(background_source.natural)
                                events.add(f"background: {history.label(background_source.path)}"
                                           if background_source else "background: off")
                            # A bad path, an unknown monitor, a Wayland session: say so
                            # and keep running on the background that already works.
                            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                                warn(exc)

                # Pinch to hold. Grabbing an empty hand pulls out whatever screen
                # is already the background, so the trick needs no setup at all.
                pointer = detector.pointer if detector is not None else None
                pinching = bool(pointer and pointer[2])
                if pinching and not was_pinching and not draw_mode:
                    # Any deliberate pinch takes the panel, wherever it is: making
                    # the user find a rectangle with their fingertips is a game,
                    # not a feature. The smoothing turns the jump into a glide.
                    if panel is not None:
                        panel.held = True
                    elif background_source is not None and \
                            desktop.is_desktop_spec(background_source.path):
                        try:
                            panel = open_panel(background_source.path, None, device,
                                               dtype, width, height, args.fps)
                            panel.x, panel.y = pointer[0], pointer[1]
                            panel.held = True
                        except (ValueError, RuntimeError) as exc:
                            print(f"aicam: {exc}", file=sys.stderr)
                elif not pinching and panel is not None and not draw_mode:
                    panel.held = False
                was_pinching = pinching

                if panel is not None and panel.held and pointer is not None:
                    panel.move_to(pointer[0], pointer[1])

                # Gestures, the socket and the pinch, all on the host. The GPU is idle
                # since the last frame's download, so its clock is the host's here.
                budget.lap("control")
                src = torch.from_numpy(frame).to(device, non_blocking=True)
                src = src.permute(2, 0, 1)[None].flip(1).to(dtype) / 255.0     # BGR -> RGB

                fgr, pha, *rec = matting(src, *rec, downsample_ratio=settings["downsample"])
                budget.lap("matting")      # includes the upload
                d = depth_model(src)
                budget.lap("depth")

                # Ink goes down here and nowhere else: this is the one point in
                # the frame where the depth map exists, and every point of a
                # stroke has to keep the depth of the fingertip that drew it.
                # Ages the laser whether or not a hand is in shot: ink that
                # fades has to keep fading while you go back to talking.
                canvas.update(now)
                if draw_mode:
                    if pointer is not None and pointer[2]:
                        canvas.begin(tool)
                        canvas.extend(pointer[0], pointer[1], d,
                                      colour=ink, width=settings["ink_width"])
                    else:
                        canvas.end()

                # A rendered background that moves out of your way needs to know
                # where you are, and this is the first point the matte exists.
                if background_source is not None and hasattr(background_source, "observe"):
                    background_source.observe(pha)
                    background_source.snowfall = settings["weather_amount"]
                    background_source.aurora = settings["aurora"]
                    background_source.shooting_stars = settings["shooting_stars"]
                    background_source.figures = settings["figure_count"]
                    background_source.figure_size = settings["figure_size"]
                # A video background hands over a new frame here; a still one hands
                # back the same tensor every time.
                background = background_source.sample(height, width) \
                    if background_source is not None else None
                if falling is not None:
                    falling.flakes.amount = settings["weather_amount"]
                    falling.step(dt, height, width)
                    # Into the plate, so cinematic mode's own compositing puts
                    # you in front of it. A background that already snows is
                    # not snowed on twice.
                    if background is not None and not (
                            falling.kind == "snow"
                            and "snow" in getattr(background_source, "flakes", ())):
                        background = falling.layer(background, near=False)

                # One virtual camera move per frame, applied to the plate only: the
                # subject is composited afterwards so its edge cannot smear into
                # the background it is sliding over.
                pdx = pdy = 0.0
                if settings["parallax"] > 0:
                    # Half the amplitude vertically: an orbit, not a circle, which
                    # is what a camera on a real dolly does.
                    ang = 2 * math.pi * time.monotonic() / max(settings["parallax_period"], 0.1)
                    amp = settings["parallax"] / 50.0     # percent of width -> grid units
                    pdx, pdy = amp * math.sin(ang), amp * 0.5 * math.cos(ang)

                solid = (pha > 0.9).to(d.dtype)
                focus = float((d * solid).sum() / solid.sum()) if float(solid.sum()) > 100 \
                    else float(d.median())

                if background is not None and (pdx or pdy):
                    # Flat depth: a backdrop is a plane, so it pans rigidly. The
                    # subject is drawn from the unwarped camera frame and stays put.
                    background = effects.parallax(background, torch.zeros_like(d),
                                                  pdx, pdy, focus)

                # Only worth paying for when the plate is about to move; standing
                # still, the subject covers their own ghost exactly.
                plate = effects.fill_behind(src, pha) if (pdx or pdy) else src

                if muted:
                    # Camera off: the background is the whole picture. The matte is
                    # still computed, so unmuting is instant and depth keeps working
                    # for the particles.
                    base = background if background is not None else torch.zeros_like(src)
                    subject, subject_alpha = src, torch.zeros_like(pha)
                else:
                    if args.mode == "cinematic":
                        coc = effects.circle_of_confusion(d, pha, strength=1.0)
                        if background is not None:
                            base = effects.replace_background(src, fgr, pha, coc, background,
                                                              threshold=settings["keep_near"])
                            subject_alpha = torch.zeros_like(pha)   # already composited
                            subject = base
                        else:
                            bg = plate
                            if settings["highlights"] > 0:
                                bg = effects.highlight_boost(bg, 0.85, settings["highlights"])
                            base = effects.layered_bokeh(bg, coc, settings["aperture"])
                            subject, subject_alpha = fgr, pha
                    elif background is not None:
                        base, subject, subject_alpha = background, fgr, pha
                    else:
                        base = effects.bokeh(plate, settings["blur"])
                        subject, subject_alpha = fgr, pha

                if background is None and (pdx or pdy):
                    base = effects.parallax(base, d, pdx, pdy, focus)

                if falling is not None and background is None:
                    base = falling.layer(base, near=False)

                # After the camera move: the panel is in your hand, not in the room.
                if panel is not None:
                    base = panel.draw(base)

                # Sampled once per frame whichever layer it sits on. The layer is read
                # here too, because a clip that ends is closed on the spot.
                clip, clip_layer = None, None
                if overlay is not None:
                    clip, clip_layer = overlay.sample(height, width), overlay.layer
                    if overlay.finished:
                        overlay.close()
                        overlay = None

                if clip_layer == "back":
                    # Into the background before you are composited, so you cover it
                    # and particles behind you still pass in front of it.
                    base = overlays.composite_over(base, clip)

                budget.lap("look")         # background, bokeh, parallax, panel
                for scene in list(active):
                    scene.spawn(pool, dt, width, height, focus)
                    if not scene.advance(dt):
                        active.remove(scene)
                pool.update(dt)

                front, behind = pool.render(height, width, scene_depth=d)
                if not canvas.empty:
                    # Same two layers as the particles, so the ink is occluded by
                    # the same rule and needs no compositing step of its own.
                    ink_front, ink_behind = canvas.render(height, width, scene_depth=d)
                    front = drawing.over(ink_front, front)
                    behind = drawing.over(ink_behind, behind)
                out = particles.composite(base, subject, subject_alpha, front, behind)
                if falling is not None and falling.kind == "snow" and settle:
                    settled.update(torch.zeros_like(pha) if muted else pha, dt,
                                   fall=settings["weather_amount"])
                    out = settled.draw(out)
                else:
                    settled.clear()
                if falling is not None:
                    out = falling.layer(out, near=True)
                budget.lap("particles")    # and the ink and the weather

                if clip_layer == "front":
                    out = overlays.composite_over(out, clip)

                if args.mode == "cinematic" and not muted and \
                        (settings["light"] > 0 or settings["rim"] > 0):
                    out = effects.studio_light(out, pha, d,
                                               key=settings["light"], rim=settings["rim"])

                # Last of all, so the particles, the overlay and the held panel
                # are all carried by the same camera move.
                if auto_frame:
                    out = framer.apply(out, pha, settings["frame_zoom"])
                budget.lap("light")        # front overlay, studio light, auto-frame

                out = to_host(out)
                if recorder is not None:
                    if recorder.mode == "out":
                        recorder.write(out)
                    else:
                        # Muted means no subject: an empty, all-green or clear frame.
                        recorder.write(to_host(record_frame(
                            recorder.mode, fgr, torch.zeros_like(pha) if muted else pha)))
                budget.lap("transfer")

                # Exactly what the loopback gets. `out` is a fresh array every
                # frame and nothing writes to it, so the thread needs no copy.
                if snapshot:
                    threading.Thread(target=save_snapshot, daemon=True,
                                     args=(out, snapshot, snapped, warn)).start()
                    snapshot = None

                try:
                    # shortcut: a camera of another shape than the loopback was
                    # opened with is stretched to it; letterbox if that ever shows.
                    sink.stdin.write(
                        bootscreen.advert(card, time.time()).tobytes() if not live
                        else out.tobytes() if (width, height) == size
                        else cv2.resize(out, size).tobytes())
                except BrokenPipeError:
                    print("aicam: ffmpeg closed the pipe. If the loopback device is wedged,\n"
                          "  sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback",
                          file=sys.stderr)
                    break
                budget.lap("write", "cpu")
                budget.finish()

                if preview is not None and preview.poll() is None:
                    preview.show(out)

                frames += 1
                if frames % 15 == 0:
                    elapsed = time.monotonic() - t0
                    fps_now = frames / elapsed
                    if args.stats:
                        print(f"\raicam: {fps_now:5.1f} fps  {pool.count:4d} particles",
                              end="", file=sys.stderr)
                    frames, t0 = 0, time.monotonic()
                    if server is not None:
                        server.state = {
                            "phase": "live" if live else "standby",
                            "hold": args.hold,
                            "pid": os.getpid(),
                            "fps": round(fps_now, 1),
                            "particles": pool.count,
                            "hands": detector.hands_visible if detector else 0,
                            "mode": args.mode,
                            "preview": preview is not None and preview.poll() is None,
                            "muted": muted,
                            "mirror": mirror,
                            "gestures": gestures_on,
                            "auto_frame": auto_frame,
                            "window": panel.label if panel else None,
                            "draw": draw_mode,
                            "ink": ink,
                            "tool": tool,
                            "ink_points": canvas.count,
                            "pinch": pinching,
                            "pinch_gap": detector.pinch_gap if detector else None,
                            "scenes": [s.name for s in active],
                            "weather": falling.kind if falling else None,
                            "settle": settle,
                            "overlay": overlay.path if overlay else None,
                            "overlay_layer": overlay.layer if overlay else args.overlay_layer,
                            "background": background_source.path if background_source else None,
                            "gpu": gpu.latest,
                            "vram": torch.cuda.memory_reserved() // 2**20,
                            "budget": budget.ms,
                            "uptime": round(time.monotonic() - started, 1),
                            "camera": f"{width}x{height}",
                            "output": args.output,
                            "variant": args.variant,
                            "events": events.recent(),
                            "last_snapshot": last_snapshot,
                            "recording": recorder.mode if recorder else None,
                            "last_recording": last_recording,
                            **settings,
                        }

    except Exception as exc:
        if not args.hold:
            raise
        traceback.print_exc()
        failed = f"{type(exc).__name__}: {exc}"
    finally:
        if server is not None:
            # Not "live" any more, for the seconds the tidying takes.
            server.state = {"phase": "stopping", **about}
        if args.hold and sink.poll() is None:
            # The card first: tidying up takes seconds, and the meeting should
            # spend them looking at that, not at the last frame of you.
            try:
                sink.stdin.write(bootscreen.advert(card, time.time()).tobytes())
                sink.stdin.flush()
            except Exception:       # a courtesy; what follows is not
                pass
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()
        if overlay is not None:
            overlay.close()
        if panel is not None:
            panel.close()
        if background_source is not None:
            background_source.close()

        def back():
            return args.hold and (again or failed) and not quit_waiting() \
                and sink.poll() is None

        if not back():
            close_pipe(sink)
        try:
            if recorder is not None:
                recorder.close()    # here it may block: the file must be finished
            keep = keep and preview is not None and preview.poll() is None
            if preview is not None:
                preview.close()
        finally:
            # Asked again here: finishing a recording takes seconds, and a
            # stop may have come in them.
            go = back()
            if server is not None:
                server.close()
            if go:
                restart(sink, size, failed, keep)
            close_pipe(sink)
    print("\naicam: stopped", file=sys.stderr)


if __name__ == "__main__":
    main()
