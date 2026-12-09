#!/usr/bin/env python3
"""Tk control panel for a running aicam.

Gestures are convenient when they work and useless when they don't, so every
effect needs a button too. This talks to the same control socket as `aicamctl`,
which means the panel can be opened, closed and reopened without disturbing the
pipeline.
"""

import collections
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import control  # noqa: E402
import history  # noqa: E402
import hud  # noqa: E402
import scenery  # noqa: E402
import settings  # noqa: E402

BACKGROUNDS = os.path.join(HERE, "backgrounds")
# A tile for each of scenery.PRESETS, the backgrounds that are one name;
# tests/test_scenery.py checks none is missing. Presets of your own, from
# scenery.json, get tiles after these.
# Spec, tile label, glyph, and whether the tile wears the warm status colour.
# Three to a row; the second row is the seasons, and SEASON is whichever of
# them the calendar says, or the gold between them. The third has nothing
# floating in it: an evening of snow, and the sky.
SHAPES = [("shapes", "3D GOLD", "◆", True),
          ("shapes:dusk", "3D DUSK", "◈", False),
          ("shapes:studio", "3D STUDIO", "◇", False),
          ("shapes:christmas", "3D CHRISTMAS", "❄", False),
          ("shapes:easter", "3D EASTER", "✿", False),
          ("shapes:season", "3D SEASON", "◷", False),
          ("shapes:snow", "SNOW", "❅", False),
          ("shapes:stars", "STARS", "✧", False),
          ("shapes:aurora", "AURORA", "≋", False)]
IMAGE_OR_VIDEO = ("*.jpg", "*.jpeg", "*.png", "*.webp",
                  "*.mp4", "*.mov", "*.mkv", "*.webm", "*.gif", "*.avi")
VIDEO = ("*.mp4", "*.mov", "*.mkv", "*.webm", "*.gif", "*.avi")

SCENES = ["confetti", "hearts", "fireworks", "balloons", "rain"]
SCENE_GLYPHS = {"confetti": "✦", "hearts": "♥", "fireworks": "✺",
                "balloons": "◍", "rain": "⁞"}
# weather.KINDS, spelled out for the same reason as SHAPES.
# tests/test_weather.py keeps the two in step.
WEATHER = [("snow", "❄"), ("rain", "⁞"), ("leaves", "❧"), ("petals", "✿"),
           ("fireflies", "✺")]
INKS = ["white", "yellow", "pink", "cyan", "green", "orange"]
TOOLS = ["pen", "laser", "line", "rect", "eraser"]
SLIDERS = [
    ("aperture", 0, 90, "Depth of field"),
    ("light", 0, 1, "Key light"),
    ("rim", 0, 1, "Rim light"),
    ("highlights", 0, 2, "Bokeh highlights"),
    ("blur", 0, 100, "Blur (blur mode)"),
    ("parallax", 0, 6, "Parallax (3D)"),
    ("frame_zoom", 1, 2.5, "Auto-frame zoom"),
    ("ink_width", 1, 20, "Ink width"),
]
# The same, but they live next to what they turn up and down: under WEATHER,
# and under MIX for what only a rendered background has.
WEATHER_SLIDERS = [
    ("weather_amount", 0, 2, "How much falls"),
]
MIX_SLIDERS = [
    ("figure_count", 0, scenery.MOST, "How many figures"),
    ("figure_size", 0.4, 2, "Figure size"),
    ("aurora", 0, 2, "Aurora strength"),
    ("shooting_stars", 0, 6, "Shooting stars/min"),
]
# What aicam prints on stderr as it starts, in order, so the panel can tell how
# far a launch has come. Lines missing (no gestures) just skip a step.
STAGES = ["loading", "loaded MiDaS", "gestures", "control socket", "Ctrl-C to stop"]
# What the boot log calls each of them.
BOOT_LABELS = ["matting model", "MiDaS depth", "hand tracking", "control socket",
               "camera → loopback"]
# aicam's stderr when the panel starts it. A file, not a pipe: aicam outlives
# the panel, and a pipe nobody reads any more kills it on its next print.
LOG = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir(), "aicam.log")


class Panel:
    def __init__(self, root, socket_path=None):
        self.root = root
        self.socket_path = socket_path
        self.connected = False
        self._suppress = False
        self.proc = None
        self.last = {}              # what aicam last said of itself; {} when silent
        self.phase = None           # waiting, loading, standby or live; None when silent
        self.pid = None             # the held aicam that last answered, while it lives
        self.output = "/dev/video10"    # the loopback it holds, as it last said
        self.stopping = False       # stop() was asked for, and aicam is not gone yet
        self._closing = False
        self.launching = False      # ENGAGE sent, and aicam still says "waiting"
        self.aborted = False
        self.failed = False
        self.snapshot = None
        self.last_files = {}
        self.fps_history = collections.deque(maxlen=50)

        hud.setup(root)
        root.title("aicam")
        root.minsize(hud.px(380), hud.px(300))

        # The header and the buttons below stay put; only the middle scrolls.
        # Whether the camera is live, and the button that changes it, must
        # never be a scroll away. ENGAGE is made first so it is first on Tab.
        foot = tk.Frame(root, bg=hud.BG)
        foot.grid(row=2, column=0, columnspan=2, sticky="ew", padx=hud.px(12),
                  pady=(hud.px(4), hud.px(8)))
        foot.columnconfigure(1, weight=1)
        self.run_button = hud.Button(foot, "▶ ENGAGE", self.toggle_run,
                                     height=36, size=15)
        self.run_button.grid(row=2, column=1, sticky="ew")
        # What lets the picture out to the meeting, and takes it back. Only
        # there while aicam runs; until it is pressed the meeting sees a card.
        self.live_button = hud.Button(foot, "● GO LIVE", self.toggle_live,
                                      color=hud.RED, height=36, size=15)
        self.live_button.grid(row=1, column=0, columnspan=2, sticky="ew",
                              pady=(0, hud.px(4)))
        self.live_button.grid_remove()
        self.capture_button = hud.Button(foot, "◉ CAPTURE", self.capture,
                                         color=hud.BRIGHT, height=36, size=13)
        self.capture_button.configure(width=hud.px(130), state="disabled")
        self.capture_button.grid(row=2, column=0, sticky="ew", padx=(0, hud.px(6)))
        self.snapshot_link = hud.Button(foot, "", self.open_snapshot, color=hud.SOFT,
                                        height=20, size=10)
        self.snapshot_link.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        self.snapshot_link.grid_remove()
        # AI Cam itself: off, there is no camera for the meeting to pick and
        # nothing of aicam runs. On is what opening the panel does.
        self.stream = tk.BooleanVar()
        hud.Toggle(foot, "VIRTUAL CAMERA", self.stream, self.toggle_stream).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(hud.px(4), 0))

        self.header = hud.Header(root)
        self.header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=hud.px(8),
                         pady=(hud.px(8), 0))

        body = self._scrolling_body(root)
        body.columnconfigure(0, weight=1)
        self._row = 0

        # Telemetry and the boot sequence share a row: one or the other.
        self.telemetry = hud.Telemetry(body)
        self.telemetry.grid(row=0, column=0, sticky="ew", pady=(4, 0))
        self.boot = tk.Frame(body, bg=hud.BG)
        self.boot.grid(row=0, column=0, sticky="ew", pady=(4, 0))
        self.boot.columnconfigure(0, weight=1)
        self.progress = hud.BootLog(self.boot, BOOT_LABELS)
        self.progress.grid(row=0, column=0, sticky="ew")
        # aicam's own last line under the log, and on failure its last words.
        self.stage = tk.Label(self.boot, bg=hud.BG, fg=hud.MUTED, font=hud.font(11),
                              justify="left", anchor="w", wraplength=340)
        self.stage.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.boot.bind("<Configure>",
                       lambda e: self.stage.configure(wraplength=max(e.width - 8, 100)))
        self.boot.grid_remove()
        self._row = 1

        box = self._section(body, "REACTIONS")
        self.tiles = {}
        for i, name in enumerate(SCENES):
            tile = hud.Button(box, name.upper(), lambda n=name: self.trigger(n),
                              glyph=SCENE_GLYPHS[name], height=46)
            tile.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0))
            box.columnconfigure(i, weight=1, uniform="tile")
            self.tiles[name] = tile
        hud.Button(box, "✕ CLEAR ALL", self.clear, color=hud.AMBER).grid(
            row=1, column=0, columnspan=len(SCENES), sticky="ew", pady=(4, 0))

        self.vars = {}
        self.sliders = {}
        box = self._section(body, "WEATHER")
        self.weather, self.weather_tiles = None, {}
        for i, (name, glyph) in enumerate(WEATHER):
            # The tile of what is falling now turns it off again.
            tile = hud.Button(box, name.upper(), lambda n=name: self.send(
                {"weather": None if self.weather == n else n}), glyph=glyph, height=46)
            tile.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0))
            box.columnconfigure(i, weight=1, uniform="tile")
            self.weather_tiles[name] = tile
        self.settle = tk.BooleanVar(value=True)
        hud.Toggle(box, "SNOW SETTLES ON YOU", self.settle,
                   lambda: self.send({"settle": self.settle.get()})).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        # Only a night sky has anywhere for one to go: STARS or AURORA below.
        hud.Button(box, "☄ SHOOTING STAR", lambda: self.trigger("shooting_star")).grid(
            row=1, column=3, columnspan=2, sticky="ew", padx=(4, 0), pady=(4, 0))
        for i, entry in enumerate(WEATHER_SLIDERS):
            self._slider(box, *entry).grid(row=2 + i, column=0, columnspan=len(WEATHER),
                                           sticky="ew")

        box = self._section(body, "SYSTEMS")
        self.preview = tk.BooleanVar()
        self.muted = tk.BooleanVar()
        self.mirror = tk.BooleanVar()
        self.gestures = tk.BooleanVar()
        self.auto_frame = tk.BooleanVar()
        self.draw = tk.BooleanVar()
        for i, (text, key, var) in enumerate([
                ("PREVIEW", "preview", self.preview), ("MUTE", "mute", self.muted),
                ("MIRROR", "mirror", self.mirror), ("GESTURES", "gestures", self.gestures),
                ("AUTO-FRAME", "auto_frame", self.auto_frame),
                ("PINCH DRAW", "draw", self.draw)]):
            hud.Toggle(box, text, var, lambda k=key, v=var: self.send({k: v.get()})).grid(
                row=i // 3, column=i % 3, sticky="ew",
                padx=(0 if i % 3 == 0 else 4, 0), pady=(0, 3))
            box.columnconfigure(i % 3, weight=1, uniform="toggle")

        box = self._section(body, "RECORD")
        box.columnconfigure(1, weight=1)
        self.record_mode = tk.StringVar(value="out")
        self.recording = None
        self._label(box, "MODE").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self._combo(box, self.record_mode, ["out", "green", "alpha"]).grid(
            row=0, column=1, sticky="ew", padx=(0, 8))
        self.record_button = hud.Button(box, "● RECORD", self.toggle_record, color=hud.RED)
        self.record_button.configure(width=hud.px(130), state="disabled")
        self.record_button.grid(row=0, column=2, sticky="ew")

        box = self._section(body, "DRAW IN THE AIR")
        box.columnconfigure((1, 3), weight=1)
        hud.Button(box, "UNDO", lambda: self.send({"undo": True})).grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=(0, 2), pady=(0, 4))
        hud.Button(box, "ERASE ALL", lambda: self.send({"erase": True})).grid(
            row=0, column=2, columnspan=2, sticky="ew", padx=(2, 0), pady=(0, 4))
        self.tool = tk.StringVar(value="pen")
        self.ink = tk.StringVar(value="yellow")
        self._label(box, "TOOL").grid(row=1, column=0, sticky="w", padx=(0, 6))
        self.tool_box = tools = self._combo(box, self.tool, TOOLS)
        tools.grid(row=1, column=1, sticky="ew", padx=(0, 8))
        tools.bind("<<ComboboxSelected>>",
                   lambda _e: self.send({"tool": self.tool.get()}))
        self._label(box, "INK").grid(row=1, column=2, sticky="w", padx=(0, 6))
        self.ink_box = inks = self._combo(box, self.ink, INKS)
        inks.grid(row=1, column=3, sticky="ew")
        inks.bind("<<ComboboxSelected>>",
                  lambda _e: self.send({"ink": self.ink.get()}))

        box = self._section(body, "OPTICS")
        box.columnconfigure(0, weight=1)
        for i, entry in enumerate(SLIDERS):
            self._slider(box, *entry).grid(row=i, column=0, sticky="ew")

        box = self._section(body, "OVERLAY")
        box.columnconfigure((1, 3), weight=1)
        self.overlay_mode = tk.StringVar(value="luma")
        self._label(box, "MODE").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self._combo(box, self.overlay_mode, ["luma", "chroma"]).grid(
            row=0, column=1, sticky="ew", padx=(0, 8))
        # Sent on its own, so moving a clip between layers does not restart it.
        self.overlay_layer = tk.StringVar(value="front")
        self._label(box, "LAYER").grid(row=0, column=2, sticky="w", padx=(0, 6))
        self.layer_box = layers = self._combo(box, self.overlay_layer, ["front", "back"])
        layers.grid(row=0, column=3, sticky="ew")
        layers.bind("<<ComboboxSelected>>", lambda _e: self.send(
            {"overlay_layer": self.overlay_layer.get()}))
        hud.Button(box, "CHOOSE VIDEO…", self.pick_overlay).grid(
            row=1, column=0, columnspan=3, sticky="ew", padx=(0, 4), pady=(4, 0))
        hud.Button(box, "REMOVE", lambda: self.send({"overlay": None})).grid(
            row=1, column=3, sticky="ew", pady=(4, 0))

        box = self._section(body, "BACKGROUND")
        box.columnconfigure((0, 1, 2), weight=1, uniform="bg")
        self.background_label = tk.Label(box, text="none", bg=hud.BG, fg=hud.TEXT,
                                         font=hud.font(11), anchor="w")
        self.background_label.grid(row=0, column=0, columnspan=3, sticky="ew",
                                   pady=(0, 4))
        # The rendered shapes first and as big as the reactions: one click,
        # no menu, and the one background here that needs no file at all.
        reg = scenery.registries()
        tiles = SHAPES + [(f"{scenery.PREFIX}:{name}", name.upper(), "✎", False)
                          for name in reg["presets"] if name not in scenery.PRESETS]
        for i, (spec, label, glyph, warm) in enumerate(tiles):
            column = i % 3
            hud.Button(box, label, lambda spec=spec: self.send({"background": spec}),
                       glyph=glyph, height=46, color=hud.AMBER if warm else None).grid(
                row=1 + i // 3, column=column, sticky="ew",
                padx=(0 if column == 0 else 4, 0), pady=(0, 4))
        first = 1 + (len(tiles) + 2) // 3
        for row, buttons in enumerate([
                [("BUNDLED…", self.pick_bundled, 1),
                 ("IMAGE/VIDEO…", self.pick_background, 1),
                 ("REMOVE", lambda: self.send({"background": None}), 1)],
                [("HOLD A WINDOW…", lambda: self.pick_desktop(hold=True), 2),
                 ("DROP", lambda: self.send({"window": None}), 1)],
                [("SCREEN OR WINDOW…", self.pick_desktop, 2),
                 ("RECENT…", self.pick_recent, 1)]], start=first):
            column = 0
            for text, command, span in buttons:
                hud.Button(box, text, command).grid(
                    row=row, column=column, columnspan=span, sticky="ew",
                    padx=(0 if column == 0 else 4, 0), pady=(0, 4))
                column += span
        self._label(box, "STREAM A URL · YouTube or a direct video link").grid(
            row=row + 1, column=0, columnspan=3, sticky="w", pady=(1, 1))
        self.url = tk.StringVar()
        entry = ttk.Entry(box, textvariable=self.url, font=hud.font(12))
        entry.grid(row=row + 2, column=0, columnspan=2, sticky="ew", padx=(0, 4))
        entry.bind("<Return>", lambda _e: self.use_url())
        hud.Button(box, "PASTE URL", self.use_url).grid(row=row + 2, column=2, sticky="ew")

        # A rendered background taken apart: one wall, any figures, any sky.
        # Each chip flips one ingredient of whatever is running and sends the
        # recipe that makes; the lit ones are what is in it now.
        box = self._section(body, "MIX A BACKGROUND")
        box.columnconfigure((0, 1, 2, 3), weight=1, uniform="mix")
        self.recipe, self.chips = scenery.Recipe(), {}
        row = 0
        for title, names in (("WALL · one of", reg["walls"]),
                             ("FIGURES · any of", reg["casts"]),
                             ("SKY · any of", scenery.SKY),
                             ("POLYHEDRA MADE OF", reg["materials"])):
            self._label(box, title).grid(row=row, column=0, columnspan=4, sticky="w",
                                         pady=(2, 1))
            for i, name in enumerate(names):
                chip = hud.Button(box, name.upper(), lambda n=name: self.mix(n))
                chip.grid(row=row + 1 + i // 4, column=i % 4, sticky="ew",
                          padx=(0 if i % 4 == 0 else 4, 0), pady=(0, 3))
                self.chips[name] = chip
            row += 1 + (len(names) + 3) // 4
        for i, entry in enumerate(MIX_SLIDERS):
            self._slider(box, *entry).grid(row=row + i, column=0, columnspan=4, sticky="ew")

        self._startup_section(body)

        box = self._section(body, "EVENT LOG")
        box.columnconfigure(0, weight=1)
        self.events = hud.EventLog(box)
        self.events.grid(row=0, column=0, sticky="ew")

        # Everything exists by now. From the root down, so the header and the
        # buttons under the scrolling part scroll it too.
        self.wheel_scrolling(root)
        self.refresh()
        self.animate()

    def _startup_section(self, body):
        """What aicam starts with: ~/.config/aicam/settings.json, edited here.

        Saved on every change. Nothing is sent to a running aicam - the
        toggles under SYSTEMS are for now, these are for next time.
        """
        box = self._section(body, "STARTUP DEFAULTS")
        box.columnconfigure((1, 3), weight=1)
        saved = settings.load()
        self._label(box, "applied at the next ENGAGE · flags on the command line win").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 3))

        toggles = tk.Frame(box, bg=hud.BG)
        toggles.grid(row=1, column=0, columnspan=4, sticky="ew")
        self.startup = {}
        for i, (key, text) in enumerate(settings.TOGGLES):
            var = tk.BooleanVar(value=saved.get(key, settings.DEFAULTS[key]))
            self.startup[key] = var
            hud.Toggle(toggles, text, var, lambda k=key: self._save_startup(k)).grid(
                row=i // 3, column=i % 3, sticky="ew",
                padx=(0 if i % 3 == 0 else 4, 0), pady=(0, 3))
            toggles.columnconfigure(i % 3, weight=1, uniform="startup")

        self.startup_mode = tk.StringVar(value=saved.get("mode", settings.DEFAULTS["mode"]))
        self._label(box, "MODE").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=(2, 0))
        mode = self._combo(box, self.startup_mode, ["blur", "cinematic"])
        mode.grid(row=2, column=1, sticky="ew", padx=(0, 8), pady=(2, 0))
        mode.bind("<<ComboboxSelected>>", lambda _e: self._save_startup("mode"))

        self.startup_background = tk.StringVar()
        self._label(box, "BACKDROP").grid(row=2, column=2, sticky="w", padx=(0, 6), pady=(2, 0))
        self.startup_background_box = backdrop = self._combo(box, self.startup_background, [])
        backdrop.grid(row=2, column=3, sticky="ew", pady=(2, 0))
        # Filled when it opens, so a background added since is in the list.
        backdrop.configure(postcommand=self._fill_startup_backgrounds)
        backdrop.bind("<<ComboboxSelected>>", lambda _e: self._save_startup("background"))
        self._fill_startup_backgrounds()
        self._show_startup_background(saved.get("background"))

        hud.Button(box, "USE WHAT IS RUNNING NOW", self.startup_from_running).grid(
            row=3, column=0, columnspan=3, sticky="ew", padx=(0, 4), pady=(4, 0))
        hud.Button(box, "RESET", self.reset_startup, color=hud.AMBER).grid(
            row=3, column=3, sticky="ew", pady=(4, 0))

    def startup_backgrounds(self):
        """(label, source) for the BACKDROP list: none, the 3D shapes, what is
        in backgrounds/, then whatever was used recently."""
        choices = [("none", None)] + [(label.lower(), spec) for spec, label, _, _ in SHAPES]
        suffixes = tuple(pattern[1:] for pattern in IMAGE_OR_VIDEO)
        try:
            names = sorted((n for n in os.listdir(BACKGROUNDS)
                            if n.lower().endswith(suffixes)), key=str.lower)
        except OSError:
            names = []
        choices += [(os.path.splitext(n)[0], os.path.join(BACKGROUNDS, n)) for n in names]
        known = {source for _, source in choices}
        for entry in history.load():
            if entry["source"] not in known:
                choices.append((history.label(entry["source"]), entry["source"]))
                known.add(entry["source"])
        saved = settings.load().get("background")
        if saved not in known:
            choices.append((history.label(saved), saved))
        return choices

    def _fill_startup_backgrounds(self):
        self._backdrops = self.startup_backgrounds()
        self.startup_background_box.configure(values=[label for label, _ in self._backdrops])

    def _show_startup_background(self, source):
        for label, candidate in self._backdrops:
            if candidate == source:
                self.startup_background.set(label)
                return
        self.startup_background.set(history.label(source) if source else "none")

    def _save_startup(self, key):
        if key == "mode":
            value = self.startup_mode.get()
        elif key == "background":
            # By place, not by label: beach.jpg and beach.mp4 are both "beach".
            at = self.startup_background_box.current()
            value = self._backdrops[at][1] if at >= 0 else None
        else:
            value = self.startup[key].get()
        settings.update({key: value})

    def _load_startup(self):
        """Redraw the section from the file."""
        saved = settings.load()
        for key, var in self.startup.items():
            var.set(saved.get(key, settings.DEFAULTS[key]))
        self.startup_mode.set(saved.get("mode", settings.DEFAULTS["mode"]))
        self._fill_startup_backgrounds()
        self._show_startup_background(saved.get("background"))

    def startup_from_running(self):
        """Make what aicam is doing now - toggles, look, background, ink - the
        way it starts next time. Needs a running aicam to ask."""
        reply = self.send({"query": "state"})
        state = reply.get("state", {}) if reply and reply.get("ok") else None
        # One that only holds its card answers too, and has no look to copy:
        # taking its silence on the background for "none" would erase yours.
        if state is None or state.get("phase", "live") not in ("standby", "live"):
            self.header.show(self.header.mode, "ENGAGE first: there is nothing to copy")
            return
        # The state calls the face guard nothing, so it keeps its saved value.
        # Held, the preview is open because holding opened it, not by choice.
        changes = {k: state[k] for k in settings.KEYS
                   if k in state and not (k == "preview" and state.get("hold"))}
        settings.update(settings.clean(changes) | {"background": state.get("background")})
        self._load_startup()

    def reset_startup(self):
        """Back to aicam's built-in defaults, by emptying the file."""
        settings.save({})
        self._load_startup()

    def _slider(self, box, key, lo, hi, label):
        """A slider for one of aicam's tunables, kept where `refresh` finds it."""
        self.vars[key] = var = tk.DoubleVar()
        self.sliders[key] = hud.Slider(box, label.upper(), lo, hi, var,
                                       lambda: self.on_slide(key))
        return self.sliders[key]

    def _section(self, body, title):
        """A titled block in the scrolling body; returns the frame to fill."""
        hud.Section(body, title).grid(row=self._row, column=0, sticky="ew",
                                      pady=(hud.px(7), hud.px(3)))
        box = tk.Frame(body, bg=hud.BG)
        box.grid(row=self._row + 1, column=0, sticky="ew")
        self._row += 2
        return box

    @staticmethod
    def _label(parent, text):
        return tk.Label(parent, text=text, bg=hud.BG, fg=hud.SOFT, font=hud.font(10))

    @staticmethod
    def _combo(parent, variable, values):
        return ttk.Combobox(parent, textvariable=variable, values=values,
                            state="readonly", width=8, font=hud.font(12))

    # ---------------------------------------------------------------- layout

    def _scrolling_body(self, root):
        """Put the controls in a canvas that scrolls when the window is short.

        The panel has grown past the height of a laptop screen, and a control
        you cannot reach is worse than one that is a scroll away. ENGAGE and
        the header sit outside it and never scroll away; the background
        buttons, at the bottom, are what this is for. The scrollbar only appears when there is something to
        scroll to; at full height it would just be a stripe of nothing.
        """
        view = tk.Canvas(root, highlightthickness=0, takefocus=0, bg=hud.BG, height=1)
        bar = ttk.Scrollbar(root, orient="vertical", command=view.yview)
        view.configure(yscrollcommand=bar.set)
        view.grid(row=1, column=0, sticky="nsew", padx=(hud.px(12), 0))
        root.rowconfigure(1, weight=1)
        root.columnconfigure(0, weight=1)

        body = tk.Frame(view, bg=hud.BG, padx=0, pady=0)
        window = view.create_window((0, 0), window=body, anchor="nw")
        self._view, self._bar, self._body = view, bar, body

        def fit(_event=None):
            view.configure(scrollregion=view.bbox("all"))
            needed = body.winfo_reqheight() > view.winfo_height()
            if needed and not bar.winfo_ismapped():
                bar.grid(row=1, column=1, sticky="ns")
            elif not needed and bar.winfo_ismapped():
                bar.grid_remove()
                view.yview_moveto(0)        # or the top stays scrolled away

        # The inner frame is told how wide to be, rather than being left at its
        # requested width: a canvas window does not stretch on its own, and a
        # panel whose buttons stop short of the edge looks broken.
        body.bind("<Configure>", fit)
        # 12 px short of the edge, so the panel keeps its right margin.
        view.bind("<Configure>", lambda e: (view.itemconfigure(window, width=e.width - hud.px(12)),
                                            fit()))

        # Sized once the window manager has placed it: until then there is no
        # telling which monitor it landed on, and on a multi-head session that
        # is the whole question.
        root.bind("<Map>", self._on_map)
        return body

    def _on_map(self, _event=None):
        self.root.unbind("<Map>")
        self.root.after_idle(self._fit_to_screen)

    def wheel_scrolling(self, widget):
        """Bind the wheel on every control, not only on the canvas.

        Binding the canvas and relying on Enter/Leave is the usual trick, but
        the canvas is covered by the controls: the pointer is hardly ever over
        it. Binding each widget also settles what a wheel over a combobox does -
        ttk hands it to the box, so scrolling past the Tool or Ink list would
        quietly change the tool. Here it scrolls the panel and the value stays
        where it was, which is why the handler answers "break".
        """
        for sequence in ("<Button-4>", "<Button-5>", "<MouseWheel>"):
            widget.bind(sequence, self._wheel)
        for child in widget.winfo_children():
            self.wheel_scrolling(child)

    def _wheel(self, event):
        # X11 sends buttons 4 and 5; everything else sends <MouseWheel>.
        if self._bar.winfo_ismapped():
            up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
            self._view.yview_scroll(-2 if up else 2, "units")
        return "break"

    def _fit_to_screen(self):
        """Open tall enough for the whole panel, unless the screen is smaller.

        Asked of the controls, not of the window: a canvas reports its own
        default size rather than the size of what is inside it, so the window
        would open 264 px tall and immediately need scrolling it did not need.
        The fixed header and footer come on top of the scrolling part.
        """
        self.root.update_idletasks()
        wanted = (self.root.winfo_reqheight() - self._view.winfo_reqheight()
                  + self._body.winfo_reqheight())
        room = self._monitor_height() - 120             # panels, title bar, margin
        height = min(wanted, room)
        width = max(self._body.winfo_reqwidth() + hud.px(24), hud.px(420))
        if height < wanted:
            width += self._bar.winfo_reqwidth()         # room for the scrollbar
        self.root.geometry(f"{width}x{height}")

    def _monitor_height(self):
        """The height of the monitor this window is on.

        Not `winfo_screenheight`: on a multi-head X11 session that is the whole
        virtual desktop - 2160 for a 4K screen beside a 1050 one - so the panel
        would open 2040 tall on the small screen and run off the bottom, which
        is the one case the scrolling is here for.
        """
        x = self.root.winfo_x() + self.root.winfo_width() // 2
        y = self.root.winfo_y()
        try:
            import desktop      # cheap: it shells out to xrandr, no torch
            for m in desktop.list_monitors():
                if m.x <= x < m.x + m.width and m.y <= y < m.y + m.height:
                    return m.height
        except Exception:
            pass                # no xrandr, or not X11: the virtual size will do
        return self.root.winfo_screenheight()

    # ---------------------------------------------------------------- actions

    def send(self, message):
        try:
            reply = control.send(message, self.socket_path)
            self.connected = True
            return reply
        # OSError, not only ConnectionError: a stalled aicam times out instead,
        # and an exception here would end the refresh poll for good.
        except OSError:
            self.connected = False
            return None

    def launch(self, failed=None):
        """Start aicam held: the loopback with a card on it, and nothing more.

        So "AI Cam" is there to pick in the meeting from the moment the panel
        opens. The camera and the models wait for ENGAGE, and the picture for
        GO LIVE. `failed` is why the one before it is gone, for it to show.
        """
        here = os.path.dirname(os.path.realpath(__file__))
        # The venv has mediapipe; the interpreter running the panel may not.
        venv = os.path.join(here, ".venv", "bin", "python")
        cmd = [venv if os.path.exists(venv) else sys.executable,
               os.path.join(here, "aicam.py"), "--hold"]
        # Nothing else is passed: ~/.config/aicam/settings.json, which the
        # STARTUP DEFAULTS section edits, is what aicam reads for the rest.
        if self.socket_path:
            cmd += ["--socket", self.socket_path]
        # Appending, so ENGAGE can empty the file under a running aicam and
        # the boot log then reads this start's lines and no earlier one's.
        if failed:
            cmd.append(f"--failed={failed}")    # and its log is the evidence: kept
        else:
            open(LOG, "w").close()
        with open(LOG, "a") as log:
            self.proc = subprocess.Popen(cmd, stderr=log)
        self.failed = self.progress.fault = self.aborted = self.stopping = False
        self._show_boot(False)

    def toggle_run(self):
        """ENGAGE a waiting aicam, abort one that is loading, send a running
        one back to waiting, and start one if there is none.

        Never a kill: aicam has to close its ffmpeg cleanly or v4l2loopback is
        left wedged for the next run.
        """
        phase = self.phase
        if self.launching:
            return      # ENGAGE is on its way; there is nothing to abort yet
        if phase in ("standby", "live"):
            # Back to its card if it is held; one started by hand just stops.
            self.send({"disengage": True} if self.last.get("hold") else {"quit": True})
        elif phase == "loading" and self.last.get("pid"):
            # The main thread is inside a model load and reads no socket; a
            # signal is what reaches it. SIGUSR1 keeps a held loopback open.
            try:
                os.kill(self.last["pid"],
                        signal.SIGUSR1 if self.last.get("hold") else signal.SIGTERM)
            except OSError:
                return          # gone since the last poll; the next one says so
            self.aborted = True
            self.run_button.configure(text="◌ ABORTING", state="disabled")
        elif phase == "waiting":
            open(LOG, "w").close()
            if self.send({"engage": True}) is None:
                return          # it never heard: still ENGAGE, to press again
            self.launching = True
            self.failed = self.progress.fault = self.aborted = False
            self.progress.configure(value=0)
            self.stage.configure(text="opening the camera…", foreground=hud.MUTED)
            self._show_boot(True)
            self.run_button.configure(text="✕ ABORT START", state="normal", color=hud.AMBER)
            self.header.show("BOOTING", "starting aicam…")
        elif self.proc is None or self.proc.poll() is not None:
            self.launch()

    def toggle_live(self):
        self.send({"live": self.phase != "live"})

    def _there(self):
        """A held aicam that has answered and still exists, answering or not:
        it says nothing for the two seconds it takes to restart itself."""
        return self.pid is not None and os.path.exists(f"/proc/{self.pid}")

    def stop(self):
        """End aicam for good, loopback and all. Never with a kill: SIGTERM is
        one it closes its ffmpeg on, and what reaches it inside a model load
        or its own restart, where it reads no socket."""
        self.stopping = self.aborted = True     # aborted: an exit by SIGTERM is no fault
        # What the panel last saw is up to half a second old: an aicam that
        # has since closed its socket to restart gets the signal instead.
        if self.phase in ("waiting", "standby", "live") and \
                self.send({"quit": True}) is not None:
            return
        try:
            if self.last.get("pid") or self._there():
                os.kill(self.last.get("pid") or self.pid, signal.SIGTERM)
            elif self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()       # never got as far as answering
        except OSError:
            pass                            # it went by itself since the last poll
        # Caught before its handlers were up, aicam just dies, and its guard
        # would take that for a crash and keep the card out.
        control.stop_guard(self.output)

    def toggle_stream(self):
        if not self.stream.get():
            self.stop()
        elif self.phase is None and not self._there() and \
                (self.proc is None or self.proc.poll() is not None):
            self.launch()

    def close(self):
        """An aicam that only holds a card is there for this panel and goes
        with it. One that is running may be in a meeting, or may just have
        been forgotten with the camera on: that one is asked about."""
        if self._closing:
            return              # a second click on the cross, under the question
        self._closing = True
        try:
            if self.phase in ("loading", "standby", "live"):
                stop = messagebox.askyesnocancel(
                    "aicam", "Stop the camera too?", parent=self.root,
                    detail={"live": "You are live in the meeting.",
                            "loading": "aicam is starting."}.get(
                                self.phase, "The camera is on, and the meeting sees the card.")
                    + "\n\nYes closes AI Cam for the meeting as well. No leaves it "
                      "running without the panel; `aicamctl stop` ends it later.")
                if stop is None:
                    return          # cancelled: the panel stays
                if stop:
                    self.stop()
            else:
                self.stop()
            self.root.destroy()
        finally:
            self._closing = False

    def _show_boot(self, on):
        """The boot sequence takes the telemetry's place, and gives it back."""
        (self.boot if on else self.telemetry).grid()
        (self.telemetry if on else self.boot).grid_remove()

    def capture(self):
        """Save the frame the meeting sees; aicam writes it, the header flashes."""
        if self.send({"snapshot": True}) is not None:
            self.header.shutter()

    def toggle_record(self):
        """Start in the chosen mode, or stop; the label follows aicam's state."""
        self.send({"record": None if self.recording else self.record_mode.get()})

    def open_snapshot(self):
        if self.snapshot and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", self.snapshot])

    def _log_lines(self):
        # Text mode reads the fps counter's \r as a line end too.
        try:
            with open(LOG, errors="replace") as f:
                return [line.strip() for line in f if line.strip()]
        except OSError:
            return []

    def animate(self):
        """Move the header's band and pulse its dot, about 15 times a second.

        Only the header and the boot log animate; everything else is redrawn
        by refresh(). Nothing is drawn while the window is minimised, so the
        panel costs nothing during a meeting it is not shown in.
        """
        if self.root.state() not in ("iconic", "withdrawn"):
            t = time.monotonic()
            self.header.tick(t)
            if self.launching or self.phase == "loading":
                self.progress.tick(t)
        self.root.after(66, self.animate)

    def _aicam_lines(self):
        # torch.hub and timm chatter on stderr too; only aicam's own lines
        # say where it is.
        return [line for line in self._log_lines() if line.startswith("aicam:")]

    @staticmethod
    def _stage_reached(lines):
        lines = [line for line in lines if "startup defaults" not in line]
        return max((i + 1 for i, stage in enumerate(STAGES)
                    if any(stage in line for line in lines)), default=0)

    def mix(self, name):
        """Flip one ingredient of the rendered background that is running. From
        any other background, the mix starts as a bare noir wall with it."""
        self.send({"background": self.recipe.toggled(name).spec()})

    def trigger(self, name):
        self.send({"trigger": name})

    def clear(self):
        self.send({"clear": True})

    def on_slide(self, key):
        if self._suppress:
            return
        self.send({"set": {key: round(self.vars[key].get(), 3)}})

    def ask_file(self, title, kind, patterns, on_pick, initialdir=BACKGROUNDS):
        """Ask for a file with the desktop's own chooser; Tk's if there is none.

        Tk's dialog has no sidebar, no bookmarks, no thumbnails and no recent
        files, and on this desktop it is not the dialog every other application
        shows. zenity (GNOME) and kdialog (KDE) are the ones that put the real
        chooser on screen; both are a hard dependency of their desktop, so in
        practice the fallback is for a bare window manager.

        The chooser runs as a child process polled from the Tk loop instead of
        being waited on, so fps keeps ticking and Start/Stop keeps working while
        it is open.
        """
        chooser = shutil.which("zenity") or shutil.which("kdialog")
        if not chooser:
            path = filedialog.askopenfilename(
                title=title, initialdir=initialdir,
                filetypes=[(kind, " ".join(patterns)), ("All files", "*")])
            if path:
                on_pick(path)
            return

        if chooser.endswith("kdialog"):
            cmd = [chooser, "--title", title, "--getopenfilename",
                   initialdir, f"{' '.join(patterns)}|{kind}"]
        else:
            # The trailing separator is what makes zenity read this as a folder
            # to open in rather than a file to preselect.
            cmd = [chooser, "--file-selection", "--title", title,
                   "--filename", initialdir + os.sep,
                   f"--file-filter={kind} | {' '.join(patterns)}",
                   "--file-filter=All files | *"]

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

        def poll():
            if proc.poll() is None:
                self.root.after(120, poll)
                return
            path = proc.stdout.read().strip()   # empty if it was cancelled
            if path:
                on_pick(path)
        poll()

    def pick_overlay(self):
        # Overlay clips are not project files, so start where the user's are.
        self.ask_file("Overlay video", "Video", VIDEO,
                      initialdir=os.path.expanduser("~"),
                      on_pick=lambda path: self.send({
                          "overlay": path,
                          "overlay_mode": self.overlay_mode.get(),
                          "overlay_layer": self.overlay_layer.get()}))

    def pick_background(self):
        self.ask_file("Background image or video", "Image or video",
                      IMAGE_OR_VIDEO,
                      lambda path: self.send({"background": path}))

    def pick_bundled(self):
        """Whatever is in backgrounds/, one click away.

        A file dialog is the right tool for something elsewhere on disk. For the
        pictures that ship with aicam, or the ones you dropped in the folder
        once, it is three clicks too many.
        """
        menu = tk.Menu(self.root, tearoff=0)
        suffixes = tuple(pattern[1:] for pattern in IMAGE_OR_VIDEO)
        try:
            names = sorted((name for name in os.listdir(BACKGROUNDS)
                            if name.lower().endswith(suffixes)), key=str.lower)
        except OSError:
            names = []

        if names:
            for name in names:
                menu.add_command(
                    label=os.path.splitext(name)[0],
                    command=lambda n=name: self.send(
                        {"background": os.path.join(BACKGROUNDS, n)}))
        else:
            menu.add_command(label="backgrounds/ is empty", state="disabled")

        if shutil.which("xdg-open"):
            menu.add_separator()
            menu.add_command(label="Open the folder…", command=self.open_backgrounds)
        menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())

    def open_backgrounds(self):
        os.makedirs(BACKGROUNDS, exist_ok=True)
        subprocess.Popen(["xdg-open", BACKGROUNDS])

    def use_url(self):
        """A YouTube link pasted into the box; anything else a direct media URL."""
        text = self.url.get().strip()
        if not text:
            return
        if self.send({"background": control.spec_for_url(text)}) is not None:
            self.url.set("")

    def pick_recent(self):
        import history        # cheap: plain json, no torch

        menu = tk.Menu(self.root, tearoff=0)
        entries = history.load()
        if not entries:
            menu.add_command(label="nothing used yet", state="disabled")
        for entry in entries:
            menu.add_command(
                label=f"{entry['kind']:8} {history.label(entry['source'])}",
                command=lambda src=entry["source"]: self.send({"background": src}))
        menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())

    def pick_desktop(self, hold=False):
        """A menu of monitors and windows, posted where the mouse is.

        `hold` sends the choice to the floating panel instead of the background,
        so the same list serves "put it behind me" and "put it in my hand".
        """
        key = "window" if hold else "background"
        import desktop        # cheap: it keeps torch and cv2 out of the panel

        menu = tk.Menu(self.root, tearoff=0)
        try:
            monitors = desktop.list_monitors()
        except Exception as exc:
            menu.add_command(label=f"no screens: {exc}", state="disabled")
            monitors = []

        if monitors:
            menu.add_command(label="Whole desktop",
                             command=lambda: self.send({key: "desktop"}))
            for m in monitors:
                where = " (left)" if m is monitors[0] else \
                    " (right)" if m is monitors[-1] else ""
                menu.add_command(
                    label=f"{m.name}  {m.width}x{m.height}{where}",
                    command=lambda n=m.name: self.send({key: f"desktop:{n}"}))

        windows = desktop.list_windows()
        if windows:
            menu.add_separator()
            for w in sorted(windows, key=lambda w: w.title.lower())[:25]:
                title = w.title if len(w.title) <= 50 else w.title[:47] + "…"
                # Matched by title, so the grab survives the window being reopened.
                menu.add_command(
                    label=title,
                    command=lambda t=w.title: self.send(
                        {key: f"desktop:window:{t}"}))

        menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())

    # ---------------------------------------------------------------- polling

    def _in_box(self, box):
        """Whether the user is in `box`. focus_get() raises KeyError while any
        combobox list is open - Tk names the popdown, tkinter has no widget for
        it - and a list being open means a box is in use."""
        try:
            return self.root.focus_get() is box
        except KeyError:
            return True

    def refresh(self):
        # Scheduled first: an exception further down must not end the poll and
        # leave the panel stuck on whatever it last showed.
        self.root.after(500, self.refresh)
        reply = self.send({"query": "state"})
        self.last = state = reply.get("state", {}) if reply and reply.get("ok") else {}
        # An aicam that says nothing of a phase is one from before there were any.
        self.phase = phase = state.get("phase", "live") if reply and reply.get("ok") else None
        if state.get("hold"):
            self.pid, self.output = state.get("pid"), state.get("output") or self.output
        if phase in ("standby", "live"):
            self.stream.set(not self.stopping)
            # Do not fight the user: only adopt values while the slider is idle.
            self._suppress = True
            for key, var in self.vars.items():
                value = hud.num(state.get(key))
                if value is not None and not self.sliders[key].dragging \
                        and abs(var.get() - value) > 1e-6:
                    var.set(value)
            self._suppress = False

            # Same rule as the sliders: do not overwrite a box the user is in.
            self.run_button.configure(text="■ DISENGAGE", state="normal", color=hud.RED)
            self.live_button.configure(
                text="◼ OFF AIR" if phase == "live" else "● GO LIVE",
                color=hud.AMBER if phase == "live" else hud.RED)
            self.live_button.grid()
            self.capture_button.configure(state="normal")
            self.record_button.configure(state="normal")
            self.launching = self.failed = False
            self._show_boot(False)
            self.preview.set(bool(state.get("preview")))
            self.muted.set(bool(state.get("muted")))
            self.mirror.set(bool(state.get("mirror")))
            self.gestures.set(bool(state.get("gestures")))
            self.auto_frame.set(bool(state.get("auto_frame")))
            self.settle.set(bool(state.get("settle", True)))
            self.weather = state.get("weather")
            for name, tile in self.weather_tiles.items():
                tile.configure(color=hud.AMBER if name == self.weather else hud.CYAN)
            if not self._in_box(self.layer_box):
                self.overlay_layer.set(state.get("overlay_layer", "front"))
            self.draw.set(bool(state.get("draw")))
            if not self._in_box(self.ink_box):
                self.ink.set(state.get("ink", "yellow"))
            if not self._in_box(self.tool_box):
                self.tool.set(state.get("tool", "pen"))
            background = state.get("background")
            self.recipe, lit = scenery.Recipe(), set()
            if scenery.is_spec(background):
                try:
                    self.recipe = r = scenery.parse(background)
                    lit = {r.wall, r.material or scenery.look(r)[0]["material"], *r.sky,
                           *(name for name, _ in r.cast)}
                except ValueError:
                    pass        # a recipe from a scenery.json this panel has not got
            for name, chip in self.chips.items():
                chip.configure(color=hud.AMBER if name in lit else hud.CYAN)
            self.background_label.configure(
                text=background if background and background.startswith("desktop")
                else os.path.basename(background) if background else "none")

            fps = hud.num(state.get("fps"))
            if fps is not None:
                self.fps_history.append(fps)
            self.header.show("STANDBY" if phase == "standby" else
                             "MUTED" if state.get("muted") else
                             "REC" if state.get("recording") else "LIVE", self._info(state))
            self.telemetry.show(state, self.fps_history)
            self.events.show(state.get("events"))
            scenes = state.get("scenes")
            for name in scenes if isinstance(scenes, list) else ():
                if name in self.tiles:
                    self.tiles[name].flash()
            recording = state.get("recording")
            if recording != self.recording:
                self.recording = recording
                self.record_button.configure(
                    text=f"■ STOP {recording.upper()}" if recording else "● RECORD")
            # One link, to whichever file aicam wrote last: a snapshot or a recording.
            for key, icon in (("last_snapshot", "▣"), ("last_recording", "●")):
                path = state.get(key)
                if isinstance(path, str) and path != self.last_files.get(key):
                    self.last_files[key] = self.snapshot = path
                    self.snapshot_link.configure(text=f"{icon} {os.path.basename(path)}  ↗")
                    self.snapshot_link.grid()
        else:
            self.live_button.grid_remove()
            self.capture_button.configure(state="disabled")
            self.record_button.configure(state="disabled")
            self.preview.set(bool(state.get("preview")))    # of the card, while waiting
            alive = self.proc is not None and self.proc.poll() is None
            # Only the moment between ENGAGE and aicam saying it is loading. A
            # start that fails at once is next heard of waiting again, failed,
            # but only after the silence of its restart, which ends this.
            self.launching = self.launching and phase == "waiting"
            # A held aicam restarts itself after DISENGAGE, an abort or a
            # failed start, and says nothing for the two seconds that takes.
            restarting = self._there()
            self.stream.set(not self.stopping and (phase is not None or alive or restarting))
            if phase == "loading" or self.launching:
                self.failed = self.progress.fault = False
                if phase == "loading":
                    self._show_boot(True)
                    if not self.aborted:
                        self.run_button.configure(text="✕ ABORT START", state="normal",
                                                  color=hud.AMBER)
                lines = self._aicam_lines()
                self.progress.configure(value=self._stage_reached(lines))
                if lines:
                    self.stage.configure(text=lines[-1].removeprefix("aicam: "),
                                         foreground=hud.MUTED)
                self.header.show("BOOTING", "starting aicam…")
            elif phase == "waiting":
                # Held: the card is out and nothing else runs. A start that
                # failed ends here too, with aicam saying why.
                failed = state.get("failed")
                self.failed = self.progress.fault = bool(failed)
                self.aborted = False
                if failed:
                    self.stage.configure(text=f"failed: {failed}", foreground=hud.RED)
                self._show_boot(bool(failed))
                self.run_button.configure(text="▶ ENGAGE", state="normal", color=hud.CYAN)
                if failed:
                    self.header.show("FAILED", "aicam did not start - see below")
                else:
                    self.header.show("WAITING", f"card on {state.get('output') or 'the loopback'}"
                                                " · ENGAGE to start the camera")
                self.telemetry.show(None, ())
            elif alive or restarting or phase == "stopping":
                # Started and not answering yet: Python and torch are loading,
                # at the panel's start and again after every DISENGAGE.
                self.run_button.configure(
                    text="◌ STOPPING" if self.stopping else "◌ STARTING", state="disabled")
                self.header.show("BOOTING", "closing the loopback…" if self.stopping
                                 else "putting the card out…")
            elif self.pid is not None and not self.stopping and control.guard_pid(self.output):
                # A held aicam that answered is gone, nobody asked it to go,
                # and its guard is keeping the card out: it died. Put a new
                # one behind the guard at once, so there is something to
                # ENGAGE again, and have it say what happened.
                code = self.proc.returncode if self.proc is not None else None
                self.pid = None
                self.launch(failed="aicam died" + (f" (exit {code})" if code else "")
                            + f"; the card stayed out. Its last words are in {LOG}")
            else:
                self.pid, self.stopping = None, False
                if self.proc is not None:
                    if self.proc.returncode == 0 or self.aborted:
                        self.aborted = False
                        self._show_boot(False)
                    else:
                        # Its last words say why: no CUDA, wedged loopback, out of
                        # memory. Some reasons take more than one line.
                        # It may have died between two polls; the log still
                        # says how far it got, and so which stage failed.
                        self.failed = self.progress.fault = True
                        self.progress.configure(
                            value=self._stage_reached(self._aicam_lines()))
                        self.stage.configure(
                            text="failed: " + "\n".join(self._log_lines()[-3:]),
                            foreground=hud.RED)
                        self._show_boot(True)
                    self.proc = None
                # Not ENGAGE: with no aicam there is no card out either, and
                # this brings that back first.
                self.run_button.configure(text="▶ START", state="normal", color=hud.CYAN)
                if self.failed:
                    self.header.show("FAILED", "aicam did not start - see below")
                else:
                    self.header.show("OFFLINE", "no aicam running")
                self.telemetry.show(None, ())

    @staticmethod
    def _info(state):
        """`resnet50 · 1920x1080 → /dev/video10 · up 00:12:31`, dashes for gaps."""
        def text(key):
            value = state.get(key)
            return str(value) if value else "—"
        uptime = hud.num(state.get("uptime"))
        if uptime is None and not any(state.get(k) for k in ("variant", "camera", "output")):
            return "—"           # an aicam from before these fields
        up = hud.clock(uptime) if uptime is not None else "—"
        return f"{text('variant')} · {text('camera')} → {text('output')} · up {up}"


def main():
    import argparse
    p = argparse.ArgumentParser(description="control panel for aicam")
    p.add_argument("--socket", default=None)
    a = p.parse_args()

    # className sets WM_CLASS to ("aicam", "Aicam"); without it Tk says "Tk"
    # and the window matches no desktop entry, so it gets no icon in the dock.
    root = tk.Tk(className="aicam")
    panel = Panel(root, a.socket)
    # Here and not in Panel: the tests build panels, and must not open the loopback.
    if not panel.connected:
        panel.launch()
    root.protocol("WM_DELETE_WINDOW", panel.close)
    root.mainloop()


if __name__ == "__main__":
    main()
