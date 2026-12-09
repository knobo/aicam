"""What the camera shows while aicam is still loading its models.

The loopback device is opened first and fed from here, so "AI Cam" turns up in
Teams and Meet at once instead of ten seconds later - and the meeting sees a
calm card saying the camera is on its way, not a black rectangle or nothing.

Drawn with numpy and OpenCV on the CPU, from its own thread, at a low rate:
the models are loading on the GPU meanwhile, and this must not slow them down.
The card is drawn once; each frame only redraws the stage line and the bar.

Held (aicam --hold) the card is quiet: the name and nothing about starting.
The meeting is then looking at it for as long as it takes to press GO LIVE,
and has no business knowing which model is loading. It gets something worth
looking at instead: the name is there at once, and an emblem - a wireframe
icosahedron turning inside two rings - fades in over it. Lines and a blur, on
the CPU like the rest, because while it shows nothing may be on the GPU yet.

The name turns too, about its upright axis. Some meeting programs mirror the
picture and some do not, and there is no telling which from here; turning, it
reads the right way round half the time for everyone.
"""

import functools
import threading
import time

import cv2
import numpy as np

BG = (14, 18, 24)               # RGB, like the panel's dark HUD
ACCENT = (64, 200, 230)
SOFT = (150, 160, 172)
RATE = 10                       # frames a second; nobody needs more of a card
TURNING = 20                    # but something that turns needs more to turn smoothly
FADE = 1.5                      # seconds the emblem takes to appear
SPIN = 0.9                      # radians a second the name turns: once round in 7 s


def _text(img, text, centre_y, scale, colour, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (img.shape[1] - w) // 2
    cv2.putText(img, text, (x, centre_y + h // 2), font, scale, colour,
                thickness, cv2.LINE_AA)


def card(width, height, quiet=False):
    """The still part: a dark field, a vignette, the name and 'starting'."""
    y, x = np.ogrid[:height, :width]
    r = np.hypot((x - width / 2) / width, (y - height / 2) / height)
    shade = np.clip(1.25 - r * 1.1, 0.55, 1.0)[..., None]
    img = (np.array(BG, np.float32) * shade).astype(np.uint8)
    unit = height / 1080
    if not quiet:       # quiet, the name is the caption advert() turns
        _text(img, "AI CAM", int(height * 0.42), 3.2 * unit, ACCENT, max(1, int(7 * unit)))
        _text(img, "camera starting...", int(height * 0.53), 1.3 * unit, SOFT,
              max(1, int(2 * unit)))
    return img


def frame(base, stage, t):
    """The card with this moment's stage line and a bar sweeping under it."""
    img = base.copy()
    height, width = img.shape[:2]
    unit = height / 1080
    if stage:
        _text(img, stage, int(height * 0.60), 0.9 * unit, SOFT, max(1, int(2 * unit)))
    # A sweep, not a percentage: how long CUDA and the hub take is not ours to say.
    bar_w, bar_y = int(width * 0.24), int(height * 0.66)
    left = (width - bar_w) // 2
    thick = max(2, int(4 * unit))
    cv2.rectangle(img, (left, bar_y), (left + bar_w, bar_y + thick),
                  tuple(c // 3 for c in ACCENT), -1)
    span = bar_w // 4
    pos = int((0.5 - 0.5 * np.cos(t * 2.2)) * (bar_w - span))
    cv2.rectangle(img, (left + pos, bar_y), (left + pos + span, bar_y + thick), ACCENT, -1)
    return img


def _turn(points, yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    around_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    around_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return points @ (around_x @ around_y).T


def _icosahedron():
    phi = (1 + 5 ** 0.5) / 2
    v = np.array([p for a in (-1, 1) for b in (-phi, phi)
                  for p in ((0, a, b), (a, b, 0), (b, 0, a))], float)
    v /= np.linalg.norm(v[0])
    # Its edges are the pairs at the shortest distance there is.
    gaps = np.linalg.norm(v[:, None] - v[None], axis=2)
    return v, [(i, j) for i in range(12) for j in range(i + 1, 12)
               if gaps[i, j] < gaps[gaps > 0].min() * 1.01]


SOLID, EDGES = _icosahedron()
_CIRCLE = np.linspace(0, 2 * np.pi, 97)
RING = np.stack([np.cos(_CIRCLE), np.zeros(97), np.sin(_CIRCLE)], axis=1)


def emblem(size, t):
    """A size x size RGB picture on black, to be added to the card: the solid,
    two rings going the other ways round it, and the glow of all three."""
    layer = np.zeros((size, size, 3), np.uint8)
    thick = max(1, size // 300)

    def draw(points, pairs, colour, far=0.3):
        # Seen from a little way off, so the near side is larger: that, and
        # the far side being dimmer, is all that makes lines read as a solid.
        z = points[:, 2]
        flat = (points[:, :2] * (5 / (5 + z))[:, None] * size * 0.2 + size / 2)
        for i, j in sorted(pairs, key=lambda p: -(z[p[0]] + z[p[1]])):      # far first
            shade = far + (1 - far) * min(max(0.5 - (z[i] + z[j]) / 6.4, 0), 1)
            cv2.line(layer, tuple(map(int, flat[i])), tuple(map(int, flat[j])),
                     tuple(int(c * shade) for c in colour), thick, cv2.LINE_AA)
        return flat, z

    # A ring turned about its own axis is the same ring: each is tipped
    # first and then swung round, so it sweeps like a gyroscope's.
    along = [(i, i + 1) for i in range(96)]
    draw(_turn(_turn(RING * 1.6, 0, 1.0), t * 0.31, 0), along, SOFT, 0.12)
    draw(_turn(_turn(RING * 1.3, 0, -0.65), -t * 0.47, 0.25), along, ACCENT, 0.15)
    flat, z = draw(_turn(SOLID, t * 0.45, 0.42 + 0.2 * np.sin(t * 0.17)), EDGES, ACCENT)
    for (x, y), depth in zip(flat, z):
        if depth < 0.2:         # the corners facing us catch the light
            cv2.circle(layer, (int(x), int(y)), thick * 2, (225, 248, 255), -1, cv2.LINE_AA)
    # The glow: the same picture small and blurred, laid back over itself.
    small = cv2.GaussianBlur(cv2.resize(layer, (size // 4, size // 4)), (0, 0), size / 150)
    return cv2.addWeighted(layer, 1, cv2.resize(small, (size, size)), 1.5, 0)


@functools.lru_cache(maxsize=2)
def _caption(height):
    """The name on black, drawn once for a card this tall."""
    unit = height / 1080
    scale, thick = 1.9 * unit, max(1, int(4 * unit))
    (w, h), _ = cv2.getTextSize("AI CAM", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    strip = np.zeros((h * 2, w + h, 3), np.uint8)
    _text(strip, "AI CAM", h, scale, ACCENT, thick)
    return strip


def advert(base, t, strength=1.0):
    """The quiet card as it is at time `t`: the emblem turning on it, at
    `strength`, and the name turning under it."""
    img = base.copy()
    height, width = img.shape[:2]
    # Seen edge on it is nothing, and past that it is its own mirror image.
    strip, facing = _caption(height), np.cos(t * SPIN)
    wide = min(int(strip.shape[1] * abs(facing)), width)
    if wide >= 2:
        name = cv2.resize(strip, (wide, strip.shape[0]), interpolation=cv2.INTER_AREA)
        if facing < 0:
            name = name[:, ::-1]
        y, x = int(height * 0.89) - strip.shape[0] // 2, (width - wide) // 2
        spot = img[y:y + strip.shape[0], x:x + wide]
        spot[:] = cv2.add(spot, name)
    size = int(min(height * 0.8, width * 0.9)) // 4 * 4     # upright cards too
    top, left = int(height * 0.44) - size // 2, (width - size) // 2
    glow = emblem(size, t)
    if strength < 1:
        glow = (glow * strength).astype(np.uint8)
    img[top:top + size, left:left + size] = cv2.add(img[top:top + size, left:left + size], glow)
    return img


class BootScreen:
    """Feed `sink` (an ffmpeg taking rgb24 on stdin) until stop().

    Quiet, it shows the advert instead of the stages. `fade` lets the emblem
    come in gently; not after a restart, when it was already there.
    """

    def __init__(self, sink, width, height, rate=None, quiet=False, fade=True):
        self.sink, self.quiet, self.fade = sink, quiet, fade
        self.rate = rate or (TURNING if quiet else RATE)
        self.base = card(width, height, quiet)
        self.stage = ""
        self.also = None        # a preview, shown each frame as it goes out
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="bootscreen", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def say(self, stage):
        self.stage = stage

    def stop(self):
        """Stop writing, and return once the last frame is out: from here on
        the pipeline writes to the sink, and two writers would interleave."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def _run(self):
        start = time.monotonic()
        while not self._stop.is_set():
            t = time.monotonic() - start
            # The wall clock, so the turning carries on where it was across a
            # restart and into the main loop, which draws it the same way.
            img = advert(self.base, time.time(), min(t / FADE, 1) if self.fade else 1) \
                if self.quiet else frame(self.base, self.stage, t)
            data, also = img.tobytes(), self.also
            try:
                self.sink.stdin.write(data)
                self.sink.stdin.flush()
            except (OSError, ValueError):
                return          # ffmpeg is gone; main() will find out and say so
            if also is not None:
                also.show(data)
            self._stop.wait(1 / self.rate)
