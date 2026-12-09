# aicam

A virtual webcam for Linux with depth-aware background effects and reactions,
running on your GPU. Teams, Meet, Zoom and anything else that speaks V4L2 sees
it as an ordinary camera.

macOS and Windows composite their reactions as a flat layer over the video.
aicam estimates a depth map, so **fireworks go off behind you and are occluded
by your shoulder** while confetti falls in front. Same reason a book you hold up
stays sharp when the background is blurred: it is nearer than the focus plane,
and the pipeline knows that.

Your webcam goes in, a second camera device comes out, and everything in
between is a depth map:

```mermaid
flowchart LR
    cam["/dev/video0<br/>your webcam · 1080p MJPG"]

    subgraph gpu ["every frame, on the GPU"]
        direction TB
        matte["matting<br/>RobustVideoMatting"]
        depth["depth<br/>MiDaS"]
        look["depth-graded bokeh<br/>studio light · parallax"]
        comp["composite by z"]
        matte --> look
        depth --> look
        look --> comp

        stuff["particles · ink · overlays<br/>each with a z"]
        stuff --> comp
    end

    hands["hand tracking<br/>MediaPipe, CPU, off-thread"]
    cam --> matte
    cam --> depth
    hands -.-> stuff
    comp --> out["/dev/video10<br/>AI Cam · v4l2loopback"]
    out --> apps["Teams · Meet · Zoom"]
```

What it does, in one list:

- **Reactions that respect depth** - confetti in front of you, fireworks behind
  your shoulder
- **Cinematic mode** - depth-graded bokeh and studio lighting, not a flat blur
- **Background replacement** that still lets through whatever you hold up
- **Your screen, a window, a video or a YouTube link** as the background
- **Rendered 3D shapes** as the background: polished gold and lacquer, solid or
  hollow frames, among them the hat and the spectre, the aperiodic monotiles,
  drifting around and moving out of your way when you move - and in season,
  presents, gingerbread men, a nisse and a reindeer in the snow, or eggs and
  chicks at Easter
- **Weather** over any background: snow, rain, autumn leaves, cherry petals or
  fireflies, behind you and in front - and snow that settles on your head and
  shoulders while you sit still. Or a sky with nothing in it: an evening of
  snow, stars, northern lights
- **Mix your own**: any wall with any figures and any sky - the Christmas
  figures under the stars, Easter in the snow, gold polyhedra under the northern
  lights - from chips in the panel or one string, with sliders for how many
  figures there are and how big, and a file for walls and casts of your own
- **Draw in the air** with your finger, and the ink keeps the depth you drew it at
- **Hand gestures** to fire any of it, plus a Tk panel and a CLI for when they misfire
- **Auto-framing** and a virtual camera move, from one still camera

## Requirements

- Linux with `v4l2loopback`, 0.15.4 or newer. Ubuntu 24.04 ships 0.12.7 in
  `linux-modules-$(uname -r)`, which wedges; see Troubleshooting.
- An NVIDIA GPU with CUDA. Measured on an RTX 4070 SUPER; anything from a 2060 up
  should hold 30 fps.
- `ffmpeg` (also provides `ffplay`, used for the preview)
- Python 3.10+

## Install

```sh
git clone https://github.com/knobo/aicam.git && cd aicam
python3 -m venv --system-site-packages .venv
.venv/bin/pip install torch opencv-python-headless numpy timm

# Gestures. --no-deps keeps mediapipe from replacing opencv-python-headless
# with opencv-contrib-python, which would shadow the build everything else uses.
.venv/bin/pip install --no-deps mediapipe
.venv/bin/pip install absl-py flatbuffers protobuf attrs sounddevice matplotlib

./setup-models.sh          # hand landmarker; the other models self-download
```

Then the loopback device, once (survives reboot):

```sh
sudo tee /etc/modprobe.d/v4l2loopback.conf >/dev/null <<'CONF'
options v4l2loopback devices=1 video_nr=10 card_label="AI Cam" exclusive_caps=1
CONF
echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf >/dev/null
sudo modprobe v4l2loopback
```

`exclusive_caps=1` is required. Without it the device advertises itself as both
input and output at once, and Chrome refuses to list it.

### Desktop entry

```sh
./install.sh               # menu entry + icon, launchers in ~/.local/bin
./install.sh --service     # ...and a systemd --user unit, off by default
./install.sh --uninstall
```

**aicam** then shows up in the application menu and opens the control panel,
with a Start button for the pipeline itself. Nothing is copied: the venv, the
weights and the backgrounds stay in the checkout and everything installed points
back at it, so `git pull` is the whole upgrade. `aicam`, `aicam-gui` and
`aicamctl` become symlinks in `~/.local/bin`, which is why the scripts resolve
their own path with `readlink` before looking for their siblings.

The panel sets its Tk `className`, so the window reports `WM_CLASS = "aicam"`
and the shell can pair it with the desktop entry; without that Tk calls itself
`Tk` and the window gets a generic icon. The ffplay preview is started with
`SDL_VIDEO_X11_WMCLASS=aicam` for the same reason; otherwise the window switcher
calls it "ffplay".

## Use

```sh
./aicam                                   # uniform background blur
./aicam --mode cinematic                  # depth-graded bokeh + studio light
./aicam --mode cinematic --preview        # with an ffplay window
./aicam --background backgrounds/studio.jpg
```

Then pick **AI Cam** as your camera. The real camera must be free when aicam
starts; Chrome does not release `/dev/video0` until every tab that used it is
closed.

`--input` does not have to be a camera:

```sh
./aicam --input clip.mp4                  # a clip, looped
./aicam --input person.png                # a still, held
```

A file is how you get a demo that renders the same frames twice, and how you
test a change against footage rather than against whatever the room looks like
today. Clips loop at the end; a still is served frame after frame, because
OpenCV hands an image over exactly once and cannot seek back to it. The output
takes the file's own size, so a square picture gives you a square camera.

### The panel

<img src="docs/panel.png" alt="The aicam panel: a dark HUD with a live indicator, an fps gauge, GPU and frame-budget telemetry, reaction tiles and segmented sliders" width="438" align="right">

`./aicam-gui`, or **aicam** from the application menu, opens a HUD that says at
a glance whether the camera is live, and how the pipeline is doing:

- **CAM LIVE / CARD OUT / CAM MUTED / BOOTING / OFFLINE / FAULT** in the header, with the
  model, the camera size, the loopback device and the uptime under it
- fps against 30, and its last 25 seconds
- the GPU's load, temperature and VRAM, with aicam's own share marked
- the **frame budget**: one bar of where each frame's milliseconds go, matting,
  depth, look and so on, against the 33 ms a frame has. Waiting for the camera
  is hatched, because that is the camera's time, not ours
- a boot sequence while aicam loads, and the reason in red when it does not start
- the last few things that happened: gestures, reactions, background changes
- **CAPTURE**, which saves the frame the meeting sees to `~/Pictures`

Every control is a Tab away and works with Space, Return and the arrow keys. The
animation costs about 1.5% of one core.

The ☀/☾ at the right of the header switches between the dark HUD and a light
one; hold it, right-click it or press Shift+Return on it for the colour themes:
ice, phosphor, nostromo, synthwave and arctic. It starts as GNOME's colour
scheme says and remembers your pick in `~/.config/aicam/panel.json`.

The screenshot is the panel against a stand-in for aicam, so the numbers are
made up.

<br clear="right">

![The panel in each colour theme, dark above and light below](docs/themes.png)

The panel opens as tall as it needs, or as tall as the monitor it lands on,
whichever is less - and scrolls when it is the latter. On a multi-head X11
session that means the monitor it is actually on, not the two of them added
together, which is what Tk will tell you if you ask it. The wheel scrolls from
anywhere on the panel, dropdowns included: ttk would otherwise let a scroll past
the Tool list quietly change your tool.

### Startup defaults

What aicam starts with lives in `~/.config/aicam/settings.json`, and the
panel's **STARTUP DEFAULTS** section edits it: preview, mirror, gestures,
auto-frame and the face guard, the mode, and a background to start with.
**USE WHAT IS RUNNING NOW** copies a running aicam into it, the sliders, ink
and tool included, so you can tune the look in a call and keep it. **RESET**
empties the file.

The keys are the flags' own names with underscores, so the file is easy to
write by hand too:

```json
{"mirror": true, "mode": "cinematic", "aperture": 55.0, "background": "shapes:dusk"}
```

The file only sets defaults: a flag on the command line still wins, which is
why every switch also has a `--no-` form (`--no-preview`, `--no-mirror`).
`--no-settings` ignores the file altogether. Keys aicam does not know and
values of the wrong type are skipped rather than refused. A saved background
that has gone away since, a deleted file or a closed window, starts the camera
without one; the same background typed on the command line is an error.

### Starting

**AI Cam** is there for the meeting at once. The camera and the loopback
device are opened before any model loads, and until the pipeline is ready the
meeting sees a dark card that says *camera starting…* and which step it is on,
instead of no camera at all for ten seconds. The card is drawn on the CPU at 10
fps, about 0.6 ms a frame, so it does not hold up the models loading on the
GPU. ABORT or Ctrl-C while it shows closes the loopback properly.

### From the panel: a card first, then a preview, then live

The panel starts aicam with `--hold`, and that goes further. Three steps, and
the meeting sees only a quiet **AI CAM** card until the last of them. The name
is there at once; a second and a half later an emblem has faded in above it, a
wireframe icosahedron turning inside two rings. It is drawn with lines on the
CPU, 4 ms a frame at 1080p, so it costs the GPU nothing while you wait. The
name turns as well, once round in seven seconds: whether the meeting shows the
picture mirrored or not, it reads the right way round half the time:

| | the meeting sees | you see | button |
|---|---|---|---|
| the panel opens | the card | CARD OUT | **▶ ENGAGE** |
| ENGAGE | the card | the boot log, then a preview window | **✕ ABORT START** |
| loaded | the card | the finished picture, in the preview | **● GO LIVE** |
| GO LIVE | you | CAM LIVE | **◼ OFF AIR**, **■ DISENGAGE** |

**PREVIEW** works from the first row on: while the card is all there is, the
window shows the card, exactly as the meeting gets it, and the picture takes
its place there when it is ready. Switched on by you, rather than opened by
ENGAGE, it comes back with the card after DISENGAGE too.

So you can pick **AI Cam** in Teams the moment the panel is open, join, and
look at yourself before anyone else does. Until ENGAGE there is no camera
open, no lamp lit and nothing on the GPU. **OFF AIR** puts the card back in the
middle of a meeting; **DISENGAGE** goes back to the first row, and frees the
GPU, without the loopback closing — the meeting keeps its camera throughout. A
start that fails, because another program has the camera for one, ends on the
first row too, with the reason in the panel.

**If aicam dies, the card stays.** The loopback is held by a small process of
its own, `guard.py`, which only passes aicam's frames on. When aicam is gone —
a crash in a native library, the OOM killer, `kill -9` — the guard draws the
card itself, so the meeting never falls back to your default camera and the
room behind you. The panel puts a new aicam behind the guard at once and says
what happened; ENGAGE and GO LIVE bring the picture back. Only a stop that was
asked for (`aicamctl stop`, the VIRTUAL CAMERA switch, closing the panel)
lets go of the loopback, and `aicamctl stop` also releases a guard whose
aicam is gone. Not covered: an aicam that hangs without dying leaves its last
frame up, and if ffmpeg itself dies the loopback goes with it.

Closing the panel stops an aicam that only holds a card. With one that is
running, it asks: stop it too, or leave it in the meeting without the panel.
**VIRTUAL CAMERA**, under the buttons, turns AI Cam itself off and on while the
panel stays open: off, the loopback is closed and nothing of aicam runs.

`./aicam` from a terminal is as before: no waiting, and live as soon as it has
loaded. `./aicam --hold` behaves like the panel's, driven with
`aicamctl engage`, `live`, `live off` and `disengage`.

The loopback is opened before the camera here, so it gets the size asked for
(`--width`, `--height`), not the size the camera turns out to give. A camera
of another size is scaled to fit, and one of another shape is stretched.

### Cinematic mode

Defocus increases gradually with distance instead of switching at the silhouette,
and a virtual key and rim light are applied to the subject.

| flag | |
|---|---|
| `--aperture 45` | how shallow the focus is. 30 is discreet, 60 is obvious. |
| `--light 0.25` | key light. Shapes the subject rather than just brightening it. |
| `--rim 0.4` | rim light on the silhouette; what separates you from the background. |
| `--highlights 0` | bloom point lights into bokeh discs. See below. |
| `--keep-near 0.35` | with `--background`: how much in front of you survives replacement. |

`--highlights` is off by default because it is built for *point* lights — lamps,
fairy lights, candles. A large bright area such as a window or an open door has
too much area: it floods and turns white. Try `--highlights 0.8` in the evening.

### Background replacement that lets through what you hold up

```sh
./aicam --mode cinematic --background backgrounds/studio.jpg
```

`--background` also takes a video file, which then loops behind you:

```sh
./aicam --mode cinematic --background clips/beach.mp4
```

Image or video is settled by trying to decode the file, not by its extension.
Either one is cropped to cover the frame rather than stretched.

`backgrounds/` ships with five: `studio` and `studio-warm` (softbox vignettes,
cool and warm), `dusk`, `bokeh-night` and `paper` for anyone the dark ones turn
into a silhouette. They are rendered by `./make-backgrounds.py` rather than
photographed - nothing to license, ~50 kB each, and a background whose job is to
sit still behind a face is better off not being a photograph of an office. Edit
that script and re-run it to change the set.

In the panel, **Bundled…** drops down whatever is in `backgrounds/` — what ships
with aicam plus anything you have put there since — so the usual case is one
click and no dialog at all. Its last entry opens the folder in your file
manager, which is where you add more.

**Image/video…** is for everything else, and it posts the desktop's own file
chooser: `zenity` under GNOME, `kdialog` under KDE. Tk's dialog has no
bookmarks, no thumbnails and no recent files, so it is only the fallback for a
desktop that ships neither. The chooser is a child process polled from the Tk
loop rather than waited on, so fps keeps ticking and Start/Stop keeps working
while it is open.

### A stream as the background

`--background` also takes a URL, because the decoder underneath speaks HTTP:

```sh
./aicam --background "$(yt-dlp -g -f 'bv[vcodec^=avc1][height<=720]' "$URL" | tail -1)"
```

Measured against a YouTube stream: 447 frames pulled straight into the pipeline
at 1080p. Two things decide whether this works:

- **Ask for H.264.** `bv[vcodec^=avc1]` is not decoration. Left to itself yt-dlp
  picks AV1, which this ffmpeg build cannot decode - you get a black background
  and megabytes of `Missing Sequence Header` on stderr.
- **The link expires**, six hours in the measured case. A background that loops
  reopens the stream, and after expiry that fails. For anything that should run
  quietly behind you all day, download the clip once and point at the file.

Ubuntu's `yt-dlp` is pinned at 2024.04.09 and no longer works against YouTube.
`pipx install yt-dlp` puts a current one in `~/.local/bin`, which comes first in
PATH.

The panel takes the same links in the box under **Stream a URL as the
background**: a YouTube page URL goes through yt-dlp, anything else is handed to
the decoder as-is.

For live viewing, capturing the screen it plays on is usually the better trade:
no extraction, no expiry, and you keep play, pause and seek.

### Seasonal 3D backgrounds

```sh
./aicam --background shapes:christmas     # presents, nisse, reindeer, sleigh, in the snow
./aicam --background shapes:easter        # painted eggs, chicks, a hare, daffodils, an orange
./aicam --background shapes:season       # whichever it is today, gold shapes in between
```

The same floating and dodging as the other 3D shapes, but the figures are
ornaments: Christmas has presents in seven wrappings with ribbons and bows,
gingerbread men with icing, a nisse, a red-nosed reindeer, a sleigh with a
sack, a tree, baubles and a star, and it snows - flakes behind the figures and
a few, bigger and softer, in front of them. Easter has eggs painted in bands and
dots, chicks in their shells, a hare, daffodils and the obligatory orange.

Figures that would look wrong upside down - the nisse, the tree, the reindeer,
the hare - stand up: a knock turns them about the vertical and they rock a
little, while presents, cookies and eggs tumble like the polyhedra.

`shapes:season` is Christmas from the first Sunday of Advent to Epiphany
(6 January), and Easter from two weeks before Easter Sunday to Easter Monday.
Make it the startup background and the camera dresses for the season by itself.

Each figure is a few dozen convex blocks and ellipsoids, each in its own
material, traced like the other shapes. Christmas costs about 9 ms a frame at
1080p, snow included, against 7 for the gold shapes.

### Weather, and a sky with nothing in it

```sh
./aicam --weather snow                     # over your own room
./aicam --weather rain --background backgrounds/dusk.jpg
./aicam --background shapes:snow          # the Christmas evening, without the figures
./aicam --background shapes:stars         # a night sky that twinkles
./aicam --background shapes:aurora --weather snow

./aicamctl weather petals                 # snow, rain, leaves, petals, fireflies, off
./aicamctl settle off                     # snow falls, but no longer lies on you
./aicamctl set weather_amount=1.6         # 0 to 2: how much falls
./aicamctl set aurora=0.5                 # 0 to 2: how strong the northern lights are
./aicamctl set shooting_stars=2           # 0 to 6 a minute, on average
./aicamctl shooting_star                  # one, now, across shapes:stars or shapes:aurora
```

`--weather` is a layer of its own, not a background: the far half of it goes
into whatever is behind you - the room, an image, a video, your screen, the 3D
shapes - and the near half over the finished frame, so you sit in the middle of
it. It is the snow of the Christmas background with other numbers: rain is many
and fast and drawn out into streaks, leaves and petals are few, coloured and
fluttering (soft dots of colour, not leaf shapes), and fireflies do not fall
but wander and pulse. About 2 ms a frame at 1080p, whichever it is.

With `--weather snow` the snow also **settles on you**: sit still and after a
few seconds a line of it shows along the top of your head and shoulders, and
keeps getting deeper. Move, and it is gone where you moved - nod and your head
is clear while your shoulders keep theirs. It follows your outline, so it lies
on what faces up and is seen against the background, not in your lap.
`--no-settle`, `aicamctl settle off`, or the switch in the panel's WEATHER
section turns it off; it is on by default and does nothing unless it snows.

`shapes:snow`, `shapes:stars` and `shapes:aurora` are backgrounds like the 3D
shapes, with the same wall and drifting glows, but nothing floats in them.
`shapes:snow` is `shapes:christmas` with only the snow. The stars twinkle each
at their own pace; the aurora is three green curtains that fade into violet
and waver. They snow behind you only - add `--weather` for the half in front.

**How much** is two sliders, HOW MUCH FALLS under WEATHER and AURORA STRENGTH
under MIX A BACKGROUND, and `--weather-amount` and `--aurora` at startup, each from 0 to 2 with 1 as
designed. The first is how many flakes, drops or fireflies there are, for the
weather and for the snow that `shapes:snow` and `shapes:christmas` bring
themselves; twice the snow also settles on you twice as fast. The second is the
aurora's brightness.

The night skies have a **shooting star** now and then, high up, thin and
faint, gone in 0.7 s. How often is a slider under MIX, `--shooting-stars` at
startup: so many a minute on average, 0.6 as it comes - one every 50 to 150
seconds - up to 6, and 0 for never. Dragging it changes when the next one
comes, not just the ones after. The panel's ☄ SHOOTING STAR button, or
`aicamctl shooting_star`, sends one at once; against any other background it
does nothing.

A recording in `green` or `alpha` leaves the weather out, as it does particles.

### Mixing a rendered background

`shapes:christmas` is three things at once: a blue evening wall, the Christmas
figures, and snow. Each of the three can be chosen by itself:

| | how many | what there is |
|---|---|---|
| **wall** | one | `noir`, `dusk`, `studio`, `evening` (Christmas's blue), `cream` (Easter's), `night` (the stars' dark blue), `polar` (the aurora's) |
| **figures** | any, mixed | the groups `shapes`, `christmas`, `easter`, `season`; or one at a time: `nisse`, `egg`, `hat`, `cube`, `reindeer`, ... |
| **sky** | any, layered | `stars`, `aurora`, `snow`, `rain`, `leaves`, `petals`, `fireflies` |

The panel's **MIX A BACKGROUND** section has a chip for each. The lit ones are
what is running; click one to flip it. Changing the wall or the sky leaves the
figures where they are.

On the command line a mix is the names joined by `+`, in any order:

```sh
./aicam --background shapes:night+stars+christmas               # Christmas under the stars
./aicam --background shapes:night+stars+christmas+snow+aurora   # ... in snow and northern lights
./aicamctl background shapes:polar+stars+aurora+easter          # Easter under the aurora
./aicamctl background shapes:evening+snow+shapes                # gold polyhedra in the snow
./aicamctl background shapes:dusk+nisse=2+egg=5+hat+aurora=0.5  # a cast of your own
./aicamctl set figure_count=6 figure_size=1.4
```

`name=number` is how many of a figure or a group, or how strong a sky layer.
One name alone is a preset and means what it always did, so `shapes:christmas`
still snows; with a `+` every name is only itself, so `christmas` in a mix is
the figures and the snow is yours to add. A single ingredient takes a `+` after
it: `shapes:night+` is the bare wall. `gold` or `candy` says what the polyhedra
are made of, when the wall's own choice is not yours. A name that is nothing is
refused with the list of what there is, and the old background keeps running.

**HOW MANY FIGURES** and **FIGURE SIZE** are sliders (`--figure-count`,
`--figure-size`). A background is built with 24 figures and the first slider
says how many are showing; the rest shrink away and come back the same, so
dragging it never reshuffles the ones on screen. A group alone starts with
everyone it has, several share twelve between them, dealt in turn so six of
`christmas+easter+shapes` is two of each. Figures given a number come first.
Traced figures are what costs, and only the ones showing are traced: a mix of
twelve under stars and aurora is about 6 ms a frame at 1080p.

Walls, materials, casts and presets of your own go in
`~/.config/aicam/scenery.json`:

```json
{
  "walls":     {"mint": {"inner": "#d8fff0", "outer": "#7fd8c0",
                         "glows": ["#ffffff", "#99eeff"], "glow": 0.3}},
  "materials": {"neon": [["#ff4fd8", "#5a00ff", 0.3], ["#3ef0ff", "#0058ff", 0.3]]},
  "casts":     {"zoo": ["reindeer", "bunny", "chick=3", "hat"]},
  "presets":   {"space-christmas": "night+stars+aurora+christmas"}
}
```

They get chips, and presets get tiles, the next time the panel starts; aicam
reads the file again whenever it has changed. An entry that is wrong is left
out, with the reason on stderr at startup, and the rest still load. White snow
and stars barely show on the light walls, `studio` and `cream`; nothing stops
you.

The recent list keeps only the last mix, so flipping chips does not push your
files off it. **USE WHAT IS RUNNING NOW** saves a mix as the startup background
like any other.

### Your screen as the background

```sh
./aicam --background desktop:left            # one monitor, by position
./aicam --background desktop:HDMI-4          # or by its xrandr name
./aicam --background desktop                 # every monitor, side by side
./aicam --background desktop:window:youtube  # one window, matched on its title
```

Put a video fullscreen on the other monitor and you are standing in front of it,
occluded by depth like everything else here. `./gui.py` has a **Screen or
window…** menu listing the monitors and every visible window, so you can switch
while a call is running.

ffmpeg's `x11grab` does the capture and scales it before the frames reach us —
raw 4K in bgr24 is 745 MB/s, and 1080p is 186 MB/s. Time to the first frame is
about 0.2 s, measured across all three of the forms above.

Three things worth knowing:

- **X11 only.** On Wayland, capture goes through the desktop portal and
  PipeWire; aicam says so rather than handing you a black rectangle.
- **No sound.** This is a picture of your screen. Share the audio separately.
- **Do not capture the screen showing `--preview`** unless you want the infinite
  mirror. Grab the other monitor.

In blur mode `--background` replaces everything outside the matte, so a book you
hold up vanishes the moment segmentation stops counting it as part of you. In
cinematic mode *depth* decides: everything at or in front of the focus plane is
kept from the real image, and only what lies behind is replaced.

### Reactions

Five scenes: `confetti`, `hearts`, `fireworks`, `balloons`, `rain`. Each spreads
its particles in z around your own depth, so some pass in front of you and some
behind. That is the whole trick, and it is the order the frame is built in:

```mermaid
flowchart TB
    bg["the background<br/>room, image, video or screen"]
    back["behind you<br/>ink and particles further off"]
    you["you<br/>the matte"]
    front["in front of you<br/>ink and particles nearer"]
    over["the overlay, if one is playing"]
    out["the frame Teams sees"]
    bg --> back --> you --> front --> over --> out
```

Trigger them three ways:

```sh
./aicamctl confetti           # command line
./aicam-gui                   # Tk control panel: a button per scene, sliders
                              # for the look, and Start/Stop for the pipeline
                              # (the same panel the menu entry opens)
```

...or with a gesture, if `mediapipe` is installed:

| gesture | scene |
|---|---|
| thumbs up | confetti |
| both hands forming a heart | hearts |
| both palms open | fireworks |
| victory sign | balloons |
| thumbs down | rain |

A gesture must be held *still* for 0.8 s before it fires (`--gesture-hold`), and
the same gesture will not fire again for four seconds. Both halves matter:
scratching your head runs a hand through victory, thumbs-up and open-palm on the
way, each for a tenth of a second, so counting detections alone sets off balloons
every time you have an itch. The wrist has to stay within 6% of the frame width
while the count runs. A hand over your own face is
ignored - a fist under the chin is a thumbs-up and glasses pushed up are a
victory, and neither was meant for the camera (`--no-gesture-face-guard` to turn
that off). Gestures are never reliable enough to be the only route, which is why
the panel and the CLI exist; the panel's *Gestures* checkbox, or `aicamctl
gestures off`, silences them without stopping hand tracking, so pinch-dragging a
held window still works.

### Drawing in the air

Turn it on, pinch, and move your hand: the ink follows your fingertips.

```sh
./aicamctl draw                # pinch now draws instead of grabbing a window
./aicamctl tool eraser         # pen, laser, line, rect, eraser
./aicamctl ink cyan            # white, yellow, pink, cyan, green, orange
./aicamctl set ink_width=12
./aicamctl undo                # one step back, whatever it was
./aicamctl erase               # wipe the lot (also undoable)
./aicamctl draw off
```

The panel has the same under **Draw in the air**, and *Ink width* joins the
sliders.

| tool | what a pinch does |
|---|---|
| `pen` | freehand, and the ink stays until you remove it |
| `laser` | the same, but it fades out about a second and a half later |
| `line` | straight, from where you pinched to where you let go |
| `rect` | a box round the same two corners |
| `eraser` | rubs out the ink you drag it through |

`line` and `rect` redraw from the anchor while you hold the pinch, so you see
what you are about to get and can pull it into place before letting go.

The eraser ignores depth on purpose: it takes whatever ink is under your
fingertip at any distance. One that only took ink at the depth your hand
happened to be at would leave ghosts of the same stroke hanging a few
centimetres away, and no amount of waving would clear them.

**Undo goes one step back, whatever that step was** - a stroke, a rub-out, or a
wipe of the whole canvas. It remembers a dozen of them.

Every point of a stroke keeps the depth of the fingertip that drew it, so the
ink hangs in the room rather than on the lens. Draw a circle at arm's length,
then lean into it: your shoulder passes in front of the ink the way it passes in
front of anything else at that distance. Draw with your hand up by your face and
the ink stays in front of you, because that is where you put it.

While drawing is on, a pinch no longer grabs a screen or a window - one pinch
cannot mean two things. Turn it off and the grab comes back.

Drawing needs the hand tracker, so it needs `mediapipe` and `--gestures`; it does
not need the gesture *triggers*. Switch **Gestures** off and you can draw for as
long as you like without a stray victory sign setting off balloons.

### Auto-framing

```sh
./aicam --auto-frame --frame-zoom 2.0
```

Crops and zooms to follow you around the frame. The matte already knows where
you are, so this costs a bounding box and one resize - no tracker, no second
model, and 30 fps is unchanged.

The crop keeps the top of the box rather than its centre: a webcam subject runs
from the hairline to the bottom edge, and centring on that slices the head off.
It moves only once you have left a dead zone and then eases, so breathing is not
a camera move. `--frame-zoom` caps how far in it may go, and the panel has an
*Auto-frame* checkbox and a zoom slider (`aicamctl auto_frame off`, `aicamctl set
frame_zoom=1.4`).

### Parallax: a 3D camera out of a flat webcam

```sh
./aicam --parallax 3            # percent of frame width
./aicam --parallax 3 --parallax-period 8
```

Every competing product has a matte — foreground, background, flat. This has a
depth map, and a depth map is enough to move the camera. Each output pixel is
sampled from the source displaced by its own disparity, so near things travel
further than far ones and a flat sensor gets real volume. The pivot is your own
median depth, which is the detail that sells it: your face stays nailed in place
while the room slides behind it, the way a camera on a dolly looks and not the
way a wobbling filter looks.

Cost is 0.35 ms/frame at 1080p. Keep the amplitude at 2-4%; that is where the
disocclusion holes stay smaller than the depth edges they open behind.

The plate is inpainted before it moves (`fill_behind`, 0.70 ms, only while
parallax is on). Without that, the plate carries a blurred copy of you, slides
it sideways, and leaves one soft silhouette next to the sharp one.

### Holding a window in the frame

```sh
./aicamctl window inbox         # matched on the window title
./aicamctl window off
```

The panel's **Hold a window…** menu lists the same monitors and windows as the
background menu. The window is composited into the plate *behind* the subject,
so you pass in front of it and it reads as held rather than pasted on top of
you.

With `mediapipe` installed you can also pinch: hold thumb and index together for
a third of a second and the panel comes to your hand and follows it; open your
fingers to drop it. Pinching with no panel open pulls out whatever screen is
already the background, so the trick needs no setup. Any deliberate pinch takes
the panel wherever it is — making you find a rectangle with your fingertips is a
game, not a feature.

A pinch is judged on fingertip gap over hand size, tighter than 0.22 to grab and
looser than 0.42 to release. A hand resting on a keyboard measures around 0.4
with the fingers curled, which is why the number is not higher: the panel used
to pull itself out of the screen unasked. `state` reports `pinch_gap` live, so
`--pinch` can be tuned against your own hand rather than guessed.

### Mirror, mute and auto-frame

```sh
./aicam --mirror                # reaching right moves right on screen
./aicam --auto-frame            # crop and zoom to follow you around
./aicamctl mute                 # show only the background, not the camera
```

**Mirror** flips the camera frame the moment it is read, before matting, depth
and hand tracking see it, so all of them work in the same coordinates as the
output. Backgrounds and held windows are composited later and stay unflipped —
otherwise every letter in them would come out backwards.

**Mute** is a camera mute rather than a pause: the background keeps playing and
you disappear from it. The matte is still computed, so unmuting is instant.
Without a background you get black.

**Auto-frame** crops and zooms to follow you, applied last of all so the
particles, the overlay and a held window are carried by the same camera move.
`--frame-zoom` bounds how far in it may crop.

### Video overlays

```sh
./aicam --overlay sparks.mp4 --overlay-mode luma
```

`luma` treats brightness as alpha — right for stock footage of fireworks, sparks
or smoke on black, which composites additively with nothing to cut out. `chroma`
keys out a green or blue screen. The GUI has a file picker for both.

A clip sits in front of you by default. `--overlay-layer back` mixes it into the
background instead, before you are composited on top:

```sh
./aicam --overlay confetti.mp4 --overlay-mode chroma --overlay-layer back
```

Behind means behind *you*, not behind everything: particles that spawn between
you and the background still pass in front of the clip. A green-screened crowd
belongs at the back; sparks that should drift past your face belong in front.

### Control socket

Gestures will never be perfect, so nothing is only reachable by hand. One socket
serves every front end, and the pipeline deals with one kind of message:

```mermaid
flowchart LR
    gui["aicam-gui<br/>the Tk panel"] --> sock
    cli["aicamctl<br/>the shell"] --> sock
    sock[["$XDG_RUNTIME_DIR/aicam.sock"]] --> loop["the render loop"]
    hands["your hands<br/>MediaPipe, on its own thread"] --> loop
    loop -. state .-> sock
```

Everything is reachable at runtime over that socket:

```sh
./aicamctl state
./aicamctl fireworks
./aicamctl set aperture=70 light=0.4
./aicamctl clear

./aicamctl overlay sparks.mp4 --mode luma --layer back
./aicamctl overlay --layer front      # moves the running clip, no restart
./aicamctl overlay off
./aicamctl background clips/beach.mp4
./aicamctl background desktop:right
./aicamctl background off

./aicamctl window inbox               # hold a window in the frame
./aicamctl mirror / mute / preview    # each takes a trailing 'off'
./aicamctl gestures off               # stop reactions, keep hand tracking
./aicamctl auto_frame
./aicamctl weather snow               # or rain, leaves, petals, fireflies, off
./aicamctl settle off                 # snow no longer lies on you
./aicamctl snapshot                   # the output frame, as a PNG in ~/Pictures
./aicamctl record                     # record what the meeting sees, to ~/Videos
./aicamctl record green [file.mp4]    # you alone on #00FF00, for a chroma key
./aicamctl record alpha [file.webm]   # you alone, transparent (VP9)
./aicamctl record stop
./aicamctl engage                     # --hold: open the camera, load the models
./aicamctl live                       # --hold: let the picture out; 'live off' for the card
./aicamctl disengage                  # --hold: back to waiting, loopback still open
./aicamctl stop                       # shut the pipeline down cleanly
```

A recording has no sound and plays back at the speed it happened, even where
aicam ran slower than 30 fps. `green` and `alpha` leave out the background,
particles and overlays, so the clip can be laid over anything afterwards: an
OBS media source plays the VP9 alpha transparent as it is, and `aicam --input
file.mp4` plays any of them back as the camera (without the transparency).
`alpha` is around 100 MB a minute at 1080p.

Overlay, its layer and the background can all be swapped while the pipeline is
running; the GUI has controls for each. Moving a clip between layers keeps it
playing where it was rather than restarting it.

`stop` is the right way to end a run. aicam closes its ffmpeg by letting it see
EOF, then SIGTERM, and only then gives up — a killed ffmpeg is what leaves
v4l2loopback wedged for the next run. The panel's buttons go
through the same socket, and aicam refuses to start beside a running instance,
because two writers on one loopback device is exactly what wedges it.

## Tests

The keying, layer and background plumbing runs on the CPU, so it is testable
without a camera, a GPU or a loopback device. The clips are generated with
ffmpeg, so there are no binary fixtures in the repository.

```sh
.venv/bin/python -m pytest tests -q
```

## Performance

RTX 4070 SUPER, 1080p, `--downsample 0.25`, whole chain including transfer back
to the CPU.

| | ms/frame | fps | VRAM |
|---|---:|---:|---:|
| `--mode blur` | 7.1 | 142 | 375 MiB |
| `--mode cinematic` | 17.6 | 57 | 511 MiB |
| cinematic + particles + gestures | 27 | 37 | ~700 MiB |

Hand tracking costs 18-20 ms but runs on its own CPU thread, so it does not
enter the frame budget.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).

aicam uses [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting)
(GPL-3.0), which is why this project is GPL rather than permissive.
[MiDaS](https://github.com/isl-org/MiDaS) is MIT and
[MediaPipe](https://github.com/google-ai-edge/mediapipe) is Apache-2.0. No model
weights are redistributed here; they are downloaded on first run.

## Troubleshooting

**`RuntimeError: CUDA error: out of memory` right after "loading"** — something
else holds the GPU. aicam needs a few GB of VRAM, and a local LLM (ollama,
llama.cpp) keeps its model loaded on the card until it times out:

```sh
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
ollama ps                  # then: ollama stop <model>
```

Started from the panel, this shows only as "no aicam running"; the traceback
goes to the terminal the panel was started from.

**"Device or resource busy"** — something else is streaming from the camera.
Chrome holds it until every tab that used it is closed:

```sh
fuser -v /dev/video0
```

`cameractrls` in that list is fine; it holds the device for control, not for
streaming, and steals no frames.

**Exactly half the frame rate (15 fps instead of 30)** — this is not the camera
and not poor lighting. It is `CAP_PROP_BUFFERSIZE = 1` in OpenCV: with a
one-frame queue the consumer misses every other frame. Check against ffmpeg,
which bypasses OpenCV:

```sh
ffmpeg -f v4l2 -input_format mjpeg -video_size 1920x1080 -framerate 30 \
    -i /dev/video0 -t 5 -f null -
```

**`ioctl(VIDIOC_G_FMT): Invalid argument` when aicam starts** — the loopback
device is wedged. Reload the module to get going again:

```sh
sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback
```

The cause is v4l2loopback 0.12.7, the version Ubuntu 24.04 ships. When aicam
dies without closing its ffmpeg (a crash, `kill -9`, a hung session), the device
is left advertising neither output nor capture, and every later producer fails
until the module is reloaded. 0.15.4 does not do this: the same kill-and-restart
sequence that wedged 0.12.7 here runs clean on it. Check what you have:

```sh
cat /sys/module/v4l2loopback/version
```

No such file means 0.12.7, which does not export its version.

To replace it, install upstream through DKMS, which rebuilds it for every new
kernel and takes precedence over the one in `linux-modules`:

```sh
git clone https://github.com/umlaeute/v4l2loopback && cd v4l2loopback
sudo mkdir /usr/src/v4l2loopback-0.15.4
git archive v0.15.4 | sudo tar -x -C /usr/src/v4l2loopback-0.15.4
sudo dkms install v4l2loopback/0.15.4
sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback
```

`sudo dkms remove v4l2loopback/0.15.4 --all` goes back to Ubuntu's.

Note that `v4l2-ctl -d /dev/video10 --get-fmt-video` prints **the same error when
everything is fine**, as long as no producer is attached: with `exclusive_caps=1`
the capture side has no format until something writes to it. Do not use it as a
health check — test with a write instead:

```sh
ffmpeg -f lavfi -i testsrc=size=1920x1080:rate=30 -t 2 \
    -f v4l2 -pix_fmt yuv420p /dev/video10
```

Silence means the device is healthy.

**"AI Cam" does not appear in Teams** — check the module loaded with
`exclusive_caps=1`, and restart Chrome after `modprobe`; it enumerates cameras at
startup.

**`--preview` crashes with "The function is not implemented"** — you have an old
`aicam.py` that used `cv2.imshow`. `opencv-python-headless` is built with
`GUI: NONE`; the preview goes through ffplay now.
