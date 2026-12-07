# Design notes and measurements

How aicam is put together, and what was actually measured while building it.
Several of the conclusions are the opposite of what seems obvious, so they are
recorded with the numbers that settled them.

## The problem

Teams on Linux has no background effects. macOS users get Portrait mode, Center
Stage, Studio Light and Reactions in the client. The way out is a *virtual*
camera: a program reads the real camera, does something to the image, and writes
the result to a device that everything else sees as an ordinary webcam.

## Data flow

    /dev/video0              aicam.py                            /dev/video10
    webcam            -->    +--------------------------+   -->  "AI Cam"     --> Chrome --> Teams
    1920x1080 MJPG           | OpenCV: read + MJPG decode|        v4l2loopback
    30 fps                   | CUDA: matting (RVM)       |        1920x1080 YU12
                             | CUDA: depth (MiDaS)       |
                             | CUDA: bokeh, lighting     |
                             | CUDA: particles           |
                             | ffmpeg: RGB -> YUV420     |
                             +--------------------------+
                                   |            |
                                   |            +-- ffplay preview (optional)
                                   +-- gesture thread (CPU, MediaPipe)
                                   +-- control socket thread

Everything between the upload and the download stays on the GPU: one transfer up
(uint8 BGR) and one down (uint8 RGB) per frame.

## Matting

[RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) via
`torch.hub`. The model is *recurrent*: it carries four hidden states
(`rec[0..3]`) from frame to frame.

That is the whole point. A model that sees each frame in isolation produces a
matte that shivers around hair and shoulders, and that shiver is exactly what
makes cheap background filters look cheap. RVM sees the previous frame and holds
the edge still.

`downsample_ratio` sets the resolution the network runs at. 0.25 means 480x270
for 1080p input, which the authors recommend for HD. The result is upsampled and
refined against the full-resolution frame.

## Depth

`MiDaS_small` via `torch.hub`, 3.0 ms at 256x256. `DPT_Hybrid` measured 18.6 ms
and would have eaten more than half the budget on its own, without the larger
map mattering here: what is needed is the big surfaces, not the detail.

Unlike RVM the model is not recurrent, so two nearly identical frames give
slightly different maps. Without smoothing that shows up as defocus pulsing in
the background. An exponential moving average on the low-resolution map removes
it at no cost.

## Cinematic mode

**Layered defocus.** True per-pixel varying blur needs scatter. We approximate
with four pre-blurred layers and triangular weighting between them, driven by a
*circle of confusion* computed from how far behind the subject each pixel is.
The focus plane is read from the subject's own depth where the matte is
confident, so it follows you if you lean forward.

The kernel is a flat disc, not a Gaussian. A lens spreads a point of light into
a hard-edged disc shaped by the aperture; a Gaussian spreads it into a soft
blob. The disc shape is what reads as "camera" rather than "filter".

**Studio light.** Approximate normals from the depth gradient give Lambertian
shading, plus a rim light on the silhouette where it faces the light.

## Depth-aware compositing

This is the part macOS and Windows do not do. Their reactions are a flat layer
over the video. Every aicam particle carries a z, compared against the depth map
at its own pixel:

    here   = depth[particle.y, particle.x]
    behind = particle.z < here          # further away than whatever is there

Particles are rasterised into two layers and composited in order:

    background -> overlay (back) -> particles behind -> subject
               -> particles in front -> overlay (front)

so confetti passes behind your shoulder and is occluded by it. A video overlay
picks one of the two ends of that chain: `front` pastes it over the finished
frame, `back` mixes it into the background before you are composited, so you
cover it while particles between you and the wall still pass in front of it.
There is deliberately no slot for it *between* the particle layers - a clip is
flat footage with no depth of its own, so the only honest choices are all the
way in front or all the way behind. Each scene
spreads its particles in z *around the subject's own depth*, which is what makes
some go in front and some behind. A scene where every particle shares one z
looks like a sticker.

Rendering is one `grid_sample` per particle for rotation and scale, then a
`scatter_add` splat into the frame. 1.2 ms for a few hundred particles at 1080p.

## The screen as a background

A monitor or a window is captured with ffmpeg's `x11grab` and read as raw frames
off a pipe, which is the same shape as the video decoder: a thread fills a small
queue, the render loop never waits on I/O.

The scaling is the whole design decision. Raw 4K in bgr24 is 745 MB/s down the
pipe; asking ffmpeg for the render size instead makes it 186 MB/s at 1080p, and
the resampling happens in the process that already has the frame. Measured time
to the first frame is around 0.2 s whether the grab is one 1680x1050 monitor or
the full 5520x2160 desktop.

Window grabs use `-window_id`, so the capture follows the window as it moves. A
resize changes the frame format and ends the grab; the reader notices the short
read, re-resolves the window's geometry and respawns. You get a hiccup rather
than a dead background.

X11 only, deliberately. Wayland routes screen capture through the desktop portal
and PipeWire, which is a different mechanism rather than a different flag, and
guessing at it would produce a black rectangle with no explanation.

## Rendered shapes as a background

`--background shapes` (or `shapes:dusk`, `shapes:studio`) renders a handful of
floating polyhedra every frame, in `shapes3d.py`. No meshes and no raymarching:
a convex polyhedron is the intersection of half spaces, so a ray hits it where
the last plane it enters comes before the first plane it leaves. A hollow shape
is its frame, one convex piece per edge (the part of the solid within a width of
both faces meeting there), and the ray takes the nearest piece. Pieces overlap
inside the solid at the corners, so the joints come out mitred for free.

Two of the shapes are the aperiodic monotiles from 2023, the hat and the
spectre: tiles that cover the plane but never in a repeating pattern. Both are
Tile(a, b) from the paper, a 14-gon traced as a turtle; the tests check the hat
is eight kites with thirteen sides and the spectre fourteen equal edges. They are
not convex, so they are cut into convex parts (ear clipping, then merging
neighbours while the result stays convex) and extruded into slabs. A hollow tile
is its outline as a thin rod, one mitred bar per edge.

Cuts between parts must not be bevelled, or they show as seams, so each plane
carries a second offset that the bevel sees, pushed out of reach for a cut. The
hat has two collinear edges, and the first decomposition tried continued a cut
straight on from one of them: one plane, half outline and half cut, which can be
neither. Every starting vertex is tried and a decomposition without such a side
kept. The bevel is also much tighter on the tiles: the softmax has a tail, and on
a part only a few bevels wide it tilted the whole top, each part its own way.

What makes it look like an object rather than a polygon is the normal: a softmax
over the piece's plane distances, which shades the hard edges as if bevelled and
gives them a line of light. Metal reflects a mostly dark studio with softboxes in
it; a bright even surround made the gold look like satin brass.

Measured at 1080p on the 4070 SUPER, with 13 shapes (the default is now 7):

| implementation                         | per frame | startup  |
|----------------------------------------|-----------|----------|
| torch, op by op                        | 32 ms     | -        |
| the same under `torch.compile`         | 7 ms      | 13-42 s  |
| one Triton kernel, ray to colour       | 1.0 ms    | ~0.3 s   |

The whole background, with physics, wall, shadows and compositing, is about
3 ms. Op by op the cost was memory traffic, dozens of passes over patches of
tens of megabytes; the kernel keeps each pixel in registers. The torch version
stays, for the CPU and as the reference a test holds the kernel to.

The shapes keep clear of you through the matte, pooled to 96x54 and blurred on
the GPU. Only that grid crosses to the CPU, where the physics for a handful of bodies
is plain numpy: the field's gradient pushes a shape away, and the field rising
under a shape - you moving into it - gives it an extra kick, which is what turns
leaning sideways into the shapes bouncing off.

## Weather

`--weather` reuses the snow of the Christmas background (`shapes3d.Snow`):
points in the shapes' space, splatted bilinearly into a small image, blurred
into discs and scaled up, in a far and a near layer. `weather.py` makes the
other kinds by changing its numbers, and the main loop puts the far layer into
the background plate and the near one over the composited frame:

    background + far flakes -> particles behind -> subject
               -> particles in front -> settled snow -> near flakes

The far layer goes into the plate rather than over the base because cinematic
mode with a background composites you itself; over the base it would snow on
your face. Flakes are not tested against the depth map: two layers either side
of you read as depth, and a per-flake test would need them drawn one by one.

Each flake carries a colour, so the splat is four planes: colour times cover,
and cover. Where flakes pile up the cover is clamped to 1 and the colour is
scaled with it, which for snow is exactly the old "lighten towards white".

Rain's streaks are not a long blur. A 31-tap vertical blur at half the frame's
size measured 10 ms; instead the rain is splatted into cells twelve pixels
tall and two wide, and scaling those up is what stretches a drop. 1.2 ms.

**Settled snow** is all matte, at a quarter of the frame. The matte is lifted a
little, and for each pixel the drop is taken from the mean of the rows above it
to itself: 1 on the top edge, falling to 0 a few rows in, 0 down a side. That
is the rate a pixel fills at, so the cap starts as a line along the very top
and grows downwards, and it is drawn where a pixel is more than half full. A
drop, not the product "you here, not you above": a soft edge down the side of
an arm is half you all the way down, and half of a half slowly snowed it in.
A fixed, lumpy rate map keeps it from being an even outline. Where the matte
changed since the last frame, or there is no longer an edge to lie on, it
melts in a third of a second.

The skies (`shapes:snow`, `shapes:stars`, `shapes:aurora`) are the shapes
background with an empty swarm: the same wall and glows, no shadows. Stars are
drawn once per frame size and multiplied by a coarse grid of sines, one phase
and rate per cell, so twinkling costs a sine over a 1/64 size image. The
aurora is evaluated with the wall at quarter size, where it is soft anyway.

The amount slider does not respawn anything. Twice the designed number of
flakes exist and fall all the time, and the amount is how many of them are
given any weight, the last one fractionally, so dragging the slider fades
flakes in and out instead of reshuffling the sky.

A shooting star is a line drawn from its distance field over the whole frame,
for the 0.7 s it lasts: far simpler than a moving sprite, and nothing at all
the rest of the time. It is fired like a reaction (`trigger: shooting_star`)
but belongs to the background, which is the only thing that knows whether
there is a night sky for it to cross.

## A rendered background as a recipe

A rendered background used to be a name that decided everything: wall, figures
and snow in one palette entry. It is now a recipe with three slots - one wall,
a cast, layers of sky - in `scenery.py`, which is data and a parser and imports
no torch, so the panel reads the same registries the renderer does.

The recipe travels as a string, `shapes:night+stars+christmas+snow`. A
structured message would validate more cleanly, but a background is a string
in six places - the flag, the socket, the history, the startup defaults,
RECENT, `@2` - and a string with `+` in it went through all six untouched.

One name alone is a preset, and the presets are the old names, so nothing
saved anywhere changed meaning. A `+` means ingredients only. The alternative,
presets as bundles inside a mix with `-snow` to take parts away, made
`stars+christmas` snow without having said so.

The count slider does not rebuild anything, for the reason the snow's does
not: 24 figures are always dealt, in the order they should appear, and the
slider is how many have a size. The rest ease to nothing and are left out of
the trace, which is the part that costs; dealt round-robin across the groups,
any prefix of the order is a fair sample of the mix.

Flipping a chip in the panel opens a new background, and the new one inherits
the old one's swarm when the cast is the same, and its flakes where they have
the same name. Without that, turning on the aurora made every figure jump.

## Background replacement that understands depth

A matte only knows "person" and "not person". Hold up a book and it vanishes the
moment segmentation stops counting it as part of you — and it is unpredictable
when that happens.

The depth map knows something the matte does not: the book is nearer than the
wall. So the keep mask is the union of the subject and everything in focus:

    near = (1 - coc / threshold).clamp(0, 1)      # 1 at and in front of focus
    keep = (alpha + near * (1 - alpha)).clamp(0, 1)
    keep = blur(keep, 9)                          # the depth map is coarse at edges
    keep = max(keep, alpha)                       # the subject is always kept

That last line is not decoration: the blur above can pull `keep` below `alpha`
along the silhouette, which would partly replace the edge of the subject.

Verified by setting a patch of the depth map nearer than the focus plane: `keep`
comes out 1.000 inside the patch and 0.000 in the wall behind, and the pixels
inside the patch are identical to the original. With nothing held up, 0.4% of
the frame is kept beyond the matte.

## Gestures

MediaPipe's hand landmarker costs 18-20 ms per frame here, and input resolution
barely moves it — it is palm detection that dominates. That does not fit in a
33 ms budget alongside matting, depth and bokeh.

It is also pure CPU work, so it runs on its own thread against the most recent
frame, and the render loop never waits for it. Hands do not move fast enough for
the resulting lag to matter.

A gesture must be seen on three consecutive detections before it fires, and the
same gesture cannot fire again within four seconds. Without both, a hand passing
through a pose on its way somewhere else sets off confetti in a meeting.

## Drawing in the air

The pinch that holds a window already gives a fingertip position every frame, so
ink costs no new model and no new tracking. What makes it worth building is the
depth map: each point of a stroke keeps the depth of the fingertip that drew it,
so the ink hangs in the room rather than on the glass, and you can walk in front
of it.

Two things had to be right.

**The depth test is per pixel, not per point.** The particles test one depth
under each sprite's centre, which is invisible for a 6 px confetto. A stroke is
different: it runs *along* an edge for its whole length, so stamps whose centres
fall just outside a shoulder would paint several pixels of ink across it. Every
point lays its own depth into a z-buffer as it is stamped and the front/behind
split is decided pixel by pixel afterwards. Same cost, no bleed.

**Stamps combine with max, not sum.** A stroke is a dense line of overlapping
brush marks. Added together, a hand that slowed down burns a bright knot and a
steady one draws a bar; `scatter_reduce(amax)` gives ink that is opaque and even
whatever the hand did.

The tracker runs at 10 Hz against a 30 fps loop. Rather than interpolating
between two tracker samples, the pointer is low-passed every frame and the gap
between consecutive positions is filled with stamps: the smoothing *is* the
interpolation, and it doubles as the fix for a fingertip that jitters by a pixel
or two when a hand is trying to hold still.

**Undo had to become a snapshot.** It started as "drop the last stroke", which
is the obvious implementation and cannot survive an eraser: the ink a rub-out
removed is gone, so there is no stroke to drop. Each action now keeps a copy of
the canvas as it was before it - 0.04 ms and only as large as the ink that
existed at the time - and one Undo means the same thing whether the last thing
you did was draw, rub out, or wipe the lot. Wiping being undoable is the part
that gets used: *Erase all* is the easiest button to hit by mistake.

Measured on the RTX 4070 SUPER at 1080p, with the rest of the pipeline running:

| | ms/frame |
|---|---:|
| 1 000 points on the canvas | 0.97 |
| 5 000 points | 1.08 |
| 12 000 points | 1.84 |
| 24 000 points (the cap) | 2.26 |
| adding to a stroke, per frame while drawing | 0.22 |
| an eraser sweep over a full canvas | 0.06 |
| ageing the laser, full canvas of it | 0.34 |
| ageing when nothing is fading | 0.02 |
| the undo snapshot, once per stroke | 0.04 |

Nothing is paid when the canvas is empty. A full canvas is 2.3 ms of the 6 ms
that were left, which is what set the cap: past that the wall is illegible
anyway, and the oldest stroke is dropped whole rather than trimmed, because
losing the tail of a scribble looks like a bug and losing the scribble looks
like a wipe.

## Measurements

RTX 4070 SUPER, 1080p, `downsample_ratio=0.25`, whole chain including the
transfer back to the CPU. 60 frames after warm-up.

| | ms/frame | fps | VRAM |
|---|---:|---:|---:|
| resnet50, fp32 (default) | 7.1 | 142 | 375 MiB |
| mobilenetv3, fp32 | 7.2 | 139 | 265 MiB |
| mobilenetv3, fp16 | 7.7 | 130 | 131 MiB |
| cinematic | 17.6 | 57 | 511 MiB |
| cinematic + particles + gestures | 27 | 37 | ~700 MiB |

End to end against the real camera: **28.7 fps**, which is the camera's ceiling.

## Things that turned out the opposite of the assumption

**fp16 is slower than fp32.** 130 against 139 fps. The model is 3.7 M parameters
— too small to earn back the conversion cost, and it does not saturate the
tensor cores. `--fp16` remains, but only if you need the VRAM elsewhere.

**resnet50 is free.** 142 against 139 fps despite 7x the parameters. At
`downsample_ratio=0.25` the network runs at 480x270 where the GPU has plenty of
slack; the time goes on upsampling to full resolution and the transfer back,
which is identical for both. Hence the large model is the default.

**`CAP_PROP_BUFFERSIZE = 1` halves the frame rate.** It was added as a latency
optimisation and produced exactly 15.0 fps instead of 30. With a one-frame queue
the consumer misses every other frame. Measured: default 29.9 — `4` 29.9 — `1`
15.0. ffmpeg outside OpenCV gave 30, which is what revealed the fault was ours.

The lesson generalises: when a rate is *exactly* half, suspect the queue, not
the source. The first suspect was auto-exposure lowering the frame rate in poor
light; it was off (`exposure_dynamic_framerate = 0`).

**`VIDIOC_G_FMT: Invalid argument` usually means nothing.** With
`exclusive_caps=1` the capture side of the loopback device has no format until a
producer has written to it, so `v4l2-ctl --get-fmt-video` fails when everything
is fine. It is not a health check. Test with a write.

**`--highlights` only works on point lights.** The idea was that lights behind
you would bloom into bokeh discs. They do — if they are *points*. A large bright
area, such as an open door in daylight, has too much area: it floods and turns
white. Hence off by default.

**The key light had to be made zero-mean.** The first version only added light
(`out * (1 + key * shade)`), and the result was a washed-out face, not a lit one.
Subtracting the mean over the subject makes the light *shape*: one side lifts,
the other drops.

**The first `--aperture` was three times too low.** 14 was chosen because it
sounded like a lot. It left the background still readable — a worse separation
than the plain `--blur 40` it was meant to replace. Measured side by side on the
same frame, it landed on 45.

**The first heart sprite was bloated and the star was a flower.** Scaling an
implicit curve by a constant to get a soft edge fails where the shape is thin:
the heart's lower point never reached full opacity. Filling the exact interior
and blurring by one pixel afterwards keeps the silhouette honest.

## Deliberate choices

**ffmpeg as the sink** rather than `VIDIOC_S_FMT` ioctls from Python. It
negotiates the v4l2 format itself and is already installed. The device ends up
1920x1080 YU12.

**ffplay for the preview** rather than `cv2.imshow`. The installed package is
`opencv-python-headless`, built with `GUI: NONE`; `cv2.imshow` raises "function
is not implemented" no matter what. ffplay ships with ffmpeg, so it costs no new
dependency.

**Bokeh at quarter scale.** Same look as a large kernel for a fraction of the
cost, and the interpolation softness on the way back up is free.

**One ffmpeg holds the loopback from the panel opening to it closing.** With
`exclusive_caps=1` the device only announces itself as a camera while something
is writing to it, so a card program that hands over to the pipeline would take
the camera away from the meeting in between, and swapping writers is what has
wedged v4l2loopback before. So under `aicam --hold` one ffmpeg stays
throughout and only what it is fed changes: a card while waiting and loading,
the card still while you look at the preview, the picture once told `live`.

**That ffmpeg belongs to a guard, not to aicam.** aicam is torch, CUDA,
mediapipe and OpenCV in one process, and any of them can take it down without
a Python exception to catch. When aicam owned the ffmpeg, that closed the
loopback, and the meeting fell back to the default camera: the failure that
shows the room is the one a background program must not have. `guard.py`
imports numpy and OpenCV and nothing else. It reads aicam's frames from a
FIFO and splices them to ffmpeg unread, counting bytes; when the last writer
is gone (POLLHUP, which a writer that is merely quiet does not raise) it
finishes the torn frame with the rest of a card and draws cards until a
writer is back. Raw video has no framing, so the count is what keeps
everything after a crash lined up. Checked with `kill -9` on a live aicam:
same ffmpeg before and after, and the picture from the aicam that took over
identical to the pixel. A FIFO rather than the guard's stdin because the next
aicam has to be able to find it.

**Going back to waiting is an `execv` of aicam itself.** Unloading the models
in place leaves the CUDA context and a few hundred MB of VRAM behind, and
making an 800-line main loop re-enterable is a rewrite. A fresh Python in the
same process frees everything, and its end of the guard's FIFO is passed
across by number (`--sink=fd,pid,width,height`), so the guard never notices.
Checked: same ffmpeg pid before and after, nothing of aicam's on the GPU while
it waits. The two seconds torch takes to import again are a still card.

**One unix socket for all control.** The Tk panel, `aicamctl` and any future
hotkey daemon all speak the same protocol, so the pipeline only ever handles one
kind of message, and front ends can come and go without disturbing it.

## Compared with the OBS route

OBS Studio with `obs-backgroundremoval` does much of this without code. It was
installed and tested, but **runs on the CPU**: the flatpak contains only
`libonnxruntime_providers_shared.so`, not `libonnxruntime_providers_cuda.so`, so
the CUDA provider cannot load regardless of what the GUI offers. Verified with
`strings` against the library rather than assumed.

It is worth keeping installed as a fallback, and it has four low-light models
(`zero_dce`, `uretinex_net`, `tbefn`, `semantic_guided_llie`) that aicam does not.

**Auto-framing off the matte.** A face tracker would be a third model in a
budget that has six spare milliseconds. The alpha channel already carries the
subject's outline every frame, so the bounding box is a reduction on data that
has been paid for, and the framing is one crop and one resize. Measured: 30 fps
with it on, the same as with it off.

## Where there is room left

At 30 fps roughly 27 of 33 ms are used with everything on. Still unbuilt:
low-light denoising, background stylisation, gaze correction.
