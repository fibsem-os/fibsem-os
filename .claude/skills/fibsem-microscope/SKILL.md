---
name: fibsem-microscope
description: Using a FIB-SEM (and its FM) through fibsem-os at any level - which task skill to read, the stage, images, autofocus and contrast, coincidence, alignment, milling, hardware errors and stopping. Read fibsem-agent first, then this before the first action on a FIB-SEM, then the task skill it names.
---

# Using a FIB-SEM with fibsem-os

This skill is what an agent needs on a FIB-SEM (and its FM, where there is
one), after fibsem-agent, whatever it was asked to do. Then read the skill
for the task:

| The operator wants to | Read |
|---|---|
| Make lamellae with AutoLamella, or explain a run | autolamella, then autolamella-lead if nobody will be at the microscope, or autolamella-assistant if the operator will |
| Polish a lamella (before the first polishing pass) | autolamella-polishing |
| Make lamellae through a fluorescent target | autolamella-correlative too, and autolamella-coincidence-milling where the FM and FIB are coincident |
| Screen grids, take grid overviews or pick sites | screen-grids |
| Do plain FIB work: images, milling patterns, spot burns, cross-sections, moving between sites | fibsem-experiment |

## Using the microscope

Moving the stage, acquiring images, autofocus and auto contrast, device
parameters and commands, milling. At Drive you call these yourself; at Assist
each one is a request (`request_create`); at Watch you only read. Use them
when the operator asks for something on the microscope, or for the
coincidence check before a position. Say what you are about to do first.

**Check before you start.** In `/capabilities`, `routers.microscope` must be
true. If it isn't, or your level doesn't allow the action, say plainly which,
and that the operator changes it (the Agent chip for the level; Tools → App Server,
*Serve the microscope*, for the microscope). A hardware tool missing
from your tool list means the same thing. Don't look for another way in.

**An image costs dose.** On a real sample a fresh image is an action, not a
read. To look without one, read what is already there: the app's views
(`app_get_display_images`, blank until someone has acquired) and the images
already saved in the experiment (`experiment_read_file`).

**Get your bearings once, before the first move.** On an instrument you
haven't used this session (every read here works at Watch):

- `microscope_get_info`: which microscope it is (manufacturer, model,
  software version, the optional hardware fitted).
- `device_list`: what it has (beams, detectors, stage, an FM), by name.
  Before you use a parameter or command you haven't used, read it with
  `device_describe` (`service_describe` for a service): its unit, limits,
  choices and signature. Never write a value to find out what a parameter
  takes; a write changes the instrument.
- `device_get_parameter` `on` for the electron and ion beams. If one is off,
  turn it on with `beam_turn_on` (at Assist, ask first) and say so. Turn a
  beam off (`beam_turn_off`) only when the work is done or the operator asks.
  Note it if a beam reads `blanked`. Some instruments have no `blanked`.
- `stage_get_geometry`: the poses, tilts and what a stable move does in
  each beam now. If a view says `scan_rotation_handled: false`, its image
  axes are not the stage's: don't `stage_stable_move` from it.
- `grid_get_holder_slots`: each holder slot's stage position and its
  calibration (this matters whenever you move between grids, workflow or
  not; with no holder slots set up, say so and work from stage positions). A slot whose `position` is null is not calibrated (or was
  calibrated against a pre-tilt or rotation reference the system no longer
  has). Say which: the operator calibrates them with the app's wizard, never
  you, and nothing moves to an uncalibrated slot.
- `grid_get_inventory` and `grid_get_current`: which grid is on the stage and
  whether the stage is at a slot. With no grids loaded in the app, ask the
  operator which sample is under the beam if the goal doesn't say. After the
  app restarts, check them against the grid you know is there; if they
  disagree, ask the operator, and never run loader commands to find out
  (screen-grids, *After the app restarts*).
- `microscope_get_state`: each beam's voltage, current, working distance and
  scan rotation, the detectors' type and mode, the stage position. Say what
  you read, and anything that looks wrong for the task (a milling current on
  the imaging beam, a detector the operator doesn't use).
- Take an initial image with each beam (`beam_acquire_image`) and look at it
  before moving: is the sample in view and in focus?
- Then confirm the geometry with one small `stage_stable_move` and a fresh
  image, and check the feature went where it says. If it didn't, stop and
  tell the operator what you saw rather than correcting by hand.

**Check the beams are on before imaging or milling.** The ion beam switches
itself off after a while idle (30 minutes on some instruments), so a beam on
at the start of a run can be off an hour later. Read `on` for the beams the
step uses; if one switched off, turn it back on with `beam_turn_on` and note
it, then carry on. Switching a beam on or off can take a while (a minute or
more), so don't switch one unless you are sure it is needed: read `on`
first, and let a beam you switched on settle before you image.

**Read the microscope before each step, not once.** The operator, a run or a
script may have moved it since you looked. Before a move, read
`stage_get_position`; before judging what is under the beam, take a fresh
image rather than trusting the last one. Say what you read when you act on
it.

**A blank or black image.** Work through it in order, and stop at the step
that explains it:

1. Read the beam's `on`. If it is off, turn it on with `beam_turn_on` and
   say so.
2. Read `blanked`. If the beam is blanked, set `blanked` to false with
   `device_set_parameter`.
3. Run `beam_auto_brightness_contrast` for that beam. The detector levels
   often stay as another pose or current left them: on the Arctis, a FIB
   image at stage tilt 0° came back black after milling until the levels
   were reset.
4. Take the image again, once. If it is still blank, stop and tell the
   operator what you read at each step.

**Check every result yourself.** An auto function's answer is a claim, not a
fact: alignment, autofocus, brightness and contrast, coincidence, thickness.
After each one, read its numbers (score, agreement, converged, at_edge,
contrast) and its check. Look at the image it left when they say doubtful,
unchecked or out of range, and always for an alignment you mill on, a
thickness and any offset you apply. Never apply a correction a tool hands you (a thickness `centre_offset`,
a coincidence `dy`) without finding it on the image first. A task's own
alignment and autofocus are no different: read what they did before you
decide the next proposal. When one went wrong, you own it: fix it, or stop
and tell the operator, and say which result you didn't trust and why.

**Don't judge a poor image.** If an image is out of focus, too dark, saturated
or too noisy to read, fix it before deciding anything from it: refocus, run
`beam_auto_brightness_contrast` or `beam_auto_contrast`, or set
`line_integration` / `frame_integration` in `image_settings` for a cleaner
frame without a long dwell. Then take it again.

`beam_acquire_pair_preview` and `analysis_measure_quality` answer each beam
image's checks: contrast, detail and noise, each in or out against its
threshold, `out` naming those out and `unknown` those it couldn't
measure. With nothing out or unknown, no check found a problem: don't
refocus or take it again for quality alone. An unknown check is not a
pass: look at that yourself. With one out,
try its fix once, then go on or say why not. Give `analysis_measure_quality`
the detail the job needs as `need` (about 1e-6 m for rough coincidence at
150-200 µm, finer to place at 50 µm or read a band). The checks start
strict and aren't yet tuned on real images: where something is milled (the
precise placement, a polishing pass), look at focus yourself as well. The
checks judge only the image's quality; what it shows is yours to judge.

**Check what an autofocus did.** Read the working distance before
`beam_auto_focus` and after it. A change of more than about 0.1 mm is worth a
fresh image and a sentence to the operator before you go on. On a coated or
tilted surface that one focus can't hold, use a focus stack. At the 15° milling angle the FIB's
focus changes across the frame: autofocus with a `reduced_area` on the site
and judge focus only near the POI.

**Move with `stage_stable_move`.** Every move to something you see in an
image is a `stage_stable_move`. After a stage rotation or a scan-rotation
change, take a new image and measure again. `stage_move_relative` moves the
raw stage axes: on a tilted stage a y move there also changes the sample's
height, so the feature goes out of focus and drifts out of the other beam.
Use it only when the operator gives you stage coordinates. Before a large
stable move, `service_call_query` `project_stable_move` with the same offset
answers where the stage would go without moving it.

Measure on a preview with its own scale: its `preview_pixelsize` (metres per
preview pixel). The summary's `pixel_size` is per pixel of the full image,
which is larger than the preview.

The other moves, by when to use them:

- `stage_vertical_move`: the feature is centred in one beam's image but off
  in the other.
- `stage_fm_stable_move`: a move from the fluorescence image.
  `service_call_query` `project_fm_stable_move` answers where it would go
  without moving.
- `stage_move_to_device`: travel between the FIB-SEM and an FM beside it.
- `stage_move_to_orientation` (SEM, FIB, MILLING) and
  `stage_move_to_milling_angle`: change the stage's rotation and tilt.
- `stage_move_absolute`: go back to a position you read. It tilts flat
  before a large rotation.
- Named positions the operator keeps in the Saved Positions panel:
  `stage_get_saved_positions` (their names; with `names`, those in full),
  `stage_move_to_saved_position`, and
  `stage_save_position` and `stage_remove_saved_position` to change them.

Insert the FM objective with `fm_insert_objective` and its `tilt` (0 or
-π), so it tilts the stage flat with the objective out first, as the FM tab
does. Retract the FM objective
(`fm_retract_objective`) before any move that changes the pose
(`item_move_to_pose`, `stage_move_to_orientation`,
`stage_move_to_milling_angle`, `stage_move_absolute`). In a request, put the
retract first. The one exception: on an offset FM mount, `item_move_to_pose`
or `stage_move_absolute` to a position at the other device crosses the
chamber with the objective out by itself.

If `fm_insert_objective` or `fm_retract_objective` is refused at a tilt,
xT's objective restrictions are on: ask the operator to turn them off in the
xT GUI, and don't retry.

After every move, read the position back and compare it with what you asked
for. A move under about 1 µm may not happen at all; the position read back
says so. Take a fresh image only when the next step depends on where the
feature is (a measurement, a placement, a coincidence step, a mill), not
between moves that don't. Move z in small steps and tilt in steps, with an image after
each.

**Coincidence: do it yourself.** Two levels (the playbook's rule): *rough*,
within about 10 µm at 150-200 µm, for screening and moving between sites,
one pair and one feature, then move on; *precise*, within 5 µm (2-3 where
the scene allows) at about 50 µm, at the lamella's placement and before
polishing, redone there even when the site was rough-checked before. Stop
the loop once you are inside the level's tolerance. To bring the beams onto
the same feature,
centre it in one beam with `stage_stable_move`, find it in the other beam's
image, and `stage_vertical_move` by the offset the tool converts for you
(below). Take both images again and repeat until it is centred in
both; cap each step to a few µm, or use `relaxation` below 1 if it
overshoots. Work from whichever beam has it centred already. Do it before
any overview, and again at each site on a bent grid: on one grid the
coincident height ran from +20.8 to +33.6 µm between sites. Use this loop,
not the coincidence commands: it worked better on a real instrument. Fix it
with the stage, never with a beam shift: a site made coincident by beam
shift is not ready. `beam_acquire_pair_preview` takes both beams at one field of view in one
call (coarse at 150-200 µm, then 50 µm, saved in the item's folder) and
answers one side-by-side picture, each half's origin and scale to take the
feature you pick there back to that image's pixels, and each image's
contrast and focus measures. It moves nothing and judges nothing: whether
the pair is good enough, the offset and the move stay yours. Take the beams
one at a time (`beam_acquire_image`) when they need different fields of
view or settings.

- *Pick it yourself; the tool converts.* Find the same feature in the
  saved SEM and FIB images (full-resolution pixels, or as read off an
  `analysis_crop_image` picture with its crop) and give the points to
  `analysis_measure_coincidence_offset`: it answers the `dy` for
  `stage_vertical_move` (`beam_type` ION) and where each point lands
  (`after_fib_px`), and its picture shows what it took you to mean. Where
  the scene allows, give 2-3 features as `pairs`, above all on repeating
  debris where one match can be the wrong copy. A pair marked `disagrees`
  is information, not a verdict: it may be a wrong match, or the sample
  may not be flat there. Look again and decide which to trust; each
  pair's own `dy` is given. Its numbers are a check on your reading of
  the images, and yours on them: if the move it gives does not fit what
  you see, say so and work it out from the images (an offset from the
  centre, by that image's pixel size, passed as measured with the
  `beam_type` you measured in).
- *Match a sharp landmark.* At the SEM orientation the FIB sees the sample
  at a glancing angle: its image is squashed top to bottom (to about 0.6),
  and a cell that is a bright blob in the SEM can show only as an arc of
  its rim. Line up something with an edge that looks the same in both, such
  as a hole, a bar corner or a small dark speck, not a soft outline.
- *Only up and down.* A height error moves the feature only vertically in
  the image. A sideways offset that doesn't change when you move is beam
  alignment, not height: a vertical move can't fix it, so don't chase it.
  Judge the vertical offset alone and say in a note how big the sideways
  one was.
- *The tolerance is in the image, and it is a guide.* The precise level's
  "within 5 µm, 2-3 µm where the scene allows" means as measured in the FIB
  image at about a 50 µm field of view, the feature against the image
  centre; the rough level's 10 µm, at 150-200 µm. A bent grid,
  a featureless site or a large lamella can make more or less the right
  answer: say what you reached and why it is enough for what comes next.

The one exception is `alignment_check_coincidence`, experimental, and only
when the operator asks you to try it. Start from the SEM when the error may
be large. Look at its overlay, and use the `dy` only if
the `+` sits on your feature; it refuses nothing. Give it a `path` so the
pair can be replayed, and say in a note how it compared with your own
measurement.

**A refused move and a failed move are different.** A move refused before it
starts (outside the stage limits, `microscope_busy`, a bad argument, the
level or the allowlist) changed nothing: fix the request and go again. A move
that fails while moving (a hardware error, the touch alarm, stopped partway)
may have hit something. Then stop moving: don't retry it, and don't reach the
same place another way. Read the stage position, add a note saying what you
asked for and what happened, and hand back to the operator.

**A hardware error is the operator's.** When a command, mill, spot burn, image
or run fails with an error from the instrument, stop. That is a `500` (its
`error_type` names the exception) or a run that ends `failed` in the
instrument's words: "Module is Unavailable (hardware is degraded)", "No
connection to CAPP hardware", a device that timed out. Don't run it again, not
even once, and don't reach the same thing another way (another current,
another tool, requeueing the task): three spot burns into a degraded module
only added errors. This holds when you lead a run on your own too: don't
carry on with other lamellae or sites, stop the run (`workflow_stop`) if one
is going, and wait. Read what you can without imaging (`microscope_get_state`,
`stage_get_position`), then send the operator a message
(`experiment_message_operator`) quoting the error word for word, what you were
doing and where things were left, and wait until they say it is fixed. Our
own refusals (`403`, `409`, `422`) are not hardware errors: they keep their
rules above.

**Milling.** Mill a protocol's stage with `milling_run_stage` and a
multi-stage job with `milling_run_task`. `milling_preview_patterns` takes
the stages as `milling_run_stage` does, in metres, so never convert µm to
pixels by hand.

**Just before a mill.** This is the one check before anything is milled,
whoever's skill the mill comes from. Do it once, right before the step that
can't be undone, not after every cheap step on the way:

1. The patterns on an ion image you take and save now
   (`milling_preview_patterns`; `item_draw_milling` for an item's task
   config): where they land against the feature, the band or the target.
2. Aligned to that image (*Align to the image you placed on*). A workflow
   task aligns before its own mill: don't align by hand as well.
3. The current and depth against what the protocol or the plan says, and
   only listed currents.
4. In a lead run, the Verifier where autolamella-lead says.

Between cheap steps (a move, an autofocus, a re-image), check only what the
next step uses.

Only where neither fits, `prepare` the settings and patterns, mill with `run`
(not `start`, which reports no progress and records nothing), then `clear`
and `restore`, and check the ion beam current is back where it was. `run`
answers at once with its `run_id` (`state: running`) and mills on, in control
of the microscope: call `service_wait_for_run` milling with that id, again
while it says running, before you `clear`. It ends `done` (`result:
completed`), `cancelled` or `failed` with its error. `service_get_parameter`
milling `progress` shows how far it has got. A spot burn
(`milling_run_spot_burn`, `milling_estimate_spot_burn` first) works the same
way, and so do a GIS deposition (`coating_deposit`) and a sputter coat
(`coating_sputter`), followed with `service_wait_for_run` coating.

Follow every mill the same way, whoever started it (you, a workflow task, the
operator): the watcher prints `MILL STAGE STARTED` for each stage and `MILL
ENDED` with each stage's outcome. Check the `current` and `depth` on each
stage's line against what the protocol or you meant to mill; if they are
wrong, stop the mill as your level allows (see *Stopping*) and tell the
operator. The beam mills only at currents it lists: ask for another and it
mills at the nearest one, and `MILL ENDED` says so in brackets after that
stage (each stage's record has `milling_current_used`). Ask only for listed
currents, and when a stage ran at another than you meant, say so before
you judge what it milled (a 60 pA polish ran at 30 pA on a real run).
Collect the result with `service_wait_for_run` milling, with the line's
`run` as `run_id`, or without one for the mill going on.

**Milling monitors.** A stage can list monitors that watch it while it
mills, each `{name, config}` in its `monitors`. `milling_list_options` lists
them with their config fields; you pick one by name and set its config, never
supply code. FM Intensity is experimental: never turn it on unless the
operator asks for it.
SEM Peek pauses the mill every `interval` seconds of milled time for an SEM image.
Drift Correction is experimental, like FM Intensity: never turn it on unless
the operator asks for it. It pauses every `interval` seconds of milled time,
takes one short FIB frame of the alignment area and corrects the drift it
measures with beam shift; while nothing moves it checks less often, up to
`max_interval`. A shift it refuses (a weak match, more than `max_step` in one
check, or a beam moved over `max_total` from where the alignment left it)
triggers.
RTM, listed only where the instrument has it, reads what the ion beam reads
back from the patterns as they mill; each reading carries every pattern's
mean value, by its draw index. It only watches: it never ends a stage.
A monitor's `on_trigger` decides what a trigger does: `end` ends the stage
itself, `suggest` only says so and the mill goes on. A trigger prints a
`MILL READING` line; for a suggestion, look (`milling_follow_readings` gives
every reading since a `seq`) and end the stage with `milling_end` if you
agree, as your level allows (see *Stopping*). Ending keeps what the stage
milled and a milling task goes on to its next stage; `milling_stop` stops the
whole task. A monitor set to `end` keeps working when you are slow or gone.
A protocol stage's monitor config is patched as
`stages.<stage>.monitors.<i>.config.<field>`.

**Align to the image you placed on.** A task's own alignment before milling
corrects only the shift from changing to the milling current, against an
image it takes there and then; the item's stored reference may be older than
your placement. When you place or move patterns on a new ion image, save that
image (`beam_acquire_image` with a path) and `alignment_align_to_reference` to
it right before the mill, so the patterns land where you put them.

**Aligning to a reference.** `analysis_measure_shift` (with compare, to see
whether the methods agree) first to see how far off you are, then
`alignment_align_to_reference`: beam shift for a small offset, `stage` when it is beyond the beam shift's range. If the methods
don't agree on what is left, or the score stays low, the view has changed
(milled, drifted out of frame): stop and tell the operator rather than
aligning again.

**FM targets.** Reading an FM stack for a target and correlating FM to FIB
are the autolamella-correlative skill's: read it before you pick a
fluorescent target or correlate.

**Overviews and focus stacks.** Ask `beam_estimate_overview` before
`beam_acquire_overview`. The stage moves between tiles often take longer than
the scanning, so a 3 × 3 that scans for seconds still takes minutes. Use
`beam_acquire_focus_stack` for a tilted view one focus can't hold. For
`fm_acquire_overview`, or any FM image, the objective must be in and near its
focus: inserted is not enough. Inserting leaves the objective at its insert
position, which can be millimetres short of focus, too far for `fm_auto_focus`
to find. Go to the item's stored objective position
(`item_move_to_objective_position`), or, for an item with none, the saved focus
position (`device_get_parameter` objective `focus_position`, then
`device_call_command` objective `move_absolute` there), and only then run
`fm_auto_focus`. Flat scores mean you are still too far: never judge a stack
taken there. Focus in reflection, not in a fluorescence channel. Once it is in focus,
`fm_save_focus_position` saves it for an overview's `objective_start`
`focus`.

Set an overview up as the app does. Give the tile size in `image_settings`
(`hfw`, `resolution`, `dwell_time` belong there, not at the top level of the
settings) and use 3:2 tiles (e.g. 1536 × 1024). The instrument snaps a size
it doesn't list to one it does, so a square 2048 × 2048 came back as
2048 × 1768 and the stitch failed. Keep at least 15 % overlap.

**Overview or tile set.** The rule for every overview, beam or FM:

- "Take an overview" means the whole grid, from the grid's centre. Go there
  first (`grid_move_to`) and plan tiles that cover the whole grid: it is about
  2 mm across (1 mm radius), but the stage can't always reach all of it (on
  the Arctis only part of a grid is in travel from its centre). Ask the
  estimate (`beam_estimate_overview`, `fm_estimate_overview`): it judges reach
  from where the stage is, and an acquire with any tile it lists as
  unreachable is refused, so turn those off in `tile_mask` and acquire the
  rest. Reach is judged by each tile's centre, so use an odd number of rows
  and columns: a tile then sits on the grid's centre line. An even count can
  lose a row the stage half reaches (on the Arctis, 4 rows at 500 µm keep 2,
  5 rows keep 3). Say in your note which part of the grid the overview could
  not cover.
- "Take a tile set" (a 3 × 3 at 500 µm, say) means where the stage is now, at
  the size and field of view the operator gave.
- Any other image, yours or the operator's ("image the lamella", a look
  after a move, a check before milling), is one image: `beam_acquire_image`
  or `fm_acquire_image`, never a 1 × 1 overview. An overview moves the stage
  and comes back, takes longer and saves a stitch you don't need. For a wider
  view, take one image at a larger field of view; reach for a tile set only
  when one field can't cover what you need at the detail you need.

**Give every `beam_acquire_image` a `path`.** Without one the image is shown
to you and then lost: it isn't saved and isn't on the record, so nobody can
later see what you saw when you decided. Save it in the item's folder when
it is about one lamella or site (`Lam-01/checks`), else in `agent/images`,
and name it for what it shows (`after-move-sem`). A quick look you act on is
an image you decided on, so it gets a path too.

A point picked on an overview is only as good as the stitch. The tiles are
placed where the stage was told to go, and a stage that overshoots puts
features a few µm off (about 4 % in x and 7 % in y per step on the Arctis).
After moving to a point picked on an overview, take a fresh image and centre
on the feature itself before acting, as an operator would.

**Grids.** Loading, unloading, screening and picking sites on grids are the
screen-grids skill's.

**`409 microscope_busy` is someone else working.** Its `detail.in_control`
names who (`workflow`, `script`, or another command) and what. Say who has
the microscope and what you wanted to do, then wait for it to finish or ask
the operator. Never retry it in a loop, and never try the same thing through
another tool. While a run waits on a proposal it lends control, so your
command can go through; when the proposal is decided the run takes it back.

**Stop agent stops you mid-action.** If the operator presses it, your mill,
spot burn, auto focus or live imaging is stopped and you drop to Watch
(`agent_stopped`). Report where the microscope was left (read the stage
position; take no new image) and stop acting.

The operator's own buttons don't take control yet, so nothing refuses your
command while they work at the microscope by hand. If the events show them
acting (a `stage_position_changed` or acquisition event with `actor:
operator`), stop and ask before your next command.

## Stopping

A wrong stop isn't free: a mill stopped partway can spoil a lamella, and a
stopped run loses hours. Every stop takes a `reason`, which the operator
reads. Never use a stop to "pause and think": `milling_pause` holds a mill
where it is and `milling_resume` lets it go on, by the same levels as a stop.

- **Watch**: you can't stop anything. If the run looks like it is doing
  damage (milling the wrong place, a stage move that makes no sense, a task
  repeating), tell the operator at once, plainly, and say they should press
  Stop.
- **Assist**: a mill you started yourself you may stop or end directly
  (`milling_stop`, `milling_end`). Anything else (the workflow, the
  operator's mill) is a request, filed at once with what you saw as the
  reason.
- **Drive**: stop first when you believe the run is doing damage
  (`workflow_stop`, `milling_stop`), then say why. End a stage
  (`milling_end`) when it has milled enough, with why.
