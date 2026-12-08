# Devices

A microscope in fibsemOS is a coordinator that holds devices: the electron and ion
beams, the stage, the chamber, the manipulator and, where there is one, the
fluorescence microscope and its parts. Each device describes itself. Its parameters
carry a type, a unit, and the limits and choices the instrument reports; its commands
are plain methods that a UI, the App Server or a remote client can list; and both
emit events when something changes.

This page covers using devices and services from a script or from the application,
configuring which devices a microscope builds, and adding a device or a driver. The code examples
run against the Demo microscope, and the test suite executes them
(`tests/test_devices_guide.py`), so they stay correct.

The string-key `microscope.get("key", beam_type)` and `microscope.set(...)` calls
were removed in 0.6.0. [From get/set to devices](#from-getset-to-devices) lists where
each key went. The named methods (`get_beam_current`, `move_stage_absolute`,
`get_microscope_state`, ...) stay; they read and write the devices.

## Why the API changed

Before devices, a `FibsemMicroscope` subclass per vendor did everything, and most
settings went through two string-keyed methods, `get(key, beam_type)` and
`set(key, value, beam_type)`. An inventory of that API in September 2026 (141 public
methods, 56 keys, four backends) found these limits:

- **Nothing said what a backend supported.** Only 27 of the 56 keys were handled by
  all four backends (ThermoFisher 46, Demo 47, Odemis 46, Tescan 31). An unsupported
  key looked the same as a supported one: an unknown key, including a typo, logged a
  warning and returned `None`; on some backends setting the resolution, dwell time or
  stigmation only logged; and 30 abstract methods across the backends were silent
  no-ops. A caller found out by reading the backend's code, or on the instrument.
- **What a value could be was scattered.** Choices came from a second key chain,
  `get_available_values`. Limits came from four places: `voltage_limits` keys on two
  backends, a module-level table on another, clipping inline in two setters, and the
  stage's axis limits. Only the field of view was checked against its limits when
  set. A widget had to ask the instrument to fill a drop-down, and could not show a
  range it did not know.
- **Nothing reported a change.** There were no events, so the UI polled, and a change
  made in the vendor's own software was invisible until the next read.
- **Shared behaviour was copied or borrowed.** The Demo and Odemis backends called
  ThermoFisher's stage moves and milling as `ThermoMicroscope.method(self, ...)`, and
  code shared by every backend branched on the stage type. A fix to one backend's
  moves changed another's, and a new backend had to imitate ThermoFisher's internals.
- **The instrument was one object.** Every device came from the microscope's own
  driver, and a device the vendor class did not know about meant new methods and
  branches on that class. A configuration could not switch a device off, drive one
  device with another driver (a METEOR FM on its own computer beside ThermoFisher
  beams), or add a device from a plugin.
- **One lock guarded everything,** so devices that the hardware allows in parallel
  waited on each other.

The device API answers each of these. A device class declares every parameter it may
have, with its type and unit, and a parameter the backend does not bind is absent, so
`in device.parameters` says what is supported. Limits and choices are read once at
connect and kept on the parameter, and `set_value` checks against them. Every change
emits `changed`. Behaviour shared by every backend lives once, in the vendor-neutral
classes and services, and each driver implements only the instrument calls. Devices
are built from configuration entries, each with its own driver, into one flat map,
and named resources replace the single lock where a backend allows it.

## Finding a device

```python
from fibsem import utils
from fibsem.structures.settings import BeamType

microscope, settings = utils.setup_session(manufacturer="Demo")

list(microscope.devices)
# ['electron', 'ion', 'stage', 'chamber', 'manipulator', ...]

sem = microscope.devices["electron"]
assert sem is microscope.beams[BeamType.ELECTRON]
assert microscope.devices["stage"] is microscope.stage
```

`microscope.devices` is the one map of every device the microscope built, by name, in
the order they were built. It is read-only. A device the configuration switched off,
or that a backend does not have, is not in it. The typed attributes are views of the
same map:

| Attribute | Device | Name in `devices` |
| -- | -- | -- |
| `microscope.beams[BeamType.ELECTRON]` | `Beam` | `electron` |
| `microscope.beams[BeamType.ION]` | `Beam` | `ion` |
| `microscope.stage` | `Stage` | `stage` |
| `microscope.chamber_device` | `Chamber` | `chamber` |
| `microscope.devices["chamber_camera"]` | `ChamberCamera` | `chamber_camera` |
| `microscope.manipulator_device` | `Manipulator` | `manipulator` |
| `microscope.devices["sample_loader"]` | `SampleLoader` | `sample_loader` |
| `microscope.devices["gis"]`, `microscope.devices["sputter_coater"]` | `GasInjector`, `SputterCoater` | the entry's name (see [below](#the-gas-injector-and-the-sputter-coater)) |
| `microscope.fm_devices` | `FM` and its parts | `fm`, `camera`, `light_source`, `filter_set`, `objective` |

`microscope.stage_device` is an older name for `microscope.stage` and is kept as an
alias. The vendor's own stage object is private to each backend.

The device classes are in `fibsem.devices` (`Beam`, `Stage`, `Chamber`,
`ChamberCamera`, `Manipulator`, `Scanner`, `GasInjector`, `SputterCoater`),
`fibsem.devices.sample_loader`
(`SampleLoader`) and `fibsem.devices.fm` (`FM`, `Camera`, `LightSource`, `FilterSet`,
`Objective`). Each backend subclasses them in `fibsem/drivers/<driver>/devices.py`.

## Parameters

A device class declares every parameter it may have. A backend binds the ones its
hardware has. `device.parameters` lists the bound ones:

```python
sorted(sem.parameters)
# ['blanked', 'current', 'detector_brightness', ..., 'voltage', 'working_distance']

"preset" in sem.parameters    # False: the Demo has no presets
```

Reading a declared parameter the backend did not bind raises `ParameterUnavailable`,
which is an `AttributeError`, so `hasattr(sem, "preset")` is also False. Check
`in device.parameters` before using a parameter that not every instrument has.

### Reading

```python
sem.current.get_value()    # a live read from the instrument
sem.current.cached         # the last known value, with no instrument call
sem.current.value          # the same as get_value()
```

Use `get_value()` where the current value matters, such as a check before a move,
and `cached` for displays. `last_known` is the last value read or written, or `None`;
unlike `cached`, it never calls the instrument. `cached` reads live only the first time, before anything
was read or written.

### What a parameter allows

```python
sem.current.unit           # 'A'
sem.current.type           # float
sem.current.choices        # the currents the instrument offers
sem.current.limits         # a RangeLimit, or None
sem.current.settable       # False for a read-only parameter
sem.describe()["hfw"]      # all of it as plain data, for a UI or a remote client
```

These come from the instrument once, when the device connects, and are cached; reading
them makes no instrument call. They are refreshed when a parameter they depend on
changes (a beam's current choices depend on its voltage and, on a plasma FIB, its
gas). Units are SI
throughout: metres, amps, volts, seconds, radians. `limits` on a composite value such
as the stage position is one `RangeLimit` per field.

`choices` replaces `microscope.get_available_values(key, beam_type)`, which was
removed in 0.6.0.

### Writing

```python
written = sem.hfw.set_value(150e-6)   # checked, then written; returns what was written
sem.hfw.value = 150e-6                # the same, without the return value
```

`set_value` checks the value before writing it:

- a value of the wrong type raises `TypeError`;
- a value that is not one of the `choices` raises `ValueError`, unless the parameter
  is declared `nearest=True`: then a number is snapped to the nearest choice, with a
  logged warning, and read back after the write;
- a number outside the `limits` is clipped to them, with a logged warning, and the
  clipped value is what `set_value` returns;
- a read-only parameter raises `ParameterReadOnly`.

The write is then made, the value cached, and `changed` emitted. A parameter that needs
the imaging channel (on Thermo Fisher, most beam settings) claims it and selects its
beam for the write, so two threads cannot interleave a channel switch.

`write_through(value)` is the path the named methods (`set_beam_current`, ...) take.
It skips the checks above so that their callers behave as they did. Do not use it in
new code.

### Events

```python
from fibsem.structures.settings import Point

seen = []
sem.hfw.changed.connect(seen.append)                          # this parameter
sem.changed.connect(lambda name, value: seen.append(name))    # any on the device

sem.hfw.set_value(200e-6)
sem.shift.set_value(Point(0, 0))
```

`changed` fires after every change the device knows about: a `set_value`, a write
through the old API, a live read that found a different value, or a change the
backend reports from elsewhere (the vendor's own UI, another client). The value before
the change is in `parameter.previous`. `metadata_changed` fires with the new
`ParameterMetadata` when a parameter's limits or choices were refreshed. The signals
are [psygnal](https://psygnal.readthedocs.io) signals; in a Qt widget, connect them with
`connect_on_gui_thread(widget, signal, slot)` from `fibsem/ui/qt/connections.py`, which
calls the slot on the GUI thread and disconnects when the widget goes.

## Commands

A command is a method on the device:

```python
image = sem.acquire()      # with the beam's current settings
sem.blank()
sem.unblank()

sorted(sem.commands)
# ['acquire', 'auto_focus', 'autocontrast', 'blank', 'full_frame', ...]
sem.commands["blank"].available
sem.commands["acquire"].signature    # its arguments, as a string
```

`device.commands` lists every command the class has, with its signature, its
docstring, and whether it is available on this instrument right now. Check
`available` before calling a command that not every instrument has.

The beam's commands are `acquire`, `autocontrast`, `auto_focus`,
`start_live`/`stop_live` (each frame on `beam.live_frame`), `turn_on`/`turn_off`, `blank`/`unblank`,
`shift_by(dx, dy)` (a relative beam shift, clamped to the shift limits and recorded as
`beam_shifted`), and the scan modes `spot(point)`, `reduced_area(rectangle)` and
`full_frame()`. `beam.acquire(image_settings=None)` returns a `FibsemImage` with its
metadata, as the beam took it. To autocontrast first, save the file and record it, use
the imaging service's `acquire_image(settings)` (see [Imaging](#imaging));
`fibsem.acquire.acquire_image(microscope, settings)` goes to it.

### Queries

A query is a read that takes arguments and moves nothing, such as the stage's
`pose_table()` or the milling service's `estimate()`. It is a method marked `@query`,
listed in `device.queries` (and under `queries` in `describe()`) beside the commands.
Over the App Server and the device server a query runs at Watch, with no control
taken and without the hardware lock.

A command marked `@command(long=True)` runs for minutes (a mill, a tiled overview);
`commands[name].long` says so, and the App Server runs it in the background (see
[Services](#services)).

### The record

Devices and services report what they did to the microscope's `Session`
(`microscope.session`), never to the microscope itself. `session.record(kind,
payload)` puts a fact on `session.record_signal`, which the App Server writes to the
run's `events.jsonl`; `session.stamp(image)` writes the user and experiment onto an
image. The kinds include `stage_moved` (one per outermost move), `beam_shifted`,
`autofocus`, `image_acquired`, `milling`, `alignment` and `grid_loaded` /
`grid_unloaded`; `FibsemMicroscope.record_event` lists them all. A device built with no
microscope gets an empty session, which has no listeners and stamps nothing.

## The stage

```python
from fibsem.devices import StageLimitError
from fibsem.structures.settings import FibsemStagePosition

stage = microscope.stage
stage.position.get_value()     # a FibsemStagePosition, in the raw stage frame
list(stage.axes)               # ['x', 'y', 'z', 'r', 't']; a compustage has no r
stage.axes.t.limits            # radians, from the instrument
stage.axes.t.cached            # no instrument call

stage.move_relative(FibsemStagePosition(x=10e-6))
try:
    stage.move_absolute(FibsemStagePosition(x=1.0))
except StageLimitError as e:
    print(e)                   # names each axis that is out of its limits
```

The position is read-only: moves are commands. `move_absolute` and `move_relative`
check the target against each axis's limits and raise `StageLimitError` rather than
clip. Axes left `None` do not move. `home()` and `link()` are available where the
stage has them.

`microscope.move_stage_absolute` and `move_stage_relative` go to the device's moves,
so they check limits too. `microscope.safe_absolute_stage_movement` is still the move
for workflow code: it handles the order of the axes and the stage's poses, which the
device's moves do not. It and the view-corrected moves are the stage movement
service's (see [Stage movement](#stage-movement)).

`stage.position.changed` fires after every move. Each axis has its own `changed`,
which fires only when that axis moved.

## The chamber and the manipulator

```python
chamber = microscope.chamber_device
chamber.state.get_value()     # ChamberState
chamber.pressure.get_value()  # Pa, where the instrument reports it

needle = microscope.manipulator_device
needle.state.get_value()      # InsertableDeviceState
needle.named_positions()      # the named positions the driver reports
list(needle.axes)             # ["x", "y", "z"], with "r" or "t" if the arm rotates or tilts
needle.axes.x.limits          # RangeLimit, from the position limits the driver gives
```

The chamber's commands are `pump()` and `vent()`; on a microscope with no chamber
device, `microscope.pump()` and `vent()` raise rather than do nothing. The chamber
camera's one command is `acquire()`, which returns the frame as an array. The manipulator's commands are
`insert(name)`, `retract()`, `move_absolute`, `move_relative`, `move_to_offset`,
`move_corrected(dx, dy, beam_type)` (a move in a beam's view, where the driver has
one) and `stop()`. `stop` does not wait for the move it stops; a driver that cannot stop its
needle raises `NotImplementedError`. As on the stage, the arm's axes are the keys of
the per-axis limits its driver gives `position` (`metadata_position`; x, y and z
unbounded by default), and a move outside them raises `ManipulatorLimitError`.
Whether the arm rotates (`is_available("manipulator_rotation")`) comes from its
axes.

## The gas injector and the sputter coater

A gas injection system (GIS) port, or a multichem, is a `GasInjector`; the coater is
a `SputterCoater`. A microscope builds them only from a `hardware.devices` entry
(`type: gis`, `type: sputter_coater`); a second GIS port is a second `gis` entry with
its own name.

<!-- not run -->
```python
gis = microscope.devices["gis"]
gis.gas.get_value(), gis.state.get_value(), gis.temperature.get_value()  # K
gis.purge(5)          # open, wait, close, with the needle retracted
gis.insert(); gis.heater_on(); gis.open()

coater = microscope.devices["sputter_coater"]
coater.current.set_value(1.2e-7)   # A, within the driver's limits
coater.run(30)                     # seconds; grids=[n] where the coater moves to each
```

All of the GIS's parameters are read-only; its commands are `insert(position)`,
`retract()`, `heater_on(gas)`, `heater_off()`, `open()`, `close()` and
`purge(seconds)`, which refuses while the needle is in. `close()` and `retract()` are
safety commands: they still run during a Safety Halt, so a halt never leaves the valve
open or the needle in.

A deposition is a sequence of these with a wait, so it lives in the coating service,
not on the device:

<!-- not run -->
```python
coating = microscope.coating
coating.deposit(30, grid="grid-01")            # move there, insert, warm, open 30 s, close, retract, move back
coating.deposit(30, grid="grid-01", purge_seconds=5)  # purge with the needle out first
coating.purge(5)                               # the purge alone; the stage doesn't move
coating.stop()                                 # close early; a safety command too
```

`deposit` goes to the grid's GIS position: a fixed one where the instrument has it
(the Arctis), otherwise the one saved for the grid's holder slot, or for the slot the
stage is over when `grid` is None. It refuses a slot with none, a stage that didn't
arrive there (`AT_POSITION_TOLERANCE`, `AT_POSITION_ANGLE_TOLERANCE`), and an FM
objective that is in or can't be read, all before the needle goes in. A stop ends the
run as cancelled; a Safety Halt ends the valve's wait, closes it, retracts the needle
and raises `SafetyHalted`. The panel, the GIS Deposition grid task and the agent all
call `deposit`, so they share these checks; [GIS deposition](../gis-deposition.md) is
the operator's page.

The coater's `run` claims the stage as well as the
coater, because some instruments move the stage to the coater themselves, and takes
`grids` only where `coats_grids` is true. What an instrument needs around a run (the
beams on, the voltage put back) is its driver's.

## The fluorescence microscope

An FM is several devices: a `Camera`, a `LightSource`, a `FilterSet` and an
`Objective`, and an `FM` device that uses all four to acquire channels, frames and
z-stacks. The four are the FM's roles (see [Roles](#roles)), and each is also in
`microscope.devices` under its own name.

```python
import os

from fibsem import config

microscope, settings = utils.setup_session(
    config_path=os.path.join(config.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
)
fm = microscope.devices["fm"]
assert fm.camera is microscope.devices["camera"]

fm.camera.exposure_time.limits             # seconds
fm.filter_set.excitation_wavelength.choices
fm.light_source.power.set_value(0.2)       # a fraction of the source's maximum
fm.light_source.power.metadata.native_max  # what 1.0 is, where the driver knows it
sorted(fm.commands)
# ['acquire_channel', 'acquire_frame', 'acquire_z_stack', 'cancel', 'start_live', 'stop_live']
```

`microscope.fm` is the `FluorescenceMicroscope` API over these devices, local or
remote: each of its parts forwards to its device, so the two always agree. The vendor
classes live in their drivers (`DemoFluorescenceMicroscope`,
`OdemisFluorescenceMicroscope`, ...). FM acquisitions that run over time (z-stacks
at positions, focus sweeps, tiled overviews) are the imaging service's.

### The sample loader

A `SampleLoader` (`fibsem/devices/sample_loader.py`) is an autoloader's magazine. Its
parameters are read-only (`magazine`, `on_stage`, `capacity`, `exchange_time`,
`busy`), and its commands are `load(slot)`, `unload()`, `scan()` and
`set_description`. An exchange claims the `stage` resource, so nothing moves the stage
while a grid is exchanged. Workflow code goes through the sample handling service
rather than the loader (see [Sample handling](#sample-handling)).

## Roles

A role is a place on a device that another device fills. The device class declares
it with the interface the filler must have:

<!-- not run -->
```python
class FM(Device):
    camera = Role(Camera)
    light_source = Role(LightSource)
```

A builder fills the roles with `device.fill_roles(camera=..., ...)` before
`connect()`. The device uses its roles only through their interface, so it does not
matter which driver built the filler: the METEOR's FM, for example, can use a camera
served from another computer. `device.roles` lists the filled roles. A required role
left empty is an error at `connect()`, and reading an unfilled optional role raises
`RoleUnfilled`.

Roles are references between devices in the flat `microscope.devices` map, not a
tree: every device keeps its own unique name.

### Binding a role from the configuration

A beam has an optional `scanner` role (`fibsem.devices.scanner.Scanner`). Left
empty, the beam images through the vendor's scan, as it always has. Bound to a scan
generator, `beam.acquire()`, `acquire_image` and live view scan through it instead:
the beam keeps `resolution`, `dwell_time` and `hfw`, the scanner returns the frame,
and the beam builds the `FibsemImage`. The binding sits on the beam's entry:

```yaml
hardware:
  devices:
    - name: scan_generator
      type: scan_generator
      driver: demo
    - name: electron
      roles: {scanner: scan_generator}
```

Every backend (Demo, ThermoFisher, Tescan, Odemis) binds roles once all its devices are
built; an `fm` entry's bindings are not read yet, since the FM fills its own roles. The
Demo has a simulated scan generator (frames read "SG"), so a binding can be tried without
hardware, on any backend. Connecting fails
(`RoleBindingError`) for a role the device doesn't have, a device that isn't the
role's interface, a name no entry has, or bindings that form a cycle. A bound device
that is switched off (`enabled: false`) leaves the role empty, with a warning.

`Scanner` is minimal until a real unit's SDK says more: `acquire(resolution,
dwell_time)` returns one frame, and `stop()` ends a frame in flight. A driver whose
unit has limits returns them from `_dwell_time_limits()` (a `RangeLimit`, in s) and
`_resolution_limits()` (the smallest and largest `(width, height)`), and `acquire`
refuses a frame outside them with a `ValueError`. While the scanner is bound, the
beam's `dwell_time` limits are the overlap of the column's and the scanner's, and its
`resolution` choices are the ones the scanner can scan, so the beam panel and an
agent are offered only frames that work. The values themselves stay on the beam.

An image a beam acquires records the device in each role it had filled, under
`image.metadata.roles` (metadata v12): for `scanner`, the scanner's `name`, `class`,
`driver`, its parameters' cached `values` (the input, the gain) and its `facts`.
It is empty for an image from the vendor's own scan. `microscope_state` still
carries the vendor's detector either way.

One scanner can be bound to both beams, since a unit may switch columns, but it scans
for one at a time. A beam's live view holds the scanner (`Resources.hold`) for its
whole session; meanwhile the other beam's `acquire` and `start_live` are refused at
once with `ResourceBusy` ("unit is live on electron"), a 409 over the device server,
rather than interleaving its frames. The live beam's own `acquire` goes on.

## Services

A service is something the instrument does with its devices over time, such as
milling. It has the same shape as a device (parameters, commands, roles and change
events) but is not hardware, so it is not in `microscope.devices`. The microscope holds
each service as an attribute, built by its driver as devices are. One beam's own
operation is a command on the beam (imaging, the scan modes); anything that
coordinates devices or runs steps over time is a service. The base class is
`fibsem.services.Service`.

`microscope.services` maps each service the microscope built to its name (`milling`,
`stage_movement`, `spot_burn`, `sample_handling`, `imaging`, `alignment`); one the
backend didn't build is left out. Each is also an attribute (`microscope.milling`,
...). The App Server serves them as it serves devices, under `/microscope/services`: `GET
/microscope/services` describes each one's parameters and commands, `GET
/microscope/services/{service}/{parameter}` reads one, and `POST
/microscope/services/{service}/commands/{command}` runs one, behind the same token, level and
control of the microscope. `POST .../queries/{query}` runs a query, and `GET
/microscope/services/{service}/values` reads every parameter in one call. A long
command (`long=True`) answers at once with a run id, and `GET
/microscope/services/{service}/run` reports its latest run (or, with `run_id`, that
one), waiting up to a minute with `wait`. A service's `stop` needs only the token and is never refused by whoever is
in control, like a device's. Devices are served the same way under
`/microscope/devices`. [The App Server](../app-server.md) covers the levels.

### Imaging

`microscope.imaging` holds the imaging routines that step a beam over time. Its
`auto_focus(beam_type, reduced_area=None)` is the one place that chooses how to focus:
the instrument's own autofocus where the beam has one (its `auto_focus` command is
available), else the image-based sweep at the beam's field of view, which skips with a
warning on a beam whose working distance can't be set (a Tescan ion column).
`microscope.auto_focus` goes to it on every backend. `focus_sweep(beam_type, hfw=None,
settings=None, ...)` is the sweep itself (`fibsem.autofunctions.autofocus.run_auto_focus`).

The rest of imaging is here too:

- `acquire(beam_type, image_settings=None)` is the beam's frame;
  `acquire_image(settings)` is the image as a task takes one: autocontrast first when
  the settings ask, then acquire, save when `save` is set, and record
  `image_acquired`. `acquire_pair` and `acquire_pairs` (one pair per field of view) take both beams; `acquire_pair_preview` is the agent's pair with a side-by-side picture.
- `autocontrast` and `auto_brightness_contrast` (image-based), and
  `start_live`/`stop_live`.
- Long commands: `focus_stack`, `tiled_overview`, and with an FM (the service's `fm`
  role) `fm_focus_sweep` and `fm_tiled_overview`. The overviews' time estimates are
  queries.

`stop()` ends a sweep, a stack, an overview or an FM z-stack in progress from another
caller. No backend needs its own imaging code, so every backend builds the shared
class.

### Milling

`microscope.milling` is the milling service. It reaches the beams through its roles,
`ion` and, on a dual beam, `electron`:

```python
from fibsem.structures.settings import FibsemMillingSettings, FibsemRectangleSettings

microscope, settings = utils.setup_session(manufacturer="Demo")
milling = microscope.milling
ion = microscope.beams[BeamType.ION]
imaging_current = ion.current.get_value()

milling.prepare(
    FibsemMillingSettings(milling_current=2e-9),
    [FibsemRectangleSettings(width=10e-6, height=5e-6, depth=1e-6, centre_x=0, centre_y=0)],
)
milling.estimate_time()       # {"seconds": ..., "milling_current": 2e-09, "warning": None}
milling.start()               # starts, and returns
milling.state.get_value()     # MillingState.RUNNING
milling.stop()

milling.clear()
milling.restore()             # the ion beam back as the first setup found it
assert ion.current.get_value() == imaging_current
```

`setup(settings)` applies the recipe, `draw(patterns)` adds patterns, and `prepare`
does both. `start`, `pause`, `resume` and `stop` run it, `state` says where it is,
and `clear` removes the patterns. `start` returns at once and reports nothing after;
`run`, `run_stage` and `run_task` are the long commands that mill to the end, with
`progress` and a `milling` record. `stop` also ends the milling task the pattern is
part of, and raises `NothingToStop` when nothing is milling. `estimate()` and
`pattern_preview` are queries. The first `setup` saves the milling beam's preset,
voltage, current and field of view, and `restore` writes them back, so the beam ends
as milling found it on every backend.

Workflow code mills through `fibsem.milling` (milling stages, strategies and
`fibsem.milling.tasks.run_milling_task`), as before. The microscope's named milling methods (`setup_milling`,
`draw_pattern`, `start_milling`, `run_milling`, `finish_milling`, ...) go to the
service; `finish_milling` is the service's `finish`, which clears the patterns and
restores the beam. `run_milling(stop_event=None)` is the
service's `run`: it mills what is drawn with the beam conditions `setup_milling`
applied, reports `progress`, and returns when the mill ends; a set `stop_event` stops
the beam. To start a mill and return at once, use `start_milling`. With the ion column
disabled, `microscope.milling` is `None` and those methods raise, except
`stop_milling`, which does nothing.

A driver adds milling by subclassing `fibsem.services.milling.Milling` and
implementing its hooks the way its instrument mills: `_setup`, one draw hook per
shape (`_draw_rectangle`, `_draw_line`, `_draw_circle`, `_draw_bitmap`,
`_draw_polygon`; a shape without one is refused before anything is drawn), `_start`,
`_stop`, `_pause`, `_resume`, `_estimate`, `_clear` and `read_state`, and optionally
`_restore`, `_poll`, `_before_run` and `_after_run`. The driver also
applies the recipe's beam conditions, since backends use different recipe fields.
`bind_milling(MyMilling, microscope)` builds it over the microscope's beams.
`fibsem/drivers/demo/services.py` is the reference.

### Stage movement

`microscope.stage_movement` holds the moves that need more than the stage: its roles
are the `stage` and, optionally, the beams and the FM. Its commands are the
view-corrected moves (`stable_move`, `vertical_move`, `fm_stable_move`), the moves to a
place (`move_to_orientation`, `move_to_milling_angle`, `move_to_device`,
`safe_absolute_stage_movement`), and `move_absolute`/`move_relative` over the stage's
checked moves. Its queries answer what a move would do without making it
(`project_stable_move`, `target_position`, `blocked_axes`) and where the stage is
(`stage_orientation`, `current_device`, `explain_imaging_state`, ...). The stored
milling angle is its `milling_angle` parameter. The microscope's named moves
(`stable_move`, `vertical_move`, `move_to_milling_angle`, ...) go to it. A driver whose
stage moves differently subclasses `fibsem.services.stage_movement.StageMovement`, as
Tescan does.

### Spot burn

`microscope.spot_burn` burns points with the ion beam: `run(settings)` is a long
command, `stop` ends it, `estimate(settings)` is a query, and `progress` reports how
far it is. `microscope.run_spot_burn` goes to it.

### Sample handling

`microscope.sample_handling` is the holder and its grids, over the stage and, where
there is one, the sample loader (its optional `loader` role). Its commands are
`move_to_slot`, `move_to_grid`, `ensure_loaded`, `unload`, `run_inventory` and
`assign_grid`; its queries are `get_inventory`, `current` and `holder_slots`. A grid
load or unload is recorded as `grid_loaded` / `grid_unloaded`.

### Alignment

`microscope.alignment` aligns the current view to a saved reference image:
`align_to_reference(reference_path, steps, subsystem, ...)` is a long command that
shifts the beam (or moves the stage) until the two match, and `stop` ends it.
Measuring the shift between two saved images, without a microscope, is an image
tool: `fibsem.analysis.tools.ImageTools.measure_shift` (`analysis_measure_shift`).

## From get/set to devices

`microscope.get("key", beam_type)` and `microscope.set("key", value, beam_type)` were
removed in 0.6.0, with `get_available_values`, `get_available_values_cached` and
`clear_available_values_cache`. The named methods stay. Where each key went:

| Old call | Device |
| -- | -- |
| `get("current", bt)` / `set("current", v, bt)` | `microscope.beams[bt].current` |
| `get("voltage", bt)`, `"hfw"`, `"working_distance"`, `"scan_rotation"`, `"resolution"`, `"dwell_time"`, `"stigmation"`, `"shift"`, `"plasma_gas"`, `"preset"`, `"scanning_mode"` | the beam parameter of the same name |
| `"detector_type"`, `"detector_mode"`, `"detector_contrast"`, `"detector_brightness"` | the beam parameter of the same name |
| `get("blanked", bt)`, `get("on", bt)` | `beam.blanked`, `beam.on` |
| `"angular_correction_angle"`, `"angular_correction_tilt_correction"` | `beam.angular_correction`, `beam.tilt_correction` |
| `set("spot_mode", point, bt)`, `set("reduced_area", rect, bt)`, `set("full_frame", ..., bt)` | `beam.spot(point)`, `beam.reduced_area(rect)`, `beam.full_frame()` |
| `get("stage_position")`, `"stage_homed"`, `"stage_linked"` | `microscope.stage.position`, `.homed`, `.linked` |
| `set("stage_home", True)`, `set("stage_link", True)` | `microscope.stage.home()`, `.link()` |
| `get_available_values(key, bt)` | the parameter's `choices` |

A key not in the table (`beam_enabled`, `eucentric_height`, `column_tilt`, and the
`system.info` keys) was configuration, not instrument state: read
`microscope.system.electron.eucentric_height`, `microscope.system.info.model`, and so on.

## Configuring devices

Which devices a microscope builds is set in the microscope configuration, under
`hardware.devices` (configuration version 2):

```yaml
hardware:
    devices:
      - name: stage
        type: stage
        rotation_reference: 0
      - name: electron
        type: beam
        column_tilt: 0
        eucentric_height: 7.0e-3
      - name: ion
        type: beam
        column_tilt: 52
        eucentric_height: 16.5e-3
      - name: manipulator
        enabled: false
      - name: fm
        enabled: true
        driver: Odemis
        remote: 192.168.0.20:8765
```

**The list is an overlay.** A backend builds the devices its instrument always has.
An entry changes one of them, or adds one the backend cannot find by itself; a device
the file does not name is built as it would be without the entry.

Each entry has:

| Key | Meaning |
| -- | -- |
| `name` | Unique in the file, and the device's name in `microscope.devices`. Defaults to the type. A beam is named `electron` or `ion`. |
| `type` | The device type: `beam`, `stage`, `chamber`, `manipulator`, `fm`, `sample_loader`, `gis`, `sputter_coater`, or a type a plugin adds. May be left out where the name is a type (`name: fm`). |
| `enabled` | Absent: the backend's default. `false`: never built, and its driver never touches it. |
| `driver` | The driver that builds it, by its registry name. Absent: the driver for `info.manufacturer`. |
| `remote` | `<address>:<port>` of the Device Server it runs behind, for a device on another computer. Absent: the device is on this computer. |
| `required` | Whether connecting fails if the device cannot be built. Defaults to `true` for a device the file lists, since the site says it has it; `false` logs a failed build and leaves the device out. A device only the backend assumes (one the file doesn't list) is logged, left out and marked not fitted. |
| `roles` | Binds a role of this device to another entry by name (`{scanner: scan_generator}`). Every backend binds it; see [Binding a role from the configuration](#binding-a-role-from-the-configuration). |

Every other key belongs to the device or its driver (`column_tilt`, ...) and sits
beside these in the entry.

Where the stage takes a device for it to see the sample:

| Key | Meaning |
| -- | -- |
| `offset` | `{x, y}` in metres: the stage travel from the beams' point to the device. |
| `range` | `{x, y}` in metres: the half-width of the device's region around its offset. |
| `orientations` | The orientations the device images in; the first is the default. Each item is a name (`SEM`, `FIB`, `MILLING`, `FM`), or `{name: FM, r, t}` (degrees) for an FM objective at its own angle. Only FM states its own r and t; the others follow from the instrument. Absent: the device type's default. |

An `fm` entry whose offset is more than 1 mm from the beams in x or y (an objective
beside them, such as a METEOR) must state `range`, `orientations` and
`objective_blocked_axes` (the axes an absolute move holds with the objective in; a
METEOR's is `[t]`). The camera's tilt is worked out: face on to the sample in an FM
orientation with its own r and t, parallel to the ion column in the FIB orientation,
looking up from below on a stage that turns the grid over. `camera_tilt` beside an FM
orientation with its own r and t is refused. The gateway's Configurations page has a Fluorescence microscope tab
for these keys, which shows where each value comes from.

Keys no longer read are refused, naming the one to write: `origin` (write `offset`),
`pose` and `orientation` (`orientations: [{name: FM, r, t}]`),
`available_orientations` (`orientations`), and `driver: remote` with `address` and
`port` (`remote: <address>:<port>`, beside the device's own `driver`).

Version 1 files, with one block per device under `hardware:`, still load, and are
written back as version 2 when the configuration is saved.

## Adding a device to your microscope

Which case your device is decides what you write. Each example is a working driver in
[fibsem-plugin-example](https://github.com/fibsem-os/fibsem-plugin-example), on the
microscope's own computer, and its
[examples/devices-configuration.yaml](https://github.com/fibsem-os/fibsem-plugin-example/blob/main/examples/devices-configuration.yaml) adds all three
to the Demo microscope, so they run with no hardware.

| Your device | What you write | Example |
| -- | -- | -- |
| One the microscope's own driver already builds (a beam, the stage, the manipulator) | An entry in the configuration only ([Configuring devices](#configuring-devices)) | |
| A new kind of device with settings only | A device class, its builder and a driver record ([Adding a device type](#adding-a-device-type), [Adding a driver](#adding-a-driver)) | `lamp/` |
| A new kind of device with commands | The same, plus commands, a `DeviceFault` on a refusal, hardware check steps and a guided setup | `knife/` |
| A type fibsemOS already has, on its own controller | A device implementing that type's interface, bound to a role if it fills one ([Roles](#roles)) | `scanner/` |
| A device plugged into another computer | Any of the above, served by a device server and given `remote: <address>:<port>` ([Devices on another computer](#devices-on-another-computer)) | `scanner/remote.py` |

Its README gives the steps in order, from wrapping the vendor's library to checking
the device in the application.

## Adding a device type

A device class declares its parameters and commands. A driver implements each
parameter with methods named after it, which `connect()` binds (the plugin example's
`knife/` is this device as a working driver):

```python
from fibsem.devices import Device, DeviceParameter, ParameterMetadata, command
from fibsem.structures.params import RangeLimit


class Knife(Device):
    """A device type a plugin adds."""

    angle = DeviceParameter(float, unit="rad")

    def __init__(self, name, parent=None):
        super().__init__(name, parent)
        self._angle = 0.0    # stands in for the vendor connection

    def read_angle(self):
        return self._angle

    def write_angle(self, value):
        self._angle = value

    def metadata_angle(self):
        return ParameterMetadata(limits=RangeLimit(min=0.0, max=0.5))

    @command
    def cut(self) -> None:
        """Make one cut."""


knife = Knife("knife").connect()
knife.angle.set_value(1.0)    # clipped to 0.5, with a warning
assert knife.angle.cached == 0.5
```

For each declared parameter, a device subclass may define:

- `read_<name>()`: required for the parameter to exist on this device;
- `write_<name>(value)`: without it, the parameter is read-only;
- `metadata_<name>()`: the limits, choices and settable flag the instrument reports;
- `available_<name>()`: False leaves the parameter out on this instance.

A method named after a parameter the class does not declare is an error when the
class is defined, so a typo cannot silently hide a parameter. A subclass may not
change a declared parameter's type or unit: what differs between backends goes in the
metadata. `needs_channel` names the parameters whose reads and writes claim the
imaging channel. The vendor-neutral classes live in `fibsem/devices/` and never import
a driver; each driver's classes live in `fibsem/drivers/<driver>/devices.py`.

A plugin imports only from `fibsem.devices` (`Device`, `DeviceParameter`,
`ParameterMetadata`, `Display`, `Role`, `command`, `query`, `Resources`, and the
interfaces such as `Scanner`) and `fibsem.drivers.registry`; the submodules may move.
A parameter's `Display` crosses to clients in its description (`describe()`, and the
device server's `GET /devices`), so an agent shows it as a form does.

A `DeviceParameter` is a `fibsem.structures.params.Parameter` (type, SI unit, SI limits,
choices, doc, `Display`) with the binding to the hardware added. A dataclass field
declares the same `Parameter` with `param(default, ...)` and reads it back as
`Config.params.name`, so a form, a description and the
JSON Schema of a command's arguments (`fibsem.schema`, the `arguments` of each command
in `GET /devices`) read a device parameter and a recipe field the same way. A field
bound to a device parameter names it as `device_parameter="beam.current"`.

## Adding a driver

A driver is a `DriverEntry` in the registry (`fibsem/drivers/registry.py`). Its
`devices` map says how it builds each device type from a configuration entry:

<!-- not run -->
```python
from fibsem.drivers.registry import DeviceBuilder, DriverEntry


def build_knife(entry, context):
    """Build the device an entry names. entry is a DeviceEntry; its own keys are in
    entry.options. context.microscope is the microscope being connected, and
    context.built the devices built before this one."""
    knife = Knife(entry.name, context.microscope)
    return knife.connect()


def driver():
    return DriverEntry(
        manufacturer="KnifeCo",
        devices={"knife": DeviceBuilder("my_plugin.devices:build_knife")},
    )
```

A package outside fibsemOS registers `driver` through the `fibsem.drivers` entry
point (see [Plugins](extending.md#plugins)), or calls
`fibsem.drivers.registry.register_driver(driver())` at run time. A configuration
then adds the device with an entry naming the driver:

```yaml
      - name: knife
        type: knife
        driver: KnifeCo
```

The builder is imported only when an entry needs it. A builder that raises fails the
connect, since the file lists the device, unless the entry says `required: false`;
then the device is left out. An entry naming a driver nothing is registered as (its
plugin is not installed in this environment, or a typo) fails the same way, and the
message lists the drivers that are installed.

When the instrument refuses (the controller is offline, a value is outside what the
unit can do), a driver raises `fibsem.devices.DeviceFault`, or its own subclass of
it, naming the device: `raise DeviceFault("controller offline", device=self.name)`.
A bad argument is still a `ValueError`. The device server answers a fault as 502 and
a remote copy raises it again, so a refusal from the hardware is told apart from a
fault in fibsem.

A driver that mills with settings of its own declares them as a
`DriverMillingSettings` subclass, names it in `DriverEntry.milling_settings`
(`"my_plugin.settings:KnifeMillingSettings"`, in a module that imports only
`fibsem.structures`) and sets it as its milling service's `settings_class`. A recipe
keeps them in its `driver` block under the driver's name:

```yaml
milling:
    hfw: 8.0e-05
    driver:
        Tescan: {preset: 30 keV; 1 nA, spacing: 1.0}
```

The service reads its block with `own_settings(settings)`, and `supported_settings`
lists the fields by their path (`driver.Tescan.preset`), so the milling form and a
patch reach them. A block for a driver that isn't installed is kept and saved back
unchanged.
`BuildContext.shared` is scratch space the builders of one connect share, such as one
connection per address. Each device built from an entry records its driver's
registry name in `device.driver`, which the device server's description carries.

When the microscope disconnects, each device's `disconnect()` is called, in reverse
build order. A device that holds its
own controller connection overrides it to close that connection. A connection that
several entries share belongs to no one device, so its builder registers the close
with `context.on_disconnect(connection.close)`. These run after the devices, and the
driver's own client is closed last. One that raises is logged, and the rest still
run. A whole-microscope driver puts its client's close in `_disconnect`, not
`disconnect`.

The application shows a plugin's device with nothing written for it. The
configuration window's Instrument tab lists every device the microscope built, with
its driver, type and the roles it filled, and every configured device that failed to
build, with why; a beam whose configured scanner failed says it fell back to the
vendor scan. Its Devices tab draws any device from what it describes about itself
(`fibsem.ui.widgets.device_panel`): each parameter as a control from its `Display`,
limits and choices, written on edit and kept current through `changed`; each command
that needs no arguments as a button, run after the user confirms; and its `facts`.

`fibsem-cli hardware-check` checks every device the App Server's microscope built, a plugin's too,
through `Device.hardware_check(report, level)`. By default that is the `READ` step:
every parameter read and checked against its own limits and choices. A driver adds
steps for `SETTINGS` and `ACQUIRE` by overriding it, calling `super()` first, and
putting each step in `report.step(...)`; `check_round_trip` changes a setting, reads
it back and puts it back. No step may move anything, and each puts back what it
changes. The fake scanner in
[fibsem-plugin-example](https://github.com/fibsem-os/fibsem-plugin-example) checks its gain and scans one small frame.

A driver like this one, that only builds devices, has no `microscope_class`. It is
never offered as a manufacturer, and connecting with it as `info.manufacturer` is
refused. Its name matches a `driver:` in any case (`knifeco` finds `KnifeCo`).

Such a driver declares the keys its entry takes, and offers the device in the guided
setup, with a `SetupDevice` (`fibsem/drivers/setup.py`) named by `setup`:

<!-- not run -->
```python
from fibsem.drivers.setup import SetupDevice, SetupKey

KNIFE = SetupDevice(
    type="knife",
    label="KnifeCo knife",
    summary="A knife on its own controller.",
    name="knife",
    keys=(SetupKey("address", "127.0.0.1", "Address"), SetupKey("speed", 1.0)),
    role=None,  # or ("electron", "scanner") for a role it usually fills
)

# DriverEntry(..., setup="my_plugin.setup:KNIFE")
```

Building an entry checks its keys against these first: an unknown key, or a value of
another type than the key's default, fails the build with the key named, and the
builder gets `entry.options` with every default filled in. The guided setup shows an
"Other devices" step when an installed driver offers one, with a checkbox per device
and its keys, and writes each one ticked as a `hardware.devices` entry. A device with
a `role` gets its own checkbox, ticked, to bind it on that entry. A driver offering
several devices names a tuple of them.

A driver for a whole microscope also names its `FibsemMicroscope` subclass in
`microscope_class`. [Supporting a microscope](extending.md#supporting-a-microscope)
covers that.

### What a stage and a beam promise

Code above the devices (services, workflows, the agent) relies on these, whatever
the instrument. `tests/test_device_rules.py` checks each one against every driver
with a fake SDK (`tests/fixtures/fake_drivers.py`), so a driver joins by adding its
fake there. A driver that breaks a rule lists it in its fake's `known_gaps`, with
the reason; the test then runs as a strict xfail, and fails once the gap is fixed.

The stage:

- Every axis has finite limits read from the instrument, and the stage reads inside
  them (`test_the_stage_has_limits_and_is_inside_them`).
- `move_absolute` and `move_relative` return where the stage is after the move, read
  back from the instrument, never the target
  (`test_a_move_returns_where_the_stage_reads`). The move has finished when they
  return (`test_a_move_arrives`).
- An axis left `None` does not move (`test_axes_left_none_stay_put`).
- A target outside the limits raises `StageLimitError` and nothing moves
  (`test_a_move_outside_the_limits_is_refused_and_moves_nothing`).
- `position.changed` fires once for a move, and an axis's `changed` only when that
  axis moved (`test_a_move_says_so_once`).

A beam:

- A parameter is bound only where the instrument has it, so a bound parameter never
  reads `None` (`test_a_parameter_the_beam_has_reads_a_value`).
- What a settable parameter reads is inside its limits, and one of its choices where
  it lists them (`test_a_reading_is_one_the_parameter_allows`).
- A value written with `set_value` reads back, within the step the instrument sets
  it to (`test_a_written_value_reads_back`). A driver whose instrument rounds a
  value lists the step in its fake's `tolerances`.
- A write to one beam leaves the other alone
  (`test_a_write_to_one_beam_leaves_the_other_alone`).
- A read-only parameter refuses a write (`test_a_read_only_parameter_refuses_a_write`).
- Each state has its own command: `turn_on` and `turn_off`, `blank` and `unblank`.
  Repeating one changes nothing, so there are no toggles
  (`test_switches_are_two_commands_not_a_toggle`).

The gaps today: the Tescan driver does not read the stage's limits, its stigmation
reads `None` until an image is taken, and its preset until one is set. The JEOL SEM's `on` reads the gun valve but writes the high
tension, and its detector type reads back as the one the view layout puts in. The
ThermoFisher and Odemis drivers have no whole-microscope fake yet, so the Demo stands
in for them.

## Devices on another computer

A device server makes devices on one computer available to the microscope on
another, as the METEOR's FM is on the computer that drives the beams:

```bash
fibsem-device-server --config ~/.fibsem/device-server.yaml
```

The file lists what to serve as `hardware.devices` entries, each built by its own
driver; an `fm` entry is served as the FM's parts. Its `server:` block says where to
listen, `127.0.0.1` by default: its own computer only, reached through an SSH tunnel,
or over a private cable at its address on that link. Not `0.0.0.0`: that listens on
every network and nothing is encrypted ([Setting up a Delmic METEOR](../meteor.md)). An entry
the server can't serve (a remote one, or an `fm` entry stating keys the host's entry
owns, such as `offset`) is refused at start-up.

On the microscope's computer, the `fm` entry gives the server as
`remote: <address>:<port>`, as in the example under
[Configuring devices](#configuring-devices). Where a device runs and which driver makes
it are two separate keys: `driver` still names the device's own driver (the one the
server builds it with), and a warning says so when the server's is another. The FM's devices are then built from what
the server has, backed by HTTP (`fibsem/drivers/remote/devices.py`), and parameters,
metadata and commands behave as they do locally. Beams, the stage, the chamber, the
manipulator and the FM's parts can each be an entry with `remote:`; a stage,
chamber or manipulator entry keeps its type's name. Moves, pumping and venting run on
the server, which checks a stage move against the limits as well. What a device says
about itself beyond its parameters (the stage's frame, shuttle and the device each
pose is at, the needle's axes and named positions) crosses as the device's `facts()`;
a remote stage asks the server for its poses (`pose_table`).
`python -m fibsem.server.devices --serve stage chamber manipulator` serves the Demo's,
to try it. `connect_remote_beams` in the same module connects to served beams from a
script. `get_value()` raises `RemoteDeviceUnreachable` when the server cannot
be reached, rather than return a stale value, and `cached` is kept current by the
server's event stream. A refusal keeps its type across the wire (`ValueError`,
`ParameterReadOnly`, `DeviceFault`, ...); any other error on the server answers 500
with the same `error_type` and `message`, its traceback in the server's log. `fibsem/server/devices.py` documents the server's endpoints.
[Setting up a Delmic METEOR](../meteor.md) covers the whole setup.

A scan generator can be remote too (`RemoteScanner`): a frame is scanned on the server
and comes back as the array, and its limits travel in its facts, so a beam bound to it
narrows to them as it would to a local one. A plugin driver's device carries more than
its type's interface, so a served device names its `driver` and `type`, and the
coordinator makes it with the class the driver's `DriverEntry.remote_devices` names
for that type, when the plugin is installed there too:

<!-- not run -->
```python
DriverEntry(
    manufacturer="FakeScan",
    devices={"scan_generator": DeviceBuilder("fibsem_plugin_example.scanner.devices:build_fake_scanner")},
    remote_devices={"scan_generator": "fibsem_plugin_example.scanner.remote:RemoteFakeScanner"},
)
```

The remote class mixes `RemoteDevice` (or the type's remote class) into a class that
declares the device's parameters and commands, shared with the local device so the two
can't drift: `class RemoteFakeScanner(RemoteScanner, FakeScanUnit)`. A command of the
driver's own runs on the server through `call_command`. Without the plugin on the
coordinator, the entry is the type's interface class, with a warning naming what is not
available; a type fibsem has no interface for is then not built.
The fake scanner in [fibsem-plugin-example](https://github.com/fibsem-os/fibsem-plugin-example) does both.

On the unit's computer, `fibsem-device-server --config devices.yaml` serves
what the file's `hardware.devices` lists, in the same shape as a microscope
configuration, so an entry copies across:

```yaml
hardware:
  devices:
    - name: fake_scanner
      type: scan_generator
      driver: FakeScan
```

Each entry is built by its own driver with no microscope (`BuildContext.microscope` is
`None`), so a builder must not need one; what it registers with `on_disconnect` runs
when the server stops. Roles are not bound on the server: the coordinator binds them.

Every route and stream needs a token: the one the server keeps for its install
(`~/.fibsem/device-server-token.json`, made on first start), which a client on the
same computer reads by itself, or one paired by command: `--pair` prints a code, and
`fibsem-cli pair-device ADDRESS:PORT CODE` on the other computer keeps the token for
every later connect. With a gateway on both computers, Pair on the microscope
computer's gateway asks instead (`POST /pair/ask`, unauthenticated, passed on to the
gateway on the server's computer, where the operator allows it), so no code is copied.
A remote entry names only where the server is. Keep the server
on the microscope's private network all the same: the traffic is not encrypted.

### A service on the device computer

Work that uses only the devices of one device computer can run there, next to the hardware,
as a service: a scan, an approach, an autofocus of its own. The driver that builds the
devices says which services it builds over them:

<!-- not run -->
```python
DriverEntry(
    manufacturer="FakeScan",
    devices={"scan_generator": DeviceBuilder("my_plugin.devices:build_scanner")},
    services={"line_scan": ServiceBuilder("my_plugin.services:build_line_scan")},
)
```

<!-- not run -->
```python
def build_line_scan(devices):
    scanner = devices.get("fake_scanner")
    if scanner is None:
        return None            # its devices are not in this file: no service
    service = LineScan()       # a fibsem.services.core.Service
    service.fill_roles(scanner=scanner)
    return service.connect()
```

The builder is called once with every device the file built, by name. The Device
Server serves what it returns under `/services`, with the same routes as a device, so
the service describes its own parameters, commands and queries. Nothing is added to
the file.

The App Server that reaches the Device Server through a `remote:` entry takes these
services on as its own when it connects: they are listed in `microscope.services` and
served under `/microscope/services` with its other services, behind the same level
and lock. No code for them is needed on the microscope computer. A name the microscope
already has (`milling`, say) is left out with a warning.

### Safety Halt and lost contact between the two computers

A Safety Halt on the App Server refuses new writes and commands to a remote device
and to a service taken from a Device Server, before anything is sent; reads, stops
and the commands the server lists as safety commands still go. A remote device keeps
its own locks, so it never waits for the microscope's.

The two computers also keep their halts in step. Every device and service of a
Device Server shares one Safety Halt, and the App Server calls its `POST /contact`
every two seconds:

- **A halt on the App Server halts the Device Server.** It is sent at once, from the
  link's own thread, so setting it never waits for a Device Server; one that is
  answering has it within a moment. The Device Server then refuses writes and
  commands from anyone, a program calling it directly included, and calls `stop`,
  `cancel` and `stop_live` on every part that has one. It lifts there a moment after
  the App Server's halt is cleared. The Device Server keeps the halt for the computer
  that sent it, known by the token it paired with: another paired computer saying it
  is not halted lifts nothing, and a halt whose computer never calls again stands
  until the Device Server is restarted. The reason shown on the Device Server says
  so: clear it on the App Server, or restart the Device Server if that computer is
  not coming back.
- **A halt set on the Device Server halts the instrument.** A service there sets it
  (`self.safety_halt.set(reason, clear_command)`); the App Server sees it within two
  seconds and halts with the reason and the Device Server's address, which halts its
  other Device Servers too. It is cleared where it was set, by its clear command, and
  the App Server's copy lifts with it.
- **Both halted.** Each side keeps its own halt first and remembers the other's.
  Whose a halt is goes by who set it, not by its words. When one side's own halt is
  cleared while the other is still halted, the other's is applied at once, with no
  call in between, so neither computer runs while the other is halted.
- **After a dropped connection** the next call compares both sides, so a halt is
  never missed because a message was.

The same calls tell the Device Server that the App Server is there. A device or
service says what happens to its running work when they stop:

<!-- not run -->
```python
class Approach(Service):
    stop_on_lost_contact = True     # stop after the server's time; 5.0 for five seconds
```

`False`, the default, carries on. The server's time is 60 seconds, or
`server: {contact_timeout_s: 120}` in the Device Server's file; a part can name a
shorter time, never a longer one. Losing contact sets no halt, and nothing is stopped
on a Device Server no App Server has called. `/health` says what happened in `halted`
and `lost_contact`.

This is software, and only as good as each part's own `stop`. It is not an interlock.
An App Server connected to a Device Server too old to have `/contact` says so in its
log and works as before.

Keep to the rule: a service on a device computer uses that computer's devices and nothing else.
Work that also needs the microscope's devices, or decides when something may move,
is a service of the microscope.

Not yet: a parameter of such a service is not read on the microscope computer (its commands
and queries are), and a Device Server that comes up after the App Server connected
has its services picked up at the next connect.

### Over the App Server

`fibsem.client.FibsemClient` reaches a microscope's devices and services through the
App Server, with its token, by name and from the server's own descriptions:

<!-- not run -->
```python
from fibsem.client import FibsemClient

with FibsemClient("http://localhost:8010", "...") as client:  # the gateway
    client.devices["ion"].get("current")         # a live read through the App Server
    client.services["milling"].estimate_time()
```

Values and results are read as the types the server declares. `client.follow()` opens
the App Server's `WS /microscope/events`, and from then on each device and service
signals a change whoever made it: `changed`, `metadata_changed`, and `signalled` for a
service's `remote_signals`.

The remote driver's devices also work over the App Server's `/microscope` routes, its
events keeping `cached` current: `DeviceClient(host, port, token=..., root="/microscope")`.
