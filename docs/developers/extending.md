# Extending fibsemOS

fibsemOS has four supported extension points, listed here in increasing
order of integration: a script, a plugin, a workflow task, and a microscope
backend. Each section describes the interface, the reference implementation,
and the constraints that are not obvious from the code. Other approaches are
possible; open an issue before relying on internals that are not listed
here.

## Choosing a route

| Goal | Mechanism | Where it runs |
| -- | -- | -- |
| Read or modify experiment data, offline | A Python script using `Experiment.load()` | Anywhere; no application |
| Drive the microscope for an acquisition sweep or a one-off procedure | A Python script using `utils.setup_session()` | Anywhere; no application |
| Run a procedure against the experiment the application has open | A user script in the scripts folder, run from **Tools → Scripts** | Inside the application |
| Add a milling pattern, a milling strategy or a workflow task that others can install | A plugin package with entry points | Inside the application, discovered at start |
| Add a step to the AutoLamella workflow with supervision and history | A workflow task (as a plugin, or in the repository) | Inside the workflow queue |
| Support an instrument fibsemOS does not drive yet | A `FibsemMicroscope` implementation | The library; everything else is built on it |

## Scripts

### Against the library

```python
from fibsem import utils, acquire
from fibsem.structures.settings import BeamType, ImageSettings

microscope, settings = utils.setup_session(manufacturer="Demo")
image = acquire.acquire_image(
    microscope, ImageSettings(hfw=80e-6, beam_type=BeamType.ION)
)
```

`setup_session()` connects using a configuration file (the shipped Demo
configuration by default) and returns the microscope and its settings. The
microscope's services (`microscope.imaging`, `microscope.stage_movement`,
`microscope.milling`, `microscope.alignment`, ...) and the `fibsem.acquire` and
`fibsem.milling` modules provide the higher-level operations, and every
`FibsemMicroscope` method is available directly. The microscope's beams, stage and other hardware are devices
(`microscope.devices`), whose parameters describe their own limits and choices;
[Devices](devices.md) covers them (the string-key `microscope.get("key")` and
`microscope.set(...)` were removed in 0.6.0). Use `acquire.acquire_image(microscope, settings)` rather than the
microscope's own `acquire_image`: the method returns the raw frame and
ignores `save=True`; the module function goes to the imaging service's
`acquire_image`, which autocontrasts when the settings ask, saves the file and
records it.

`Experiment.load()` gives access to an experiment's lamellae, their history
and the summary dataframes. [SCRIPTING.md](../../SCRIPTING.md) covers this
in full; its example scripts under `examples/app_scripts/` are executed by the test
suite.

### Inside the application

AutoLamella can run a `.py` file from the scripts folder against the open
experiment, from **Tools → Scripts → Manage scripts…**. A script is one
module-level function:

```python
"""Export the experiment summary to CSV."""  # the first line becomes the tooltip


def run(ctx):
    out = ctx.path / "summary.csv"
    ctx.experiment.experiment_summary_dataframe().to_csv(out, index=False)
    return out
```

`ctx` is a `ScriptContext` (`fibsem/applications/autolamella/scripting.py`)
carrying the experiment, its path, a logger and, if the script declares
`uses_microscope = True`, the microscope. Declaring `writes = True` saves
the experiment afterwards. Return values are displayed: a string as a
notification, a DataFrame as a table, a path by opening its folder. Use
`ctx` rather than the UI object; the UI's internals change between
versions, and its `experiment` attribute is replaced on load, so a cached
reference becomes stale without error.

Microscope scripts run on a background thread, must not modify
`ctx.experiment`, and must call `ctx.raise_if_cancelled()` between steps for
Stop to take effect. Nothing validates what a script does to the hardware.
The [Running scripts from the GUI](../../SCRIPTING.md#running-scripts-from-the-gui)
and [Microscope scripts](../../SCRIPTING.md#microscope-scripts) sections give
the full contract; `examples/app_scripts/` contains three working examples.

## Plugins

fibsemOS loads eight entry-point groups: `fibsem.milling.patterns`,
`fibsem.milling.strategies`, `fibsem.milling.monitors`, `fibsem.autolamella.tasks`,
`fibsem.grid.tasks`, `fibsem.drivers`, `fibsem.agent` and `fibsem.inference.backends`
([Model inference](../model-inference.md#another-backend)). A plugin is a Python package
that declares one or more of these in its `pyproject.toml` and is installed into
the same environment as fibsemOS. No registration calls or files in the
fibsem tree are needed; the application discovers it on the next start.

The [fibsem-plugin-example](https://github.com/fibsem-os/fibsem-plugin-example)
repository is a template covering patterns, strategies, tasks and drivers (a
scanner, a knife and a lamp). It includes tests that
check the contract, a CI workflow that installs against fibsemOS `main` so
breaking changes are detected early, and a README describing how to rename
it. Its "When nothing shows up" section covers the diagnostic steps.

Each group contributes one kind of object:

- **A pattern** (`fibsem.milling.patterns`): a subclass of `BasePattern` from
  `fibsem.milling.patterning.base` whose `define()` returns the shapes
  to mill. It appears in the pattern list of every milling stage.
- **A strategy** (`fibsem.milling.strategies`): how a pattern is milled, for example
  in N passes. It appears in the strategy list of every stage.
- **A monitor** (`fibsem.milling.monitors`): a `MillingMonitor` from
  `fibsem.milling.monitors` that runs during each mill step of a stage that
  lists it in `monitors`: it reports readings, pauses the mill to act, or ends
  the step. A live monitor, which reads frames while the pattern mills
  (`MillingStreamMonitor`), names the `view` it needs.
- **A task** (`fibsem.autolamella.tasks`): an `AutoLamellaTask` with its
  configuration class, as described in the next section. It appears in the
  Add Task dialog.
- **A grid task** (`fibsem.grid.tasks`): a `GridTask` with its configuration
  class, run on a whole grid. It appears in the grid protocol.
- **A microscope driver** (`fibsem.drivers`): a function returning a
  `DriverEntry` (`fibsem/drivers/registry.py`) that names a
  `FibsemMicroscope` subclass, its manufacturer, its defaults, and how it
  builds each type of device. A configuration naming that manufacturer
  connects through it, and a `hardware.devices` entry naming it as its
  `driver` is built by it. A driver can also build devices only, with no
  microscope class, such as a manipulator on its own controller.
  [Adding a driver](devices.md#adding-a-driver) shows one that adds a device type;
  a plugin's device can also be served from another computer and checked from the
  application, as [Devices on another computer](devices.md#devices-on-another-computer)
  describes (the fake scanner in
  [fibsem-plugin-example](https://github.com/fibsem-os/fibsem-plugin-example) does it end to end).
- **The agent's words for an instrument** (`fibsem.agent`): a path, or a
  function returning one, to a folder holding `.claude/` laid out as the
  repository's: an instrument kind in `.claude/fibsem-agent/instruments/<kind>/`
  (`prompt.md`, `intake.md`, `reread.md`, and `devices.yaml` listing its
  `devices:` and `services:` by name, so the agent is offered the tools on
  them), its playbooks in
  `.claude/fibsem-agent/playbooks/` and their skills in `.claude/skills/`. The
  agent finds them after what fibsemOS ships, so a plugin adds an instrument
  kind for a lab's own instrument but never replaces a shipped one. A
  playbook for another kind than `fibsem` names its own MCP servers (`mcp:`);
  one with no instrument at all sets `instrument: none` and runs through an
  Agent Server: start `fibsem-agent-server`, then `fibsem-agent --host`. The Agent Server
  makes its own tokens and writes a discovery file, as the App Server does, so
  the agent finds it and asks to connect; the operator allows it on the Agent Server's
  Agent page (`/ui/agent`). `fibsem-agent-server --data <folder>` also serves
  the image tools (`analysis_*`) and file reads (`experiment_list_files`,
  `experiment_read_file`) over that folder, read only, for an agent that
  reviews saved data with no instrument.

When a built-in, a runtime registration and a plugin claim the same name, the
built-in is used, then the runtime registration, then the plugin.

Two constraints on loading. Neither produces an error when violated, so the
example's tests check them:

1. **A plugin that fails to import is absent.** The application starts
   without it and the class does not appear in the list. The reason is
   recorded in the log and in the Plugins panel (**Tools → Plugins…**, or
   `fibsem-cli plugins`), which lists every declared entry point and its
   outcome, including entry points shadowed by a built-in of the same name.
   `fibsem/plugins/loader.py` is the loader and documents the records it
   keeps.
2. **Changes to `pyproject.toml` take effect only after reinstalling.**
   Entry points are read from the installed metadata, so run
   `pip install -e .` again after editing them. Changes to Python files need
   no reinstall.

A field declares a `Parameter` (from `fibsem.structures.params`), the same shape a
device parameter is: its SI `unit`, its `limits` in SI, its `choices`, a `doc`,
and a `Display` for how a form shows it (label, scale, step, decimals). Declare
the field as `width: float = param(10e-6, unit="m", doc=...)`; a misspelled key
is refused when the module is imported. The value stays plain (`config.width` is
the float); `config.params.width` is its Parameter, and `Config.describe()` is the
whole config as a JSON Schema.
Distances are stored in metres and shown in µm: a distance field without a
display scale renders as `0.000 m`. Declare distance fields with
`distance_param(label, doc)` from `fibsem.milling.properties`, as the built-in
patterns do; the example's tests check this as well.

## Workflow tasks

A task is one step applied to one lamella. Subclass `AutoLamellaTask`
(`fibsem/applications/autolamella/workflows/tasks/base.py`) with a matching
`AutoLamellaTaskConfig`, and add it to `BUILTIN_TASKS` in the repository or
declare it as a `fibsem.autolamella.tasks` entry point from a plugin.
`fiducial.py` is a representative task module of moderate complexity.

`AutoLamellaTask` is a `SiteTask` (`fibsem/workflows/site_task.py`): a task
at a site with poses, a point of interest and an alignment area. The site tasks
in `fibsem/workflows/site_tasks/` (reference image, Mill and spot burn) use
nothing more than that, and AutoLamella and volume both run them.

Four contracts:

- **Override `_run()`, not `run()`.** `run()` is the lifecycle wrapper: it
  calls `pre_task()`, the hooks, `_run()` and `post_task()`. Overriding
  `run()` loses the task's state, its history entry and every hook, without
  an error.
- **Proposals go through `self.ask()`** (`fibsem/workflows/proposals.py`).
  Declare the kinds the task asks in `asks`, and ask with the proposed
  values; supervised, the run holds until the proposal is decided. Do not
  access widgets from the workflow thread. This is what lets the operator
  and a remote agent decide the same proposal, and why supervised and
  unsupervised runs share one code path.
- **Record outputs** on the task's history entry (`task_state.outputs`,
  mapping role to files), and write images under `lamella.path`. The History
  tab and the reports read from there; unrecorded files are not shown,
  and files written elsewhere are lost when the experiment is copied off
  the microscope.
- **Cancellation is cooperative.** Stop sets an event. A task that does not
  call `self._check_for_abort()`, or a strategy that does not check
  `stop_event`, cannot be stopped.

`task_type` is written into protocol files and is therefore permanent:
renaming it orphans every protocol that names it. Configuration classes are
serialised into the protocol as well, so they should contain only plain
types that round-trip through YAML.

## Supporting a microscope

A backend is two parts: a `FibsemMicroscope` subclass (`fibsem/microscope.py`),
the coordinator covering acquisition, movement, milling and state, and the
devices it builds, one class per device type in
`fibsem/drivers/<driver>/devices.py` (a `Beam`, a `Stage`, a `Chamber`, ...).
Once a backend implements both and is registered, the workflows, UI and server
work unchanged.

- **Devices.** Subclass the vendor-neutral classes in `fibsem/devices/` and
  implement each parameter as `read_<name>`/`write_<name>`/`metadata_<name>`
  methods, as [Adding a device type](devices.md#adding-a-device-type)
  describes. `fibsem/drivers/demo/devices.py` is the reference. The driver's
  `DriverEntry.devices` maps each device type to its build function, and the
  microscope class builds its devices from the configuration's
  `hardware.devices` entries with `fibsem.devices.entries`
  (`resolve_system_devices`, then `build_device_entries`), as
  `DemoMicroscope._build_devices` does. The named methods read and write the
  devices; a parameter a device lacks reads None and a write to it does nothing.
- **Services.** The vendor-neutral services (`fibsem/services/`) are built over
  the devices, so a new backend gets imaging, stage movement, sample handling and
  alignment unchanged. Milling and spot burn need the instrument's own calls: the
  driver subclasses `Milling` and `SpotBurn` in its `services.py` and binds them
  at connect (`bind_demo_milling`, `bind_demo_spot_burn` in
  `fibsem/drivers/demo/services.py`); a driver whose stage moves differently
  subclasses `StageMovement`. [Services](devices.md#services) lists their hooks.

- **Reference implementations.** `DemoMicroscope` in
  `fibsem/drivers/demo/microscope.py` is the complete, hardware-free
  reference. `fibsem/drivers/tescan/microscope.py` shows a vendor SDK behind the
  same interface. `fibsem/drivers/zeiss/` is an empty placeholder awaiting a
  SerialFIB migration; a Zeiss backend should be built there rather than in
  a new package.
- **Registration.** Implementing the class is not sufficient. A driver is
  a `DriverEntry` in the registry (`fibsem/drivers/registry.py`): a
  module-level `DRIVER` record listed in `_BUILT_IN` for a backend in the
  fibsem tree, or a `fibsem.drivers` entry point for one in its own package.
  The record names the driver (`manufacturer`), the other spellings it
  accepts (`aliases`) and the port it connects on (`port`), and the
  microscope class sets the same name as its
  `driver_name`. A manufacturer without one raises `NotImplementedError` at
  connection time, not at import. To be offered by the first-run wizard,
  the record names a `DriverSetup` (`setup`, see `fibsem/drivers/setup.py`):
  its label, its vendor package, the device values every instrument of the
  driver has (`devices`, such as each column's `column_tilt`, written in the
  configuration file's layout), and a `SetupModel` per instrument.
- **Configuration.** Instruments are described by a YAML file. The shipped
  ones are in `fibsem/config/`; the setup wizard writes a new one to
  `~/.fibsem/config/`. For a manufacturer it
  does not know, start from a Demo configuration and edit it. The devices
  are listed under `hardware.devices`; see
  [Configuring devices](devices.md#configuring-devices).
- **Verification.** Connect with `utils.setup_session()` and run the tests
  that exercise the Demo through the same interface (`tests/test_acquire.py`,
  `tests/test_movement.py`, `tests/test_microscope.py`, and
  `tests/test_microscope_contract.py`, which writes down what every backend
  promises), then connect through
  the application. Not every abstract method needs to work at first:
  acquisition and stage movement are the prerequisites for the rest, and
  unimplemented methods can raise until their subsystem is addressed.

### Fluorescence microscopes

An FM is devices too: a `Camera`, a `LightSource`, a `FilterSet` and an
`Objective` (`fibsem/devices/fm.py`), filling the four roles of an `FM`
device that acquires channels and z-stacks. Implement the four parts; the
`FM` device and `microscope.fm` (`FluorescenceMicroscope`,
`fibsem/fm/microscope.py`) are built on them. The simulated parts in
`fibsem/drivers/demo/devices.py` are the hardware-free reference, and the
`devices.py` of the `autoscript` and `odemis` drivers hold the two hardware
implementations. An FM on its own computer needs no driver on the
microscope's side: serve its parts with the device server and configure the
FM with `remote: <address>:<port>` ([Devices on another computer](devices.md#devices-on-another-computer)).
This interface is under active development and is expected to change; open
an issue before building on it.

## Segmentation models

Models live under `fibsem/segmentation/`. `SegmentationModelHuggingFace`
loads checkpoints from the Hugging Face Hub, and the local-checkpoint paths
are beside it. A general model library (sidecar metadata, local and Hub
resolution) is planned but not implemented. For now, match the loading
interface of the existing models; this area is expected to change.
