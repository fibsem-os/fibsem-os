# Getting started as a developer

This page covers the repository layout, how to run the application and the
tests, and which extension point applies to a given goal. Contribution rules
(pull request size, the Python 3.10 floor, formatting, tests) are in
[CONTRIBUTING.md](../../CONTRIBUTING.md) and [AGENTS.md](../../AGENTS.md).
The supported extension points are described on
[Extending fibsemOS](extending.md). Other approaches are possible; open an
issue before relying on internals that are not listed there.

## Repository layout

```
fibsem/                     the instrument library (no application logic)
  microscope.py             FibsemMicroscope, the abstract class every backend
                            implements
  devices/                  the devices: beam, stage, chamber, chamber camera,
                            manipulator, sample loader, scanner, gis,
                            sputter coater, fm;
                            vendor-neutral, never imports a driver
  services/                 the services: imaging, stage movement, milling,
                            spot burn, sample handling, alignment;
                            vendor-neutral
  drivers/                  one package per driver: autoscript (Thermo),
                            tescan, odemis, demo (the reference
                            implementation), remote (devices on another
                            computer), zeiss (a placeholder); registry.py
  drivers/<driver>/         __init__.py (its DRIVER record), devices.py,
                            services.py, microscope.py (its FibsemMicroscope);
                            remote has only devices.py
  structures/               shared types, imported from the submodules:
    params.py               field declarations: param, Parameter, Display
    settings.py             positions, beams, image and milling settings,
                            the sample holder
    system.py               SystemSettings, MicroscopeSettings, the session
    image.py                FibsemImage and its metadata
  milling/, imaging/        beam operations built on the abstract class
  inference/                running exported segmentation models
  ui/                       shared Qt widgets, stylesheets, canvases
  theme/                    the palette (tokens.py), importable without Qt
  server/                   the App Server for agents (build_server)
  ai/agent/                 the agent: levels, blocklist, tool catalog
                            (each tool with its request line),
                            AgentControl (session.agent),
                            and mcp/, the fibsem-mcp MCP server (MCP to HTTP)
  ui/agent/                 the agent's Qt UI: level chip and card,
                            previews, App Server and Connect dialogs
  plugins/                  entry-point loading: fibsem.milling.patterns,
                            fibsem.milling.strategies, fibsem.autolamella.tasks,
                            fibsem.grid.tasks, fibsem.drivers

fibsem/applications/autolamella/
  structures.py             Experiment, Lamella, AutoLamellaTaskProtocol
  workflows/tasks/          the task system: base.py (AutoLamellaTask),
                            registration, one module per task
  workflows/interaction.py  instructions to the window (ask(), Request types)
  ui/                       the application windows
  server/                   AutoLamellaAppContext, the view remote agents get
  scripting.py              ScriptContext, the view user scripts get

tests/                      mirrors the layout; tests/ui requires
                            QT_QPA_PLATFORM=offscreen
```

## Running the application

```bash
pip install -e ".[ui,test,dev]"
fibsem-autolamella-ui
```

Connect with the **Demo** configuration. No hardware is needed; every
workflow runs against the simulator, which images a synthetic cryo-grid
with cells, film, defects and a holder of grids, so navigation, alignment
and milling can be exercised end to end. See [the simulator](../simulator.md).

Running the application is the primary check for any change to wiring or
user interface. CI does not run the Qt test suite, and a passing test run
is not sufficient evidence that a widget works; see AGENTS.md.

## Running tests

Run the test files for the code you changed rather than the whole suite:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/ui/test_something.py -q
```

## Which extension point

**Using the hardware from code.** The beams, stage, chamber, manipulator and
FM are devices in `microscope.devices`, with self-describing parameters,
commands and change events. [Devices](devices.md) is the guide; the string-key
`microscope.get`/`set` were removed in 0.6.0.

**Supporting a microscope.** Implement `FibsemMicroscope` and its devices,
using the Demo implementation as the reference, and register it with a
`DriverEntry` record, as
[Supporting a microscope](extending.md#supporting-a-microscope) describes.
Implementing the class without registering it fails at connection time.

**Automating a procedure.** Three options, in increasing order of
integration: a plain script against the library with no application; a user
script that the application runs against the open experiment, receiving a
`ScriptContext`; or a workflow task, when the procedure should run in the
queue with supervision and history. The [choosing a route](extending.md#choosing-a-route)
table compares them, and [SCRIPTING.md](../../SCRIPTING.md) covers scripts in
full.

**Adding or extending a workflow task.** Subclass `AutoLamellaTask` with a
matching configuration class, override `_run()`, ask proposals through
`self.ask()`, and record outputs on the task's history entry. The contracts, the
failure modes, and shipping a task as a plugin are under
[Workflow tasks](extending.md#workflow-tasks) and [Plugins](extending.md#plugins).

**Using a segmentation model.** Models run through `fibsem/inference/`;
see [Segmentation models](extending.md#segmentation-models).

**Building against the App Server.** The App Server is internal for
now. `docs/app-server.md` describes it; the tool catalogue in
`fibsem/api/catalog/` is the contract, and the supervision skill under
`.claude/skills/` is a reference client.

**Working on the user interface.** Use the palette tokens in
`fibsem/theme/tokens.py` and the shared stylesheets rather than literal
colours. Two rules: UI event handlers do not read from the microscope
(updates are pushed, or come from cached state), and cross-thread
communication goes through signals or the responder seam, never through
direct widget access. Check layout with an offscreen screenshot
(`widget.grab().save(...)`) and by running the application.
