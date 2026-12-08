# Installation

By the end of this page fibsemOS is installed in its own Python environment,
the application opens from a desktop shortcut, and you know which manufacturer
software your microscope needs on top.

This file is the copy that ships with the code, for machines without a
browser. The same guide, with screenshots, is at
https://www.fibsemos.org/docs/installation/. Change both when you change one.

## Before you start

- A computer running Windows, Linux or macOS. On a microscope, this is
  usually the support PC on the same network as the instrument, not the
  microscope's own computer.
- Python 3.10 or newer. If you do not have Python, install
  [Miniforge](https://conda-forge.org/download/): it gives you `conda` from
  the community-maintained conda-forge channel with no licensing conditions.
  Windows 7 cannot run Python 3.10. On a Windows 7 support PC, either install
  fibsemOS on a Windows 10 or newer computer on the microscope network, or
  install 0.5.3 (`pip install "fibsem[ui]==0.5.3"`), the last release that
  supports Python 3.8.
- No microscope is needed. Everything here also runs against the built-in
  simulator, so you can install and try fibsemOS on a laptop first.

## 1. Create an environment

Open a terminal (on Windows, the Miniforge Prompt) and create an environment
for fibsemOS. Keeping it separate from everything else on the computer means
an upgrade of fibsemOS cannot disturb other software, and vice versa.

```bash
conda create -n fibsem python=3.11 pip
conda activate fibsem
```

## 2. Install fibsemOS

Install the package with its user-interface dependencies:

```bash
pip install "fibsem[ui]"
```

To install from a checkout of the source instead, for example to run a
development branch, run the same command from the repository directory with
`-e .` in place of the package name:

```bash
pip install -e ".[ui]"
```

Either way, the `[ui]` extra is what installs the application windows. Leave
it off only for a scripting-only install with no graphical interface. Image
labelling (`fibsem_label`) draws in napari, which is not part of `[ui]`; add
the `[labelling]` extra for it.

To install the exact versions a release was installed and tested with, pass
the constraints file attached to its
[release page](https://github.com/fibsem-os/fibsem-os/releases), for Windows
or Linux. Releases built since this was added carry one. For example:

```bash
pip install "fibsem[ui]==VERSION" -c https://github.com/fibsem-os/fibsem-os/releases/download/vVERSION/constraints-vVERSION-windows.txt
```

### Offline installation

For a computer with no internet connection, download the packages on a
connected computer with the same Python version and carry them over, for
example on a USB stick.

On the connected computer:

```bash
mkdir pkg
cd pkg
pip download "fibsem[ui]"
```

On the offline computer, from the copied `pkg` directory, with the `fibsem`
environment active:

```bash
pip install --no-index --find-links . "fibsem[ui]"
```

## 3. Open the application

With the environment active:

```bash
fibsem-autolamella-ui
```

The window opens on the Microscope tab with nothing connected yet. That is
the whole test: if you see this, the install worked.

## 4. Make a desktop shortcut

You will not want to open a terminal every session. From the menu bar choose
**Tools → Create Desktop Shortcut → AutoLamella...**, pick where to put it (the Desktop is
offered), and fibsemOS writes a shortcut that activates the right environment
and starts the application. It makes a `.lnk` on Windows, a `.desktop` file
on Linux and a `.command` file on macOS.

From now on, double-click the shortcut to start fibsemOS.

## 5. Microscope software

fibsemOS talks to a real instrument through the manufacturer's own control
software, which is licensed by them and is not on PyPI. This step only applies
on the computer that will connect to the microscope; skip it on a laptop, and
skip it entirely for the simulator.

### Thermo Fisher (Aquilos, Hydra, Arctis)

fibsemOS controls Thermo Fisher instruments through AutoScript, Thermo
Fisher's scripting interface. It is a licensed product; contact Thermo Fisher
for pricing and installation. fibsemOS works with AutoScript 4.9 and later.

fibsemOS uses AutoScript from AutoScript's own Python environment; nothing
needs copying. It looks in the usual install folders, such as
`C:\Program Files\Python36\envs\AutoScript\Lib\site-packages\`, and
takes the newest AutoScript it finds there, so an upgrade is picked up.
Guided Setup's connection step and
Preferences > Libraries show the folder and version in use.

If AutoScript is somewhere else, choose its folder there: **Find** asks each
Python on PATH (as `where python` lists them) where it has AutoScript, or
pick the `site-packages` folder with the `...` button. A folder chosen this
way is kept for this computer and used even after an upgrade. Setting
`FIBSEM_AUTOSCRIPT_PATH` to the folder overrides both.

AutoScript packages copied into the fibsem environment itself are always
used first. That was the old way, and still works where a folder can't be
used:

1. **Find AutoScript's packages.** AutoScript installs into its own Python
   environment, usually named `AutoScript`, with packages at a path like
   `C:\Program Files\Python35\envs\AutoScript\Lib\site-packages\`. If it is
   not there, open a terminal and run `where python`: the result is something
   like `C:\Program Files\Python35\envs\AutoScript\python.exe`, and
   `Lib\site-packages` sits beside that `python.exe`.
2. **Find the fibsem environment's packages.** With the `fibsem` environment
   active, run `where python` (Windows) or `which python`. The result is
   something like `C:\Users\yourname\.conda\envs\fibsem\python.exe`, and
   again `Lib\site-packages` sits beside it. If you made the environment with
   `venv` or `uv`, it is wherever you created that environment.
3. **Copy the packages across.** Copy these folders from AutoScript's
   `site-packages` into the fibsem environment's `site-packages`:

   - `autoscript_core` and `autoscript_core-<version>.dist-info`
   - `autoscript_sdb_microscope_client` and
     `autoscript_sdb_microscope_client-<version>.dist-info`
   - `autoscript_toolkit` and `autoscript_toolkit-<version>.dist-info`
   - `thermoscientific_logging` and
     `thermoscientific_logging-<version>.dist-info`

   Older AutoScript versions also install
   `autoscript_sdb_microscope_client_tests`. fibsemOS does not need it: copy
   it if it is there, and skip it if it is not (AutoScript 4.14 does not
   install it).

   With AutoScript 4.7 the versions were 4.7.0 for the `autoscript_*`
   packages and 5.12.0 for `autoscript_core` and `thermoscientific_logging`.

Restart fibsemOS afterwards; Guided Setup should now report AutoScript as
installed.

**Having problems?**

- Check that AutoScript itself is installed and configured, and that its own
  environment can `import autoscript_sdb_microscope_client`.
- Check that the terminal's `python` is the `fibsem` environment's, not
  another one: `where python` (Windows) or `which python`.
- Check that the copied folders sit directly inside `site-packages`, not in a
  subfolder.
- Try `pip install -e ".[ui]"` from a clone of the repository and run the
  tests, to separate an environment problem from an AutoScript one.

### Tescan

Run the Tescan Automation SDK installer from Tescan. When it asks which
Python interpreter to install into, choose the one in the `fibsem`
environment (`where python` with the environment active shows its path).

If the `fibsem` interpreter is not offered in the installer's dropdown,
proceed with whichever interpreter it offers and note its path. (If it offers
none, install Python 3.10 or newer separately and run the installer again.)
Then copy every folder beginning with `tescan`, `PySide6` and `shiboken` from
that interpreter's `site-packages` (`...\python\lib\site-packages`) into
the `fibsem` environment's.

To check, with the environment active:

```bash
python -c "from tescanautomation import Automation; print('Tescan SDK found')"
```

If connecting later fails with a message about a missing module, this is the
step to come back to.

### Delmic METEOR (fluorescence)

A METEOR's fluorescence microscope is driven by odemis, Delmic's software, on
the METEOR's own Linux computer. odemis can only be reached from that computer, so
fibsemOS reaches the FM in one of two ways:

- **fibsemOS on the METEOR's Linux computer** (`manufacturer: Odemis`). fibsemOS
  drives the FM directly, and finds odemis from `/etc/odemis.conf`. Install it
  as below, with the `ui` extra too. The user running fibsemOS must be in the
  `odemis` group (step 1 below), and odemis must be running.
- **fibsemOS on the Thermo Fisher support PC**, driving the beams through
  AutoScript, with the FM served from the METEOR's Linux computer by the Device
  Server. The steps below set this up. They assume an environment named
  `fibsem-os` on the support PC.

The Device Server only listens on `127.0.0.1` on the METEOR computer. The support PC
reaches it through an SSH tunnel, which also encrypts the traffic.

Once, on the METEOR's Linux computer:

1. **Let your user reach odemis.** odemis only accepts connections from members
   of the `odemis` group. Check with `groups`; if `odemis` is not listed, add
   yourself, then log out and back in:

   ```bash
   sudo usermod -aG odemis $USER
   ```

2. **Install fibsemOS next to odemis.** odemis is installed into the system
   Python (`/usr/bin/python3`, 3.10 on Ubuntu 22.04), so a conda environment
   cannot import it. Use a venv on that Python that also sees its packages, and
   install with `constraints/odemis.txt` from a checkout: odemis's compiled
   modules need numpy 1, and the constraints keep fibsemOS's dependencies on
   releases that support it.

   ```bash
   /usr/bin/python3 -m venv --system-site-packages ~/fibsem-venv
   source ~/fibsem-venv/bin/activate
   git clone https://github.com/fibsem-os/fibsem-os.git && cd fibsem-os
   pip install -e ".[server]" -c constraints/odemis.txt   # ".[server,ui]" to run the app here
   python -c "import odemis, fibsem; print('ok')"
   ```

   Without the constraints, numpy 2 is installed and odemis fails to import with
   "numpy.dtype size changed".

3. **Write the Device Server's file**, `~/.fibsem/device-server.yaml`:

   ```yaml
   info: {manufacturer: Odemis}
   server: {host: 127.0.0.1, port: 8765}
   hardware:
     devices:
       - name: fm
         type: fm
         mount_transform: none    # or flip-x, flip-y, flip-xy: how the camera is mounted
   ```

4. **Note the stage calibration** for the support PC's configuration:
   `odemis-cli --list-prop stage-bare` shows `CALIB` (dx, dy: where the FM is
   from the beams). Once the support PC is connected, **Read from odemis** under
   Configuration > Geometry > FM fills the same values (and the FM's pose) from
   this computer, so they need not be typed in.

Once, on the support PC:

1. **SSH to the METEOR computer logs in without a password** (`ssh <meteor-pc>`
   drops you straight into a shell), with a key.
2. **Name the FM as remote** in the microscope configuration's device list. A
   Hydra with a METEOR can start from
   `fibsem/config/tfs-hydra-meteor-configuration.yaml`, which has this entry:

   ```yaml
   hardware:
       devices:
         # ... the beams and the stage ...
         - name:       fm
           type:       fm
           enabled:    true
           driver:     remote
           address:    127.0.0.1         # through the tunnel
           port:       8765
           offset:     {x: 50.63e-3, y: 4.98e-3}   # stage travel from the beams to the FM: odemis's CALIB dx, dy
           range:      {x: 10.0e-3, y: 30.0e-3}   # the FM's window, a half-width from its offset
           available_orientations: [FIB] # the objective images in the FIB pose
   ```

   If the objective images in another orientation than FIB's, state it in place
   of `available_orientations`, in degrees, for example
   `orientation: {r: 107, t: 20.3}` (`pose`, its older name, is still read);
   a missing `r` or `t` is FIB's. `tfs-hydra2-meteor-configuration.yaml` is a
   whole file for such a site. The Fluorescence Microscope Travel calibration takes up to 15° from
   FIB in each, and one site within 5°. See
   [Devices](docs/developers/devices.md#configuring-devices) for the other keys.

**Start the Device Server** on the METEOR computer, with odemis already running
(`odemis-cli --check` exits 0). The first time, start it in a terminal with
`--pair`, and leave it running until the pairing below is done:

```bash
~/fibsem-venv/bin/fibsem-device-server --pair
```

With no `--config` it serves `~/.fibsem/device-server.yaml`. It prints a
4-digit pairing code (5 minutes, works once) and
`Uvicorn running on http://127.0.0.1:8765`. If odemis cannot be imported or
does not answer, the FM is not served and the log says which. Once paired,
stop it with `Ctrl-C` and run it as a service from then on, so it keeps
running when your SSH session closes and keeps its log. Write
`~/.config/systemd/user/fibsem-device-server.service`:

```ini
[Unit]
Description=fibsemOS Device Server

[Service]
ExecStart=%h/fibsem-venv/bin/fibsem-device-server
```

```bash
systemctl --user daemon-reload
systemctl --user start fibsem-device-server
journalctl --user -u fibsem-device-server -f     # its log (Ctrl-C to leave)
```

It is not restarted by itself: if it stops, its log says why, and
`systemctl --user start fibsem-device-server` starts it again.

**Open the tunnel** on the support PC. It must be up whenever fibsemOS is
running:

```bash
ssh -f -N -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 <meteor-pc>
```

**Pair, once**, on the support PC, with the code from the log:

```bash
fibsem-cli pair-device 127.0.0.1:8765 <code>
```

The token is kept in `~/.fibsem/remote/127.0.0.1_8765.json`, and every later
connect uses it, also after the Device Server restarts. Check the server
through the tunnel:

```bash
TOKEN=$(python -c "import json, pathlib; print(json.loads((pathlib.Path.home() / '.fibsem/remote/127.0.0.1_8765.json').read_text())['token'])")
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8765/health
```

It answers `{"ok":true,"devices":{"fm":{"ok":true,...},...}}`. Then start
fibsemOS with the configuration; its log says
`Connected to the fluorescence microscope at 127.0.0.1:8765`.

**Every later session**: `systemctl --user start fibsem-device-server` on the
METEOR computer, open the tunnel, start fibsemOS. To restart the Device Server,
`systemctl --user restart fibsem-device-server`; fibsemOS reconnects within a
few seconds. When the two computers run fibsem versions whose Device Server routes
differ, fibsemOS refuses to connect to the FM and its log names both versions:
install the same version on both.

**When you are done**, quit fibsemOS, then:

```bash
pkill -f "ssh -f -N.*8765"                   # support PC: the tunnel
systemctl --user stop fibsem-device-server   # METEOR computer: the Device Server
odemis-cli --list-prop light | grep power    # METEOR computer: [0.0, 0.0] is off
```

Two things to know:

- **If the light is left on** (the Device Server stopped mid-acquisition), turn
  it off on the METEOR computer, one value per LED:
  `odemis-cli --set-attr light power "[0.0, 0.0]"`.
- **The odemis GUI and fibsemOS drive the same camera, light and filter wheel,**
  and nothing arbitrates between them. Image from one at a time: stop the odemis
  GUI's streams before acquiring from fibsemOS, and the other way round.

## Alternatives

### venv instead of conda

Python's own virtual environments work too. With Python 3.10 or newer
installed, in the directory where the environment should live:

```bash
python -m venv fibsem
```

Activate it, then run the `pip install` from step 2:

```bash
# Windows
fibsem\Scripts\activate
```

```bash
# macOS / Linux
source fibsem/bin/activate
```

### uv instead of pip

[uv](https://docs.astral.sh/uv/) is a fast, drop-in replacement for `pip`.
Install it (see the [uv install guide](https://docs.astral.sh/uv/getting-started/installation/)
for all options):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

or `pip install uv` into an existing environment. uv can create and manage
the environment itself, so conda is not needed:

```bash
# macOS / Linux
uv venv
source .venv/bin/activate
```

```bash
# Windows (PowerShell)
uv venv
.venv\Scripts\activate
```

uv also works inside a conda or venv environment; just activate that
environment instead. Then, with the environment active:

```bash
uv pip install "fibsem[ui]"
```

or `uv pip install -e ".[ui]"` from a checkout. It resolves the same
dependencies from `pyproject.toml` as `pip`, faster; no lockfile or extra
configuration is needed.

### Manual shortcut

If the Tools menu is not an option, make a script that runs the entry point
and put a shortcut to it on the desktop. With the environment active:

```cmd
:: Windows: creates AutoLamella.bat
echo @echo off > AutoLamella.bat & where fibsem-autolamella-ui >> AutoLamella.bat
```

```bash
# Linux / macOS: creates AutoLamella.sh
printf '#!/bin/bash\n%s' $(which fibsem-autolamella-ui) > AutoLamella.sh
chmod +x AutoLamella.sh
```

Then create a shortcut to the script and place it on your desktop.

## Next

Start the application and follow Guided Setup, or read
https://www.fibsemos.org/docs/getting-started/ to tell fibsemOS which
microscope it is talking to and connect.
