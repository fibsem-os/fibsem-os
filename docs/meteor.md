# Setting up a Delmic METEOR

A METEOR's fluorescence microscope (FM) is driven by odemis, Delmic's software, on the
METEOR's own Linux computer. odemis can only be reached from that computer. fibsemOS runs
on the microscope's support computer and drives the beams through AutoScript; the FM is
served to it from the METEOR computer by a **Device Server**.

```
support computer (Windows)                      METEOR computer (Linux)
  fibsemOS app + gateway  ── SSH tunnel ──▶  gateway ─ Device Server ─ odemis ─ FM
     127.0.0.1:8765                                    127.0.0.1:8765
```

Each computer runs a [gateway](gateway.md). The METEOR computer's gateway starts and
watches its Device Server. The support computer's gateway opens the SSH tunnel, keeps it
open, and pairs with the Device Server. Nothing listens on the network: the Device Server
stays on its computer's `127.0.0.1`, and the tunnel carries (and encrypts) the traffic.
On a private cable between the two computers, a direct link works without SSH (see
[Defining the connection](#defining-the-connection)).

Everything below is done once, except [Each session](#each-session).

> fibsemOS can also run on the METEOR computer itself, driving the FM directly
> (`manufacturer: Odemis`, found from `/etc/odemis.conf`). Install it as in step 2 below
> with `".[server,ui]"`; the user must be in the `odemis` group and odemis must be running.
> The rest of this page is for the two-computer setup.

## On the METEOR computer

1. **Let your user reach odemis.** odemis only answers members of the `odemis` group.
   If `groups` doesn't list it, add yourself, then log out and back in:

   ```bash
   sudo usermod -aG odemis $USER
   ```

2. **Install fibsemOS next to odemis.** odemis is installed into the system Python
   (`/usr/bin/python3`, 3.10 on Ubuntu 22.04), so a conda environment can't import it
   ("Odemis is not installed"). Use a venv on that Python that also sees its packages, and
   install with `constraints/odemis.txt`: odemis's compiled modules need numpy 1.

   ```bash
   /usr/bin/python3 -m venv --system-site-packages ~/fibsem-venv
   source ~/fibsem-venv/bin/activate
   git clone https://github.com/fibsem-os/fibsem-os.git ~/fibsem-os && cd ~/fibsem-os
   pip install -e ".[server,ui]" -c constraints/odemis.txt
   python -c "import odemis, fibsem, numpy; print(numpy.__version__)"   # 1.26.x
   ```

   The `ui` extra is for the gateway's window, where you allow the pairing. Without the
   constraints, numpy 2 is installed and odemis fails with "numpy.dtype size changed".

3. **Write the Device Server's file**, `~/.fibsem/device-server.yaml`:

   ```yaml
   info: {manufacturer: Odemis, name: METEOR computer}   # name: what the support computer's gateway shows
   server:
     host: 127.0.0.1     # see Defining the connection
     port: 8765
     python: /home/<user>/fibsem-venv/bin/python
   hardware:
     devices:
       - {name: fm, type: fm, mount_transform: none}   # or flip-x, flip-y, flip-xy
   ```

4. **Note the FM's place.** With odemis running (`odemis-cli --check` exits 0):

   ```bash
   odemis-cli --list-prop stage-bare | grep -E "CALIB|FAV_"
   ```

   `CALIB` dx, dy is how far the stage travels from the beams to the FM, and
   `FAV_FM_POS_ACTIVE` r, t is the stage orientation the objective images in. You don't
   have to type them in later (**Read from odemis** fills them), but keep them as a check.

5. **Start the gateway, with its window:**

   ```bash
   ~/fibsem-venv/bin/fibsem-gateway run
   ```

   Run it in the desktop session (or in `tmux` with `DISPLAY=:0`), not over a bare SSH
   login, because the pairing's **Allow** appears in its window. It starts the Device
   Server from `device-server.yaml`. Its Overview should show the Device Server running,
   with fm answering. The Device Server's log is in
   `~/.fibsem/logs/gateway/device-server-<time>.log`.

## Defining the connection

The support computer reaches the Device Server in one of two ways. Pick one; it sets the
Device Server's `server.host` on the METEOR computer and the fm entry's `remote` and
`tunnel` on the support computer.

| | SSH tunnel (recommended) | Direct link |
| --- | --- | --- |
| Device Server listens on | `127.0.0.1` | the METEOR computer's address on the cable |
| fm entry | `remote: 127.0.0.1:8765`, `tunnel: <user>@<meteor-computer>` | `remote: <METEOR address>:8765`, no `tunnel` |
| Encrypted | yes | no: a private cable only, never the lab network |
| Start and Stop on the row | yes | no: start and stop it at the METEOR computer |
| One-time setup | an SSH key | the two addresses, and the firewall |

### SSH tunnel

The support computer's gateway opens the tunnel with its own `ssh` and keeps it open. It
never asks for a password, so set up a key once, on the support computer:

```bash
ssh-keygen                           # if you don't have a key yet
ssh-copy-id <user>@<meteor-computer> # on Windows, append ~/.ssh/id_ed25519.pub to the METEOR's ~/.ssh/authorized_keys by hand
ssh <user>@<meteor-computer>         # once, to accept its host key
ssh -o BatchMode=yes <user>@<meteor-computer> exit   # must succeed with no prompt
```

`device-server.yaml` keeps `host: 127.0.0.1`. The fm entry:

```yaml
      remote: 127.0.0.1:8765             # the tunnel brings the port here
      tunnel: <user>@<meteor-computer>   # the gateway opens and keeps this tunnel
```

### Direct link

The METEOR computer and the support computer are usually joined by their own cable, which
odemis already uses to reach the microscope. The Device Server can listen on that cable.

1. **Find the two addresses**, on the METEOR computer. odemis's model file names the
   support computer:

   ```bash
   grep MODEL /etc/odemis.conf                 # the model file odemis starts with
   grep -n "PYRO:" <that model file>           # address: "PYRO:Microscope@<support computer>:4242"
   ip -4 -br addr                              # this computer's own address on the same subnet
   ```

   For example, `PYRO:Microscope@192.168.6.10:4242` with `192.168.6.1/24` on the
   METEOR's cable port. From the support computer, `ping <METEOR address>` should answer.

2. **Listen on the cable**, in `device-server.yaml`, then restart the METEOR computer's
   gateway:

   ```yaml
   server:
     host: 192.168.6.1        # the METEOR computer's address on the cable, never 0.0.0.0
     port: 8765
   ```

   If Ubuntu's firewall is on (`sudo ufw status`), let only the support computer in:
   `sudo ufw allow from <support computer> to any port 8765 proto tcp`.

3. **The fm entry**, with no `tunnel:`:

   ```yaml
         remote: 192.168.6.1:8765   # the METEOR computer's address on the cable
   ```

## On the support computer

1. **Install fibsemOS** as in [INSTALLATION.md](../INSTALLATION.md), with AutoScript.
   Use the same fibsemOS version as the METEOR computer (see
   [Troubleshooting](#troubleshooting)).

2. **Write the microscope configuration.** Copy
   `fibsem/config/tfs-hydra-meteor-configuration.yaml` to `~/.fibsem/config/microscope/`
   and set:
   - `info.ip_address`: the microscope computer's address.
   - The stage's `rotation_reference`: this site's SEM rotation. The FM calibration
     refuses if it is wrong.
   - The `fm` entry's connection: `remote` and `tunnel` as in
     [Defining the connection](#defining-the-connection).

   ```yaml
       - name: fm
         type: fm
         enabled: true
         driver: Odemis
         remote: 127.0.0.1:8765             # see Defining the connection
         tunnel: <user>@<meteor-computer>
         offset: {x: 50.63e-3, y: 4.98e-3}  # CALIB dx, dy; Read from odemis fills it
         range: {x: 10.0e-3, y: 30.0e-3}    # the FM's window, a half-width from its offset
         orientations: [FIB]                # the objective images in the FIB orientation
         objective_blocked_axes: [t]        # an absolute move keeps t with the objective in
   ```

   `range`, `orientations` and `objective_blocked_axes` are required: the configuration
   is refused without them. If the objective images at another orientation than FIB's
   (`FAV_FM_POS_ACTIVE` differs from the FIB orientation), write
   `orientations: [{name: FM, r: 107, t: 20.3}]`, in degrees.
   `tfs-hydra2-meteor-configuration.yaml` is a whole file for such a site. See
   [Devices](developers/devices.md#configuring-devices) for the other keys.

   Once the configuration is added to the gateway, its Configurations page (Edit
   configurations, then Fluorescence microscope) edits these keys and shows where each
   value comes from, including the camera tilt it works out. In the app, Read from odemis
   (Microscope Configuration, Calibration) fills the offset and orientation from odemis.

3. **Start the gateway**, naming the configuration:

   ```bash
   fibsem-gateway install --config <path to the configuration>   # starts it at every logon
   fibsem-gateway run --config <path to the configuration>       # or once, by hand
   ```

   On Overview, the Device computers card has a row for the FM. It should say
   **Not paired**. A click on the row shows how it is reached (SSH tunnel or Direct link).
   "SSH tunnel down" means ssh failed: the click shows ssh's own words.

4. **Pair.** Press **Pair** on the FM row. At the METEOR computer, the gateway's window
   shows the ask under **Waiting for you**: **Allow** the one that names the support
   computer, with a time from just now. The ask lapses after 10 minutes. The row turns
   green ("Connected since …"). Over a tunnel it also offers Start and Stop. Pairing is
   kept, also after either side restarts.

   If nobody can allow it at the METEOR computer, use **Pair with a code instead** in the
   row's menu: with no gateway running on the METEOR computer, start the Device Server there
   with `~/fibsem-venv/bin/fibsem-device-server --pair` and type the 4-digit code it
   prints (5 minutes, works once). A code pairs the FM only, so Start and Stop stay off.

5. **Connect the app and calibrate.** Start the app with the configuration. Its log says
   `Connected to the fluorescence microscope at <address>:8765`. Then:
   - Microscope Configuration, **Instrument** tab, Geometry: press **Read from odemis** on
     the FM to fill its offset and orientation from the METEOR computer, and save.
   - Microscope Configuration, **Calibration** tab: run **Calibrate Fluorescence
     Microscope Travel** at a grid. Move to FM stays off until it is done.

## Each session

1. On the METEOR computer: odemis running, then `fibsem-gateway run` (it starts the
   Device Server).
2. On the support computer: the gateway (already running if installed), then the app.
3. Check the FM row is green before imaging.

Image from one program at a time. The odemis GUI and fibsemOS drive the same camera, light
and filter wheel, and nothing arbitrates between them: stop the odemis GUI's streams before
acquiring from fibsemOS, and the other way round.

When you're done, quit the app and stop both gateways (close the window, or
`fibsem-gateway stop`). That also stops the Device Server and the tunnel. Then check the
light is off on the METEOR computer:

```bash
odemis-cli --list-prop light | grep power   # [0.0, 0.0] is off
```

## Troubleshooting

| You see | What to do |
| --- | --- |
| **Not answering** on a direct link | Check `ping <METEOR address>`, the `server.host` in `device-server.yaml`, and the firewall (`sudo ufw status`). |
| **SSH tunnel down** | ssh failed; click the row for why. Check `ssh -o BatchMode=yes <user>@<meteor-computer> exit` from the support computer. |
| **Not answering** | The Device Server isn't running. Press **Start** on the row, or start the METEOR computer's gateway. Its log there says why it stopped. |
| **Another version** | The two computers' Device Server routes differ. Install the same fibsemOS version on both. Other version differences only warn in the log. |
| "Odemis is not installed" | fibsemOS runs in a conda env or a venv without `--system-site-packages`. Redo step 2 on the METEOR computer. |
| "numpy.dtype size changed" | numpy 2 is installed. Reinstall with `-c constraints/odemis.txt`. |
| Gateway window won't open on Linux (xcb) | `sudo apt install libxcb-cursor0`, or start it from the desktop session. |
| Light left on | On the METEOR computer: `odemis-cli --set-attr light power "[0.0, 0.0]"` (one value per LED). |
| Move to FM is greyed out | Run Calibrate Fluorescence Microscope Travel (Calibration tab). |
| "states available_orientations, which is no longer read" (or `pose`, `orientation`, `driver: remote`) | The configuration uses older keys. Write the one the message names, as in step 2 above. |
| "is offset from the beams but states no ..." | Add the keys it names to the `fm` entry, or fill them in on the gateway's Fluorescence microscope tab. |
