# GIS deposition

A GIS deposition puts a protective layer on a grid: the stage moves to the grid's
deposition position, the needle goes in, the gas warms, the valve opens for the set
time, then the valve closes, the needle comes out and the stage moves back to where it
started.

The same deposition runs from the **GIS Deposition** panel on the Sample tab, from the
**GIS Deposition** grid task, and from the agent's `coating_deposit` tool. All three
make the same checks before the needle goes in (see [What is refused](#what-is-refused)).

## 1. Save a GIS position for each slot

On the Arctis the deposition position is fixed, and this step is not needed. On other
instruments each holder slot needs its own GIS position, which you check for
clearance yourself: the instrument checks the needle's height against the stage, but
it does not know about the shuttle's pre-tilt.

1. Open the sample holder calibration (the pencil in the **Sample Holder** panel on the
   Microscope tab).
2. Move the stage to where the grid in that slot should be coated, with the needle's
   clearance checked. Any orientation is allowed, FIB included: the position is saved
   as the stage is, rotation and tilt included.
3. Press **Set** on the slot's **GIS** line. The line shows x, y and z in mm, then the
   rotation and tilt: `12.35, -3.20, 4.10 mm · r 107°, t 20.3°`.
4. Press **Save**.

A slot with no GIS position shows **not set** in amber. If you set a slot's grid centre
again, its GIS position stays, with a note to check it.

## 2. Before a deposition

Focus the SEM and link Z first, so the needle inserts at the right height. fibsem-os
does not do this for you.

## 3. Deposit from the panel

The **GIS Deposition** panel on the Sample tab has:

| Control | What it does |
|---|---|
| **Grid** | The grid to coat. Its slot's GIS position is shown under **Position**. Deposit stays off until the grid has one. Not shown on the Arctis. |
| **Time** | How long the valve is open, in seconds. |
| **Purge** | Seconds to purge the line with the needle out before inserting; 0 for no purge. |
| **Purge** button | A purge on its own: warms the gas and opens the valve with the needle out, so the first gas goes into the chamber. The stage doesn't move. Uses the **Purge** time, or 5 s at 0. |
| **Deposit** | Runs the deposition. While it runs it reads **Cancel**, which closes the valve early, retracts the needle and moves the stage back. |

Positions read in mm for values of 1 mm and above, and in µm below that, with tilt and
rotation in degrees.

## 4. Deposit in a grid run

Add the **GIS Deposition** grid task. It runs once per grid, on that grid's slot, with
the same **Time** and **Purge** settings as the panel. A grid run refuses to start if
any of its grids is in a slot with no GIS position, and names the slots.

## What is refused

Before anything moves, a deposition is refused when:

- the grid is not in a holder slot, or its slot has no GIS position (with no grid
  named, the slot the stage is over is used);
- the time is 0 or less, or the purge time is below 0.

After the move to the GIS position, and before the needle goes in, it is refused when:

- the stage is not at the GIS position, within 20 µm and 0.5°;
- an FM objective is inserted, or its position can't be read.

The heater is left on after a deposition, so the next grid doesn't wait for it.

## A stop, a failure or a Safety Halt

However a deposition ends, the valve is closed and the needle retracted. After a stop
or a failure the stage also moves back to where it started.

A Safety Halt during a deposition closes the valve and retracts the needle straight
away, and the deposition ends as failed. The stage does not move back during a halt.
