"""A 3D view of the stage tree (`fibsem.geometry.kinematics`) for every configuration.

Writes one page that draws the tree's links and device frames from the same numbers the
tree is built from, with a slider for each joint and a button for each orientation:

    python scripts/stage_model_view.py --view stage-model-view.html

The page composes the joints in the order `StageTree.links` gives them; it holds no
geometry rules of its own.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from typing import Dict

import stage_model_board as board

from fibsem.geometry.kinematics import BEAMS, StageTree
from fibsem.structures.settings import FibsemStagePosition

MM = 1e-3


def describe(microscope) -> dict:
    """What the page needs to draw one configuration: the tree, and where one site
    sits at each device in each orientation."""
    movement = microscope.stage_movement
    geometry = microscope.hardware_geometry()
    tree: StageTree = board.tree_of(microscope)
    orientations = movement.orientations
    sem = orientations["SEM"]
    x, y = board.SITES[0]
    site = FibsemStagePosition(x=x, y=y, z=0.0, r=sem.r, t=sem.t)
    fm_at = orientations.get("FM") or orientations["FIB"]
    poses: Dict[str, list] = {}
    for name, at in orientations.items():
        poses[name] = _joints(tree.place(site, (at.r, at.t)))
    if any(tree.devices["FM"].travel):
        poses["at the FM"] = _joints(tree.place(site, (fm_at.r, fm_at.t), "FM"))
    return {
        "links": [
            {
                "name": link.name,
                "parent": link.parent,
                "joint": link.joint and link.joint.name,
                "kind": link.joint and link.joint.kind,
                "axis": link.joint and link.joint.axis,
            }
            for link in tree.links()
        ],
        "pre_tilt": tree.shuttle_pre_tilt,
        "rotation_reference": tree.rotation_reference,
        "rotation_centre": list(tree.rotation_centre),
        "translation_sense": tree.translation_sense,
        "tilt_axis_height": tree.tilt_axis_height,
        "views": {
            "SEM": {"focus": [0.0, 0.0, 0.0], "tilt": 0.0},
            "FIB": {
                "focus": [0.0, 0.0, 0.0],
                "tilt": math.radians(geometry.fib_column_tilt),
            },
            "FM": {
                "focus": [float(v) for v in tree.focus("FM")],
                "tilt": tree.devices["FM"].view_tilt,
            },
        },
        "poses": poses,
        "devices": [BEAMS, "FM"],
    }


def _joints(position: FibsemStagePosition) -> list:
    return [position.x, position.y, position.z, position.r, position.t]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--view", required=True, help="write the page to this file")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    data = {
        label: describe(board.session(shipped, change))
        for label, shipped, change in board.configurations()
    }
    with open(args.view, "w") as f:
        f.write(_PAGE.replace("__DATA__", json.dumps(data)))


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Stage model 3D view</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --line: #8884; }
* { box-sizing: border-box; }
body { font: 14px/1.4 system-ui, sans-serif; margin: 0; display: grid;
  grid-template-columns: 300px 1fr; height: 100vh; }
aside { padding: 16px; border-right: 1px solid var(--line); overflow: auto; }
h1 { font-size: 16px; margin: 0 0 12px; }
label { display: block; margin: 10px 0 2px; font-size: 12px; opacity: .8; }
select, input[type=range] { width: 100%; }
.row { display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }
.poses { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 12px; }
button { font: inherit; padding: 4px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: transparent; color: inherit; cursor: pointer; }
button:hover { background: #8882; }
.key { font-size: 12px; margin-top: 14px; }
.key i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; }
#view { position: relative; min-width: 0; }
canvas { display: block; }
@media (max-width: 760px) { body { grid-template-columns: 1fr;
  grid-template-rows: auto 60vh; height: auto; } }
</style></head><body>
<aside>
<h1>Stage model 3D view</h1>
<label for="config">Configuration</label><select id="config"></select>
<label>Orientation of one site</label><div class="poses" id="poses"></div>
<label>Look from</label><div class="poses" id="looks"></div>
<div id="sliders"></div>
<label><span class="row"><span>Holder pre-tilt (fixed)</span><span id="pretilt"></span></span></label>
<div class="key">
<div><i style="background:#3b82c4"></i>Electron column (SEM)</div>
<div><i style="background:#d9822b"></i>Ion column (FIB)</div>
<div><i style="background:#2f9e5f"></i>Fluorescence objective (FM)</div>
<div><i style="background:#c0392b"></i>The site</div>
<div><i style="background:#b9bec7"></i>Sample holder</div>
<p>Simple shapes, not CAD. The tree is drawn from the same numbers the model uses.
Drag to orbit, scroll to zoom.</p>
</div>
</aside>
<div id="view"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const DATA = __DATA__;
const MM = 1000, DEG = 180 / Math.PI;
const JOINTS = [["x", "mm", -60, 60], ["y", "mm", -15, 15], ["z", "mm", -5, 5],
  ["r", "deg", -180, 180], ["t", "deg", -190, 60]];
const view = document.getElementById("view");
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 1, 2000);
camera.up.set(0, 0, 1); camera.position.set(90, -150, 90);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x555555, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 0.5); sun.position.set(40, -60, 120);
scene.add(sun);
// Where the camera stands for each button, in mm, looking at the beams' focus. The
// tilt axis is x, so "side on" looks along it and shows the tilt as a turn in the page.
// Front on stands on the ion column's side, looking down it.
const LOOKS = {"angled": [90, -150, 90], "side on": [-220, 0, 0], "side on, flipped": [220, 0, 0], "front on": [0, -220, 0],
  "top down": [0, -.2, 220]};
for (const [name, from] of Object.entries(LOOKS)) {
  const b = document.createElement("button"); b.textContent = name;
  b.onclick = () => { look = {from: camera.position.toArray(), aim: controls.target.toArray(),
    to: from, at: 0}; };
  document.getElementById("looks").appendChild(b);
}
let look = null;
let root = null, nodes = {}, joints = [0, 0, 0, 0, 0], current = null, tween = null;

function mat(color, opacity) {
  return new THREE.MeshStandardMaterial({color, transparent: opacity < 1, opacity,
    roughness: .7, side: THREE.DoubleSide});
}
function column(focus, tilt, color, length, radius, shape) {
  // A view's axis points from its focus back towards the device: up, tilted about x.
  const group = new THREE.Group();
  group.position.set(focus[0] * MM, focus[1] * MM, focus[2] * MM);
  group.rotation.x = tilt;
  const geometry = shape === "cone"
    ? new THREE.ConeGeometry(radius, length, 32)
    : new THREE.CylinderGeometry(radius, radius, length, 32);
  const body = new THREE.Mesh(geometry, mat(color, .85));
  body.rotation.x = -Math.PI / 2;            // the shape's own axis is y; lay it along z
  body.position.z = length / 2 + 2;
  group.add(body);
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(.15, .15, 2, 8), mat(color, 1));
  beam.rotation.x = Math.PI / 2; beam.position.z = 1;
  group.add(beam);
  return group;
}
function build(name) {
  current = DATA[name];
  if (root) scene.remove(root);
  root = new THREE.Group(); scene.add(root); nodes = {};
  // The model's frame takes image x as chamber x and a stage coordinate as where the
  // beams sit on the sample, which together describe the chamber's mirror image. The
  // numbers are unchanged by that; the drawing is mirrored back so left is left.
  root.scale.x = -1;
  for (const link of current.links) {
    const node = new THREE.Group();
    nodes[link.name] = node;
    (link.parent ? nodes[link.parent] : root).add(node);
  }
  const v = current.views;
  root.add(column(v.SEM.focus, v.SEM.tilt, 0x3b82c4, 34, 9, "cone"));
  root.add(column(v.FIB.focus, v.FIB.tilt, 0xd9822b, 34, 9, "cone"));
  root.add(column(v.FM.focus, v.FM.tilt, 0x2f9e5f, 18, 6, "cylinder"));
  const cradle = new THREE.Mesh(new THREE.BoxGeometry(150, 46, 3), mat(0x8a8f98, .35));
  cradle.position.z = -16; nodes.tilt_cradle.add(cradle);
  const top = nodes.rotation_stage || nodes.carriage_z;
  pose(current.poses.SEM, true);
  const s = sitePoint(current.poses.SEM);
  nodes.shuttle.position.set(s[0], s[1], s[2]);
  // The holder: a solid wedge from the table up to the pre-tilted surface, so the
  // surface is seen to be carried by the rotation stage.
  const a = -current.pre_tilt, W = 7, D = 5;
  const upper = [[-W, -D], [W, -D], [W, D], [-W, D]].map(([x, y]) =>
    [s[0] + x, s[1] + y * Math.cos(a), s[2] + y * Math.sin(a)]);
  const base = Math.min(-8.5, Math.min(...upper.map(p => p[2])) - 1);
  const lower = upper.map(p => [p[0], p[1], base]);
  const faces = [[upper[0], upper[1], upper[2], upper[3]], [lower[3], lower[2], lower[1], lower[0]]];
  for (let i = 0; i < 4; i++) {
    const k = (i + 1) % 4;
    faces.push([lower[i], lower[k], upper[k], upper[i]]);
  }
  const corners = [];
  for (const [p, q, r, t] of faces) corners.push(...p, ...q, ...r, ...p, ...r, ...t);
  const wedge = new THREE.BufferGeometry();
  wedge.setAttribute("position", new THREE.Float32BufferAttribute(corners, 3));
  wedge.computeVertexNormals();
  const holder = mat(0xb9bec7, 1); holder.side = THREE.DoubleSide;
  top.add(new THREE.Mesh(wedge, holder));
  const reach = Math.max(...upper.map(p => Math.hypot(p[0], p[1]))) + 2;
  const radius = Math.max(16, reach);
  const table = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 3, 48), mat(0x6b7280, .9));
  table.rotation.x = Math.PI / 2; table.position.z = base - 1.5; top.add(table);
  document.getElementById("pretilt").textContent = (current.pre_tilt * DEG).toFixed(1) + " deg";
  const mark = new THREE.Mesh(new THREE.BoxGeometry(2, 3, .4), mat(0x374151, 1));
  mark.position.set(0, 3.5, .2); nodes.shuttle.add(mark);  // the side the pre-tilt lifts
  // The site: fixed on the rotation stage where the first orientation holds it, with
  // the shuttle's surface through it.
  const site = new THREE.Mesh(new THREE.SphereGeometry(.7, 20, 20), mat(0xc0392b, 1));
  nodes.shuttle.add(site);
  const buttons = document.getElementById("poses"); buttons.innerHTML = "";
  for (const key of Object.keys(current.poses)) {
    const b = document.createElement("button"); b.textContent = key;
    b.onclick = () => { tween = {from: joints.slice(), to: current.poses[key], at: 0}; };
    buttons.appendChild(b);
  }
}
function turn(r) { return current.links.some(l => l.joint === "r")
  ? axisOf("r")[2] * (r - current.rotation_reference) : 0; }
function axisOf(joint) { return current.links.find(l => l.joint === joint).axis; }
function travelled(j) {
  const c = current.rotation_centre, s = current.translation_sense;
  return [s * (j[0] - c[0]) * MM, s * (j[1] - c[1]) * MM, s * j[2] * MM];
}
function sitePoint(j) {
  // The point on the rotation stage that sits at the beams' focus at these joints.
  const q = travelled(j), a = -turn(j[3]);
  const x = -q[0], y = -q[1];
  return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a), -q[2]];
}
function pose(j, quiet) {
  joints = j.slice();
  const h = current.tilt_axis_height * MM, q = travelled(j);
  nodes.tilt_cradle.position.z = h; nodes.tilt_cradle.rotation.x = j[4];
  nodes.carriage_x.position.set(q[0], 0, -h);
  nodes.carriage_y.position.y = q[1];
  nodes.carriage_z.position.z = q[2];
  if (nodes.rotation_stage) nodes.rotation_stage.rotation.z = turn(j[3]);
  nodes.shuttle.rotation.x = -current.pre_tilt;
  if (!quiet) return;
  const box = document.getElementById("sliders"); box.innerHTML = "";
  JOINTS.forEach(([name, unit, lo, hi], i) => {
    const scale = unit === "mm" ? MM : DEG;
    const label = document.createElement("label");
    label.innerHTML = `<span class="row"><span>${name}</span><span id="v${i}"></span></span>`;
    const input = document.createElement("input");
    input.type = "range"; input.min = lo; input.max = hi; input.step = unit === "mm" ? .01 : .1;
    input.id = "s" + i;
    input.oninput = () => { tween = null; joints[i] = input.value / scale; pose(joints); show(); };
    box.appendChild(label); box.appendChild(input);
  });
  show();
}
function show() {
  JOINTS.forEach(([name, unit], i) => {
    const value = joints[i] * (unit === "mm" ? MM : DEG);
    document.getElementById("s" + i).value = value;
    document.getElementById("v" + i).textContent = value.toFixed(unit === "mm" ? 3 : 1) + " " + unit;
  });
}
function frame() {
  if (tween) {
    tween.at = Math.min(1, tween.at + .02);
    const e = tween.at * tween.at * (3 - 2 * tween.at);
    pose(tween.from.map((v, i) => v + (tween.to[i] - v) * e)); show();
    if (tween.at >= 1) tween = null;
  }
  if (look) {
    look.at = Math.min(1, look.at + .04);
    const e = look.at * look.at * (3 - 2 * look.at);
    camera.position.fromArray(look.from.map((v, i) => v + (look.to[i] - v) * e));
    controls.target.fromArray(look.aim.map(v => v * (1 - e)));
    if (look.at >= 1) look = null;
  }
  const w = view.clientWidth, h = view.clientHeight;
  if (renderer.domElement.width !== w * devicePixelRatio || renderer.domElement.height !== h * devicePixelRatio) {
    renderer.setPixelRatio(devicePixelRatio); renderer.setSize(w, h, false);
    renderer.domElement.style.width = w + "px"; renderer.domElement.style.height = h + "px";
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(frame);
}
const select = document.getElementById("config");
for (const name of Object.keys(DATA)) select.add(new Option(name, name));
select.value = Object.keys(DATA).pop(); select.onchange = () => build(select.value);
build(select.value); frame();
</script></body></html>
"""


if __name__ == "__main__":
    main()
