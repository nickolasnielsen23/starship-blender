# Contributor guide (agents and humans)

## Goal
Recreate the SpaceX drone video "Full-duration static fire with Super Heavy Booster 23" (3840x2160, 23.976 fps, 746 frames, one shot)
as a real, metric 3D scene filmed by a moving camera. No compositing footage over the render.
**The video is the truth.** Published Starship dimensions are starting points; if they disagree with the footage, the footage wins.
The core of the project is the 3D scene. The camera path that recreates the shot is a bonus: do not spend effort on it, and it is not reviewed.
Current focus: realistic geometry, then textures, then effects.

## Workflow
1. Fork, clone, run `scripts/setup.sh` once, then branch. Change one thing per PR (one model or one tool).
   Setup installs Blender 5.0.1 as the Python package `bpy` in `.venv`; run everything with `uv run --no-sync python ...`. Do not install or look for the Blender app.
   Keep `--no-sync`: the `bpy` package is mislabelled, so without it uv reinstalls Blender on every command and can break a job running in parallel.
   After pulling a change to `uv.lock`, run setup again.
2. Run the checks locally **before every push**; CI runs exactly the same ones, so do not use CI to find errors:
   - `scripts/check.sh --fix` formats and lints the Python with Ruff (a second or two).
   - `scripts/check.sh --build` also builds the scene and site. Use it whenever a model, a script or the viewer changed.
   - Setup also turns on a pre-push hook that runs the quick check.
3. Open a PR with the template filled in, including where your numbers came from. Then publish before/after renders to it (next section).
4. A human reviews and merges. Agents must not approve or merge PRs, or change `.github/`, unless a maintainer asked for that.

Never commit video frames, satellite tiles or other people's photos. Say plainly what you guessed and what you did not check.

## Evidence
GitHub does not render anything. You render on your machine and publish to the PR's **Artifacts** tab, a GitHub preview feature:
1. Once: `gh extension install github/gh-pr-artifact`. If publishing is refused, the account may need Feature preview > Pull Request Artifacts turned on.
2. `uv run --no-sync python scripts/evidence.py` builds `main` and your branch and compares a hash of every model. If they all match it says so and renders nothing.
   Otherwise it renders both and writes `work/evidence/report.md`. Look at the images yourself.
   It aims close-ups at up to 3 changed areas per model and warns about changes no image shows. For each warning, add your own view
   or explain it in the PR; do not ignore it. Add a view with `--views "name:x,y,z,tx,ty,tz,fov"` (camera position, target, lens angle).
3. Commit, push, open the PR, then `uv run --no-sync python scripts/evidence.py --publish <PR number>` (repeat any `--views`). Run it again after every push:
   the report is tied to one commit.

If publishing fails, say so in the PR and paste the table from `report.md`; do not commit the images.
The report is built to give false alarms rather than miss a change: it covers shape, shading, colour, materials and loose objects, and reuses a
built scene only when the hash of the whole commit matches. It proves what changed, not that it is right. For that, write in the PR what you compared it with and the offsets you measured
(for example "f300: tank tops within 2 px at 960 px wide"). **Never publish video frames, satellite tiles or photos, including video-vs-render sheets.**

## Scene
- Frame: metres, z up, origin = launch-ring axis on the ground, x right, y away from the drone. True north is not +y.
- Models: `scripts/models3/{tower,mount,booster,farm,rackfield,farm1,leftside,buildings,tower1,apron,ground,pad1,works1,asu,production,buildyard,buildlot,starfactory,gigabay,megabays,highway,village,frontage,shore,hopper}.py`. Each has `build()` and makes one `GRP_*` empty
  (`ground.py` makes `GRP_site`). `raptor.py` is one engine; `booster.py` places 33 copies that share its meshes. `tower_inside.py` is the inside of the Pad 2 tower, drawn by `tower.py`: you can climb it
  from the doors in the west side of its base to the top platform, so keep the stairs clear. They use the helpers in `kit.py` (`box`, `beam`, `tube`, `lathe`, `tank`, `pipe`, `truss`, `rack`, `rail`, `stair`...).
- Village plan: `village.py` draws `work/sat/village.json`, which `make_village.py` makes from OpenStreetMap, lidar and imagery.
- Build lot: `buildlot.py` holds the streets, plots, paint and equipment in the lot's own grid (`site(e, n)` in `production_plan.py`);
  `props.py` draws the vehicles and stands; `buildyard.py` has the fixed buildings and tanks; `shore.py` the verge, lagoon and mudflats.
- Surfaces: `kit.py` has the base colours (`COL`), `materials.py` has everything else (metal, roughness, weathering,
  daylight). Blender and the viewer both read it, so tune looks there. `concrete.py` has the joints, tie holes,
  stains and pores of slabs and walls: one formula that becomes Blender nodes and GLSL. The only images are the ones
  `textures.py` draws by code for the production site (panes, seams, slab joints).
- Sky: `sky.py` has the clouds; `viewer/index.html` repeats its formula in GLSL, so change both together.
- Walking: `viewer/solid.js` makes the drawn meshes something to stand on and bump into, so models need no extra data. Materials you pass
  through (plants, dials, tubing) are in its `SOFT` list. A ladder can be climbed when it has 3 or more level rungs, at most 7 cm thick and 18 to 46 cm apart.
  `viewer/walk.js` walks; `viewer/run.js` moves the same body by the rules of a shooter (sliding, hopping, vaulting), with all its numbers at the top.
  `node --test viewer/run.test.mjs` checks them in a few seconds.
- Effects: `effects.py` makes `GRP_effects` (vapour, spray, flame, smoke, steam) as procedural volumes. The `AMOUNT` and `WHERE` tables
  hold the key frames; those at 1, 150, 300, 500 and 700 were read off the video, the rest are guesses. EEVEE's volumes throw no shadow
  on surfaces, so invisible `fx_shadow_*` balls at the same places do. Off by default: only `look.py` adds it, for `frame=` views;
  `LOOK_FX=0` turns it off. A 960x540 frame takes 25 to 40 s on a Mac; use `LOOK_SIZE=480x270` to check motion.
- `uv run --no-sync python scripts/build3.py -- out.blend [module ...]` builds all or some models and adds the animated camera. `.blend` files are generated, never committed.
- Camera: `work/w3/cams.json`, per frame `{Rt (world->camera 4x4), f, cx, cy, k1}` for a 960x540 image, f = 1950 px.
  Project: `p = Rt @ X`, `u = cx + f*px/(-pz)`, `v = cy - f*py/(-pz)`. Treat it as fixed: it is what the models were measured with.
- Sun: azimuth -112.3 deg (counter-clockwise from +x), elevation 23.2 deg, measured from tank shadows.
- Facts to keep: the booster is 9 m wide with **three** grid fins 90 deg apart; the pit has 5 + 6 horizontal tanks.

## Checking against the video
The video is not in the repo. Get your own copy from SpaceX's post (https://x.com/i/status/2131794819584491979) and save it as
`reference/b23_static_fire.mp4`. You also need `ffmpeg`. These comparisons are for your own checking; do not publish them.
- `scripts/round3.sh` builds, renders untextured views to `work/w3/clay/`, and writes `work/w3/cmp_f{1,300,700}.jpg` (video | render | blend).
  An optional argument adds views: `"name:x,y,z,tx,ty,tz,fov ..."`.
- `uv run --no-sync python scripts/look.py -- work/scene_w3.blend out_dir f1:frame=1 name:x,y,z,tx,ty,tz,fov` renders the materials in daylight, with effects in `frame=` views.
- `uv run --no-sync python scripts/cmp3.py render.jpg frame x0 y0 x1 y1 out.jpg` zooms in on a region (960-px units).
- `scripts/w3.py` measures: `on(frame, (u,v), axis, value)` puts a pixel on a plane; `solve(...)` triangulates from several frames; `vid(frame, X)` projects.
- Check early, middle and late frames. A fit that only used early frames once hid a tank farm that was 29 m too deep.

## Code style
Ruff's formatter decides layout. One statement per line, explicit imports (no `import *`), and names a stranger can follow.
A cleanup PR must not move geometry: say how you compared before and after.

## Machine safety
`check.sh`, `round3.sh` and `evidence.py` already limit parallel jobs, and cap memory on Linux. Wrap other heavy commands in `scripts/slot.sh`.
