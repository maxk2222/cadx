import * as THREE from "three";
import type { GuideInstance, GuidePartInfo } from "../../lib/types";

/**
 * Client-side mirror of backend kiara/guide/solver.py's text-field
 * placement: a placard hovering over the assembly's silhouette hides the
 * parts it annotates — text fields live BESIDE the footprint, lifted
 * above the anchor's bbox top. All math in solver/world coords (the same
 * frame annotation.position is stored in).
 */

export const TEXT_FIELD_OUT_MM = 40.0;
export const TEXT_FIELD_OUT_FRAC = 0.35;
export const TEXT_FIELD_UP_MM = 60.0;

/** world-space AABB of a part under a 4x4 transform — mirrors
 *  solver.world_bbox (8-corner hull). */
export function worldBBox(
  part: GuidePartInfo,
  transform: number[][] | undefined,
): { mn: THREE.Vector3; mx: THREE.Vector3 } | null {
  if (!part.bbox_min || !part.bbox_max || !transform?.length) return null;
  const bmin = part.bbox_min;
  const bmax = part.bbox_max;
  const m = new THREE.Matrix4().set(
    ...(transform.flat() as Parameters<THREE.Matrix4["set"]>),
  );
  const mn = new THREE.Vector3(Infinity, Infinity, Infinity);
  const mx = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  const c = new THREE.Vector3();
  for (const x of [bmin[0], bmax[0]])
    for (const y of [bmin[1], bmax[1]])
      for (const z of [bmin[2], bmax[2]]) {
        c.set(x, y, z).applyMatrix4(m);
        mn.min(c);
        mx.max(c);
      }
  return { mn, mx };
}

/** union AABB over every placed instance whose part ships a bbox. */
export function unionBBox(
  instances: GuideInstance[],
  parts: GuidePartInfo[],
): { mn: THREE.Vector3; mx: THREE.Vector3 } | null {
  const byId = new Map(parts.map((p) => [p.id, p]));
  let mn: THREE.Vector3 | null = null;
  let mx: THREE.Vector3 | null = null;
  for (const inst of instances) {
    const part = byId.get(inst.part_id);
    if (!part) continue;
    const b = worldBBox(part, inst.transform);
    if (!b) continue;
    mn = mn ? mn.min(b.mn) : b.mn.clone();
    mx = mx ? mx.max(b.mx) : b.mx.clone();
  }
  return mn && mx ? { mn, mx } : null;
}

function comp(v: THREE.Vector3, axis: number): number {
  return axis === 0 ? v.x : axis === 1 ? v.y : v.z;
}

function setComp(v: THREE.Vector3, axis: number, val: number) {
  if (axis === 0) v.x = val;
  else if (axis === 1) v.y = val;
  else v.z = val;
}

/** mirrors solver._silhouette_exit — distance along `dir` (unit, in the
 *  horizontal plane) until `anchor` exits the AABB (first slab face). */
function silhouetteExit(
  anchor: [number, number],
  dir: [number, number],
  mn: [number, number],
  mx: [number, number],
): number {
  let t = Infinity;
  for (const a of [0, 1] as const) {
    const d = dir[a];
    if (Math.abs(d) < 1e-9) continue;
    const face = d > 0 ? mx[a] : mn[a];
    t = Math.min(t, (face - anchor[a]) / d);
  }
  return Number.isFinite(t) ? Math.max(t, 0) : 0;
}

/** mirrors solver.text_field_pos — push radially OUT of the horizontal
 *  silhouette + lift above the anchor's bbox top.
 *  anchor: top-centre of the annotated part (or assembly top centre).
 *  upAxis: 2 for the Z-up solver frame, 1 for Y-up (blender) guides. */
export function textFieldPos(
  anchor: THREE.Vector3,
  mn: THREE.Vector3,
  mx: THREE.Vector3,
  upAxis = 2,
): THREE.Vector3 {
  const h: [number, number] = upAxis === 2 ? [0, 1] : [0, 2];
  const ch: [number, number] = [
    (comp(mn, h[0]) + comp(mx, h[0])) / 2,
    (comp(mn, h[1]) + comp(mx, h[1])) / 2,
  ];
  const ah: [number, number] = [comp(anchor, h[0]), comp(anchor, h[1])];
  const mh: [number, number] = [comp(mn, h[0]), comp(mn, h[1])];
  const xh: [number, number] = [comp(mx, h[0]), comp(mx, h[1])];
  const dx = ah[0] - ch[0];
  const dy = ah[1] - ch[1];
  const n = Math.hypot(dx, dy);
  const radial: [number, number] = n > 1e-9 ? [dx / n, dy / n] : [0, 1]; // front = h[1]
  const tExit = silhouetteExit(ah, radial, mh, xh);
  const halfDiag = Math.hypot(
    (xh[0] - mh[0]) / 2,
    (xh[1] - mh[1]) / 2,
  );
  const standoff = Math.max(TEXT_FIELD_OUT_MM, TEXT_FIELD_OUT_FRAC * halfDiag);
  const out = anchor.clone();
  setComp(out, h[0], ah[0] + radial[0] * (tExit + standoff));
  setComp(out, h[1], ah[1] + radial[1] * (tExit + standoff));
  setComp(out, upAxis, comp(anchor, upAxis) + TEXT_FIELD_UP_MM);
  return out;
}

/** Full default placement: anchored instance → radial-outside the union
 *  bbox; unanchored → front of the assembly silhouette. Returns solver-
 *  frame position, or null when nothing is placed yet. */
export function defaultTextPos(
  anchorInst: GuideInstance | null,
  instances: GuideInstance[],
  parts: GuidePartInfo[],
  upAxis = 2,
): { pos: THREE.Vector3 } | null {
  const union = unionBBox(instances, parts);
  const byId = new Map(parts.map((p) => [p.id, p]));
  let anchor: THREE.Vector3 | null = null;
  const anchorPart = anchorInst ? byId.get(anchorInst.part_id) : undefined;
  if (anchorInst && anchorPart) {
    const b = worldBBox(anchorPart, anchorInst.transform);
    if (b) {
      anchor = b.mn.clone().add(b.mx).multiplyScalar(0.5);
      setComp(anchor, upAxis, comp(b.mx, upAxis));
    }
  }
  if (!anchor && !union) return null;
  if (!anchor && union) {
    anchor = union.mn.clone().add(union.mx).multiplyScalar(0.5);
    setComp(anchor, upAxis, comp(union.mx, upAxis));
  }
  if (!anchor) return null;
  const scene = union ?? { mn: anchor.clone(), mx: anchor.clone() };
  return { pos: textFieldPos(anchor, scene.mn, scene.mx, upAxis) };
}

/** mirrors solver.step_caption_pos — the synthetic step-caption placard:
 *  anchor = union top-centre of what THIS step places (or of everything
 *  visible when the step places nothing), then out of the WHOLE visible
 *  silhouette via textFieldPos so already-placed parts stay uncovered.
 *  Returns null when nothing is visible at this step. */
export function stepCaptionPos(
  step: number,
  instances: GuideInstance[],
  parts: GuidePartInfo[],
  upAxis = 2,
): THREE.Vector3 | null {
  const byId = new Map(parts.map((p) => [p.id, p]));
  let own: { mn: THREE.Vector3; mx: THREE.Vector3 } | null = null;
  let scn: { mn: THREE.Vector3; mx: THREE.Vector3 } | null = null;
  for (const inst of instances) {
    const part = byId.get(inst.part_id);
    if (!part || !inst.transform?.length) continue;
    const ps = inst.placed_in_step;
    if (ps != null && ps > step) continue;
    const b = worldBBox(part, inst.transform);
    if (!b) continue;
    scn = scn
      ? { mn: scn.mn.min(b.mn), mx: scn.mx.max(b.mx) }
      : { mn: b.mn.clone(), mx: b.mx.clone() };
    if (ps === step)
      own = own
        ? { mn: own.mn.min(b.mn), mx: own.mx.max(b.mx) }
        : { mn: b.mn.clone(), mx: b.mx.clone() };
  }
  if (!scn) return null;
  const u = own ?? scn;
  const anchor = u.mn.clone().add(u.mx).multiplyScalar(0.5);
  setComp(anchor, upAxis, comp(u.mx, upAxis));
  return textFieldPos(anchor, scn.mn, scn.mx, upAxis);
}

/** world position the placard's leader line ties to: the anchored
 *  instance's bbox-top centre (solver frame). Null when the annotation
 *  doesn't resolve to a placed instance. */
export function leaderAnchor(
  partId: string | undefined,
  instances: GuideInstance[],
  parts: GuidePartInfo[],
  upAxis = 2,
): THREE.Vector3 | null {
  if (!partId) return null;
  const inst = instances.find(
    (i) => i.id === partId || i.part_id === partId,
  );
  if (!inst) return null;
  const part = parts.find((p) => p.id === inst.part_id);
  if (!part) return null;
  const b = worldBBox(part, inst.transform);
  if (!b) return null;
  const a = b.mn.clone().add(b.mx).multiplyScalar(0.5);
  setComp(a, upAxis, comp(b.mx, upAxis));
  return a;
}
