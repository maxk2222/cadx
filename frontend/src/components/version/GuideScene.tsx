import { TransformControls } from "@react-three/drei";
import { Boxes, Move3d, Rotate3d } from "lucide-react";
import { useEffect, useMemo, useState, type Ref } from "react";
import { useTranslation } from "react-i18next";
import * as THREE from "three";
import { GLTFLoader } from "three-stdlib";
import type {
  GuideAnnotation,
  GuideInstance,
  GuidePartInfo,
} from "../../lib/types";
import { IconBtn } from "../ui";
import { Annotations } from "./guideAnnotations";
import { applyStepMaterials } from "./guidePalette";
import { GuideSceneShell } from "./guideSceneShell";

const meshUrl = (vid: string, pid: string) =>
  `/api/versions/${vid}/guide/parts/${encodeURIComponent(pid)}/mesh`;

/* Step palette + display frame live in ./guidePalette / ./guideFrame —
 *  shared with GuideEditor so every guide view renders parts identically. */

function cloneForStep(
  scene: THREE.Group,
  isNew: boolean,
  isSel: boolean,
): THREE.Group {
  const obj = scene.clone(true);
  applyStepMaterials(obj, {
    isNew,
    emissiveIntensity: isSel ? 0.45 : isNew ? 0.14 : 0.0,
  });
  return obj;
}

/** A placed instance: cloned part GLB under its 4x4 world transform. The
 *  outer group's local matrix IS the instance transform, so the gizmo can
 *  edit it directly and commit reads it back. */
function Instance({
  scene,
  inst,
  isNew,
  isSel,
  innerRef,
  onSelect,
}: {
  scene: THREE.Group;
  inst: GuideInstance;
  isNew: boolean;
  isSel: boolean;
  innerRef?: Ref<THREE.Group>;
  onSelect: () => void;
}) {
  const obj = useMemo(
    () => cloneForStep(scene, isNew, isSel),
    [scene, isNew, isSel],
  );
  const { pos, quat, scl } = useMemo(() => {
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const s = new THREE.Vector3();
    const m = new THREE.Matrix4();
    if (inst.transform?.length === 4)
      m.set(...(inst.transform.flat() as Parameters<THREE.Matrix4["set"]>));
    m.decompose(p, q, s);
    return { pos: p, quat: q, scl: s };
  }, [inst.transform]);
  return (
    <group
      ref={innerRef}
      position={pos}
      quaternion={quat}
      scale={scl}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      <primitive object={obj} />
    </group>
  );
}

/** Annotation arrows + text placards render via the shared
 *  guideAnnotations components (same visuals as the editor); the canvas
 *  chrome (bg/lights/grid/frame/camera) comes from guideSceneShell so the
 *  readonly view IS what the editor shows — and vice versa. */

/** Kiara-style editor canvas: cumulative assembly up to `step`, parts added
 *  by that step highlighted, click-to-select + translate/rotate gizmo whose
 *  result persists via the parent's onTransformed (PATCH). */
export default function GuideScene({
  versionId,
  parts,
  instances,
  step,
  sel,
  onSelect,
  onTransformed,
  readonly,
  annotations,
  worldFrame,
  captionText,
}: {
  versionId: string;
  parts: GuidePartInfo[];
  instances: GuideInstance[];
  step: number;
  sel: string | null;
  onSelect: (iid: string | null) => void;
  onTransformed: (iid: string, m: number[][]) => void;
  readonly?: boolean;
  annotations?: GuideAnnotation[];
  worldFrame?: "z_up" | "y_up";
  /** active step's display_text — rendered in-scene as a synthetic
   *  caption placard (same string the step card + AR banner show) */
  captionText?: string;
}) {
  const { t } = useTranslation("version");
  const meshParts = useMemo(() => parts.filter((p) => p.has_mesh), [parts]);
  const urls = useMemo(
    () => meshParts.map((p) => meshUrl(versionId, p.id)),
    [versionId, meshParts],
  );
  if (!urls.length)
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 text-sm text-faint">
        <Boxes className="h-8 w-8" />
        {t("guide_no_meshes")}
      </div>
    );
  return (
    <SceneInner
      key={urls.join("|")}
      urls={urls}
      meshParts={meshParts}
      parts={parts}
      instances={instances}
      step={step}
      sel={sel}
      onSelect={onSelect}
      onTransformed={onTransformed}
      readonly={readonly}
      annotations={annotations}
      worldFrame={worldFrame}
      captionText={captionText}
      t={t}
    />
  );
}

function SceneInner({
  urls,
  meshParts,
  parts,
  instances,
  step,
  sel,
  onSelect,
  onTransformed,
  readonly,
  annotations,
  worldFrame,
  captionText,
  t,
}: {
  urls: string[];
  meshParts: GuidePartInfo[];
  /** full parts list — leader-line anchors need bboxes incl. non-mesh */
  parts: GuidePartInfo[];
  instances: GuideInstance[];
  step: number;
  sel: string | null;
  onSelect: (iid: string | null) => void;
  onTransformed: (iid: string, m: number[][]) => void;
  readonly?: boolean;
  annotations?: GuideAnnotation[];
  worldFrame?: "z_up" | "y_up";
  captionText?: string;
  t: (k: string, o?: Record<string, unknown>) => string;
}) {
  // manual loading instead of useLoader: a single 404/malformed mesh must
  // degrade to an empty group, not throw past the ErrorBoundary and kill
  // the whole page (observed: generated parts whose mesh path points
  // outside the guide dir)
  const [gltfs, setGltfs] = useState<(THREE.Group | null)[]>([]);
  useEffect(() => {
    let alive = true;
    const loader = new GLTFLoader();
    setGltfs(new Array(urls.length).fill(null));
    urls.forEach((u, i) => {
      loader
        .loadAsync(u)
        .then((g) => {
          if (alive)
            setGltfs((prev) => {
              const next = [...prev];
              next[i] = g.scene;
              return next;
            });
        })
        .catch(() => {
          // missing/corrupt mesh — leave the slot empty, other parts still show
        });
    });
    return () => {
      alive = false;
    };
  }, [urls]);
  const scenes = useMemo(
    () =>
      Object.fromEntries(
        meshParts.map((p, i) => [p.id, gltfs[i] ?? new THREE.Group()]),
      ),
    [meshParts, gltfs],
  );
  const [selObj, setSelObj] = useState<THREE.Group | null>(null);
  const [mode, setMode] = useState<"translate" | "rotate">("translate");

  const visible = instances.filter((i) => (i.placed_in_step ?? 0) <= step);

  const commit = () => {
    if (!selObj || !sel) return;
    selObj.updateMatrix();
    const e = selObj.matrix.elements; // column-major → row-major 4x4
    onTransformed(sel, [
      [e[0], e[4], e[8], e[12]],
      [e[1], e[5], e[9], e[13]],
      [e[2], e[6], e[10], e[14]],
      [e[3], e[7], e[11], e[15]],
    ]);
  };

  return (
    <div className="relative h-full w-full">
      <GuideSceneShell
        worldFrame={worldFrame}
        fitKey={step}
        onPointerMissed={() => onSelect(null)}
        overlays={
          selObj && !readonly ? (
            <TransformControls object={selObj} mode={mode} onMouseUp={commit} />
          ) : undefined
        }
      >
        {(contentRef) => (
          <>
            <group ref={contentRef}>
              {visible.map((i) => (
                <Instance
                  key={i.id}
                  scene={scenes[i.part_id] ?? new THREE.Group()}
                  inst={i}
                  isNew={(i.placed_in_step ?? 0) === step}
                  isSel={i.id === sel}
                  innerRef={i.id === sel ? setSelObj : undefined}
                  onSelect={() => onSelect(i.id)}
                />
              ))}
            </group>
            <Annotations
              anns={annotations ?? []}
              step={step}
              instances={visible}
              parts={parts}
              upAxis={worldFrame === "y_up" ? 1 : 2}
              captionText={captionText}
            />
          </>
        )}
      </GuideSceneShell>

      {!readonly && (
        <div className="absolute right-2 top-2 flex gap-1">
          <IconBtn
            title={t("guide_move")}
            onClick={() => setMode("translate")}
            className={`bg-panel/80 backdrop-blur ${mode === "translate" ? "text-brand-400" : ""}`}
          >
            <Move3d className="h-4 w-4" />
          </IconBtn>
          <IconBtn
            title={t("guide_rot")}
            onClick={() => setMode("rotate")}
            className={`bg-panel/80 backdrop-blur ${mode === "rotate" ? "text-brand-400" : ""}`}
          >
            <Rotate3d className="h-4 w-4" />
          </IconBtn>
        </div>
      )}
    </div>
  );
}
