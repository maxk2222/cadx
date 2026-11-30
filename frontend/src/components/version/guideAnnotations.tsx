import { Html, Line } from "@react-three/drei";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import * as THREE from "three";
import type { GuideAnnotation, GuideInstance, GuidePartInfo } from "../../lib/types";
import { leaderAnchor, stepCaptionPos } from "./guidePlacement";

/**
 * Shared guide-annotation renderer — arrows with labels + free text
 * placards. Used readonly by GuideScene (GuideTab / GuidePreviewCard)
 * and with selection+editing hooks inside GuideEditor's own scene.
 */

const UP = new THREE.Vector3(0, 1, 0);

export function axisVec(a: GuideAnnotation): THREE.Vector3 {
  const v = a.approach_axis;
  if (v?.length === 3) {
    const out = new THREE.Vector3(v[0], v[1], v[2]);
    if (out.lengthSq() > 1e-9) return out.normalize();
  }
  return UP.clone();
}

/** world position an arrow's tip anchors to: the resolved mating-port
 *  position when the backend wrote one, else the instance origin. */
export function anchorPos(
  a: GuideAnnotation,
  instances: GuideInstance[],
): THREE.Vector3 | null {
  if (a.position?.length === 3) {
    return new THREE.Vector3(a.position[0], a.position[1], a.position[2]);
  }
  const inst = instances.find(
    (i) => i.id === a.part_id || i.part_id === a.part_id,
  );
  if (!inst?.transform?.length) return null;
  const t = inst.transform;
  return new THREE.Vector3(t[0][3], t[1][3], t[2][3]);
}

const SHAFT = 46;
const HEAD = 14;
const GAP = 4;
/* label standoff past the shaft end — close enough to read the binding,
 * far enough to not crowd the part the tip sits on. */
const LABEL_BACK = 34;

/** Editable label inside an drei Html overlay: click selects, double-
 *  click swaps to an input that commits on Enter/blur, Esc cancels.
 *  pointer-events stay OFF until the editor supplies handlers — a plain
 *  div would otherwise swallow orbit-drags in the readonly scene. */
function OverlayLabel({
  text,
  placeholder,
  color,
  interactive,
  onSelect,
  onEdit,
  className,
  style,
}: {
  text: string;
  placeholder?: string;
  color: string;
  interactive: boolean;
  onSelect?: () => void;
  onEdit?: (v: string) => void;
  className: string;
  style: React.CSSProperties;
}) {
  const { t } = useTranslation("version");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  if (!interactive || !editing)
    return (
      <div
        className={className + (interactive ? " cursor-pointer" : " pointer-events-none")}
        style={style}
        onClick={(e) => {
          if (!onSelect) return;
          e.stopPropagation();
          onSelect();
        }}
        onDoubleClick={(e) => {
          if (!onEdit) return;
          e.stopPropagation();
          setDraft(text);
          setEditing(true);
        }}
        title={interactive && onEdit ? t("guide_ann_dblclick_edit") : undefined}
      >
        {text || placeholder || "…"}
      </div>
    );
  return (
    <input
      autoFocus
      className="whitespace-nowrap rounded border bg-zinc-900 px-1.5 py-0.5 text-[11px] font-medium text-zinc-100 shadow-lg outline-none"
      style={{ borderColor: color, minWidth: 80 }}
      value={draft}
      placeholder={placeholder}
      onChange={(e) => setDraft(e.target.value)}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      onPointerDown={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === "Enter") {
          onEdit?.(draft);
          setEditing(false);
        } else if (e.key === "Escape") {
          setEditing(false);
        }
      }}
      onBlur={() => {
        onEdit?.(draft);
        setEditing(false);
      }}
    />
  );
}

export function AnnArrow({
  ann,
  origin,
  selected,
  onSelect,
  onEditLabel,
  innerRef,
}: {
  ann: GuideAnnotation;
  origin: THREE.Vector3;
  selected?: boolean;
  onSelect?: () => void;
  onEditLabel?: (v: string) => void;
  innerRef?: (g: THREE.Group | null) => void;
}) {
  const dir = axisVec(ann);
  const scale = ann.size ?? 1;
  const color = ann.color || (selected ? "#2b7cff" : "#f08c00");
  const quat = new THREE.Quaternion().setFromUnitVectors(UP, dir);
  return (
    <group position={origin} quaternion={quat} scale={scale} ref={innerRef}>
      {/* tip ON the part — shaft trails back along -dir (the approach path) */}
      <mesh
        position-y={-(HEAD + SHAFT / 2 + GAP)}
        onClick={(e) => {
          if (!onSelect) return;
          e.stopPropagation();
          onSelect();
        }}
      >
        <cylinderGeometry args={[1.4, 1.4, SHAFT, 10]} />
        <meshStandardMaterial color={color} />
      </mesh>
      <mesh
        position-y={-(HEAD / 2 + GAP)}
        onClick={(e) => {
          if (!onSelect) return;
          e.stopPropagation();
          onSelect();
        }}
      >
        <coneGeometry args={[4.5, HEAD, 12]} />
        <meshStandardMaterial color={color} />
      </mesh>
      {!!(ann.label || onEditLabel) && (
        <Html position={[0, -(SHAFT + HEAD + GAP + LABEL_BACK), 0]} center zIndexRange={[30, 0]}>
          <OverlayLabel
            text={ann.label ?? ""}
            color={color}
            interactive={!!onSelect}
            onSelect={onSelect}
            onEdit={onEditLabel}
            className="whitespace-nowrap rounded border px-1.5 py-0.5 text-[11px] font-medium shadow-lg"
            style={{
              background: "rgba(24,24,27,0.9)",
              borderColor: color,
              color: "#f4f4f5",
            }}
          />
        </Html>
      )}
    </group>
  );
}

export function TextPlacard({
  ann,
  anchor,
  selected,
  onSelect,
  onEditText,
  innerRef,
}: {
  ann: GuideAnnotation;
  /** world position of the bound part's bbox-top centre — leader target */
  anchor?: THREE.Vector3 | null;
  selected?: boolean;
  onSelect?: () => void;
  onEditText?: (v: string) => void;
  innerRef?: (g: THREE.Group | null) => void;
}) {
  const pos = ann.position?.length === 3 ? ann.position : [0, 0, 0];
  const color = ann.color || (selected ? "#2b7cff" : "#63e6be");
  const interactive = !!onSelect;
  return (
    // ref sits on the outer group: TransformControls writes its position,
    // commitAnn reads it back — the inner group only carries ann.size.
    <group position={pos as [number, number, number]} ref={innerRef}>
      {/* leader to the anchored part lives OUTSIDE the size-scaled group —
          ann.size is a font multiplier, scaling the line would overshoot */}
      {anchor && (
        <Line
          points={[
            [0, 0, 0],
            [anchor.x - pos[0], anchor.y - pos[1], anchor.z - pos[2]],
          ]}
          color={color}
          lineWidth={1}
          dashed
          dashSize={4}
          gapSize={3}
          transparent
          opacity={0.7}
        />
      )}
      <group scale={ann.size ?? 1}>
        {/* invisible hit-proxy so placards stay selectable in 3D space —
            14mm: large enough to actually click, still tighter than the part */}
        {onSelect && (
          <mesh
            onClick={(e) => {
              e.stopPropagation();
              onSelect();
            }}
          >
            <sphereGeometry args={[14, 8, 8]} />
            <meshBasicMaterial transparent opacity={0} depthWrite={false} />
          </mesh>
        )}
        <Html center zIndexRange={[30, 0]}>
          <OverlayLabel
            text={ann.text ?? ""}
            color={color}
            interactive={interactive}
            onSelect={onSelect}
            onEdit={onEditText}
            className="whitespace-pre-wrap rounded-lg border px-2 py-1 text-[12px] leading-snug shadow-lg"
            style={{
              background: "rgba(24,24,27,0.92)",
              borderColor: color,
              color: "#f4f4f5",
              maxWidth: 220,
            }}
          />
        </Html>
      </group>
    </group>
  );
}

/** The step caption — the step's display_text rendered IN-SCENE as a
 *  synthetic placard (same text the step card and the AR banner show).
 *  It is NOT a stored annotation: no selection, no gizmo — editing goes
 *  through onEdit (double-click → inline edit → step PATCH), or the
 *  step-card field. Position comes from stepCaptionPos (mirrors the
 *  backend's caption row). */
export function CaptionPlacard({
  pos,
  text,
  badge,
  onEdit,
}: {
  pos: THREE.Vector3;
  text: string;
  badge: string;
  onEdit?: (v: string) => void;
}) {
  const color = "#8c9bb3"; // quiet steel — the caption is scene chrome, not a note
  const interactive = !!onEdit;
  return (
    <group position={pos}>
      <Html center zIndexRange={[40, 0]}>
        <div className="flex items-start gap-1.5">
          <span className="rounded bg-[#2b7cff] px-1.5 py-0.5 text-[10px] font-bold leading-none text-white shadow-lg mt-0.5 select-none">
            {badge}
          </span>
          <OverlayLabel
            text={text}
            color={color}
            interactive={interactive}
            onEdit={onEdit}
            className="whitespace-pre-wrap rounded-lg border px-2 py-1 text-[12px] font-medium leading-snug shadow-lg"
            style={{
              background: "rgba(24,24,27,0.95)",
              borderColor: color,
              color: "#f4f4f5",
              maxWidth: 260,
            }}
          />
        </div>
      </Html>
    </group>
  );
}

/** All annotations of one step, anchored + rendered. */
export function Annotations({
  anns,
  step,
  instances,
  parts,
  selKey,
  annKey,
  onSelect,
  onEdit,
  annRef,
  upAxis = 2,
  captionText,
  onCaptionEdit,
}: {
  anns: GuideAnnotation[];
  step: number;
  instances: GuideInstance[];
  /** for leader-line anchors — needed once placards bind to bbox tops */
  parts?: GuidePartInfo[];
  selKey?: string | null;
  /** map annotation → its selection key (editor) */
  annKey?: (a: GuideAnnotation, i: number) => string;
  onSelect?: (a: GuideAnnotation, i: number) => void;
  /** inline-edit commit (editor): (annotation, patch) */
  onEdit?: (a: GuideAnnotation, i: number, patch: { label?: string; text?: string }) => void;
  annRef?: (key: string, g: THREE.Group | null) => void;
  /** 2 = solver Z-up (default), 1 = Y-up blender-mode guides */
  upAxis?: number;
  /** the step's display_text rendered as an in-scene caption placard —
   *  pass the same string the step card shows (caller falls back to
   *  step.text when display_text is empty) */
  captionText?: string | null;
  /** caption inline-edit commit (editor only): PATCHes step display_text */
  onCaptionEdit?: (v: string) => void;
}) {
  const capPos = captionText?.trim()
    ? stepCaptionPos(step, instances, parts ?? [], upAxis)
    : null;
  return (
    <>
      {capPos && (
        <CaptionPlacard
          pos={capPos}
          text={captionText!}
          badge={`S${step}`}
          onEdit={onCaptionEdit}
        />
      )}
      {anns.map((a, i) => {
        if ((a.step ?? 0) !== step) return null;
        const key = annKey ? annKey(a, i) : String(i);
        const sel = selKey != null && selKey === key;
        const selCb = onSelect ? () => onSelect(a, i) : undefined;
        const editCb = onEdit ? (patch: { label?: string; text?: string }) => onEdit(a, i, patch) : undefined;
        const refCb = annRef ? (g: THREE.Group | null) => annRef(key, g) : undefined;
        if (a.kind === "text") {
          return (
            <TextPlacard
              key={key}
              ann={a}
              anchor={parts ? leaderAnchor(a.part_id, instances, parts, upAxis) : null}
              selected={sel}
              onSelect={selCb}
              onEditText={editCb ? (v) => editCb({ text: v }) : undefined}
              innerRef={refCb}
            />
          );
        }
        const origin = anchorPos(a, instances);
        if (!origin) return null;
        return (
          <AnnArrow
            key={key}
            ann={a}
            origin={origin}
            selected={sel}
            onSelect={selCb}
            onEditLabel={editCb ? (v) => editCb({ label: v }) : undefined}
            innerRef={refCb}
          />
        );
      })}
    </>
  );
}
