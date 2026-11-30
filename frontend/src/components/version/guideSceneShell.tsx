import { Grid, OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useRef, useState, type ReactNode, type Ref } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import WebGLGate from "../common/WebGLGate";
import { FRONT_YAW_ROT, ZUP_DISPLAY_ROT } from "./guideFrame";

/** Ground plane that always stays subtly visible: sized and faded from
 *  the scene bbox instead of a fixed 800mm guess, parked at the
 *  assembly's underside, dark-quiet colors on the #0b0d12 background. */
export function AdaptiveGrid({
  content,
  fitKey,
}: {
  content: Ref<THREE.Group>;
  fitKey?: unknown;
}) {
  const [cfg, setCfg] = useState<{
    size: number;
    cell: number;
    section: number;
    fade: number;
    y: number;
  } | null>(null);
  useEffect(() => {
    const grp = content && (content as React.RefObject<THREE.Group>).current;
    if (!grp) return;
    const box = new THREE.Box3().setFromObject(grp);
    if (box.isEmpty()) return;
    const diag = Math.max(box.getSize(new THREE.Vector3()).length(), 1);
    const size = Math.ceil(diag * 3);
    setCfg({
      size,
      cell: Math.max(Math.round(size / 40), 1),
      section: Math.max(Math.round(size / 8), 10),
      fade: diag * 3.5,
      y: box.min.y - 0.5,
    });
  }, [content, fitKey]);
  if (!cfg) return null;
  return (
    <Grid
      position={[0, cfg.y, 0]}
      args={[cfg.size, cfg.size]}
      cellSize={cfg.cell}
      sectionSize={cfg.section}
      cellColor="#1d222b"
      sectionColor="#2b3140"
      fadeDistance={cfg.fade}
      fadeStrength={1.2}
    />
  );
}

/** Frame the camera on the placed assembly's world bbox: without this the
 *  three.js defaults (near 0.1 / far 2000, camera aimed at the origin) clip
 *  millimetre assemblies on zoom and show an empty view for off-origin
 *  placements. Distance controls the clip planes, never hardcoded. The
 *  +Z-octant start dir is deliberate: after the front-yaw wrapper the
 *  operator face points +Z, so the default view IS the manual's front. */
export function CameraFit({
  content,
  fitKey,
}: {
  content: Ref<THREE.Group>;
  fitKey?: unknown;
}) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as {
    target?: THREE.Vector3;
    minDistance?: number;
    maxDistance?: number;
    update?: () => void;
  } | null;
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    const grp = content && (content as React.RefObject<THREE.Group>).current;
    if (!grp) return;
    let raf = 0;
    const fit = () => {
      const box = new THREE.Box3().setFromObject(grp);
      if (box.isEmpty()) {
        // meshes mount async — retry until real geometry exists, otherwise
        // the camera stays aimed at the origin and crops off-origin parts
        raf = requestAnimationFrame(fit);
        return;
      }
      raf = 0;
      const center = box.getCenter(new THREE.Vector3());
      const diag = Math.max(box.getSize(new THREE.Vector3()).length(), 1);
      const dist = diag * 1.35;
      const dir = new THREE.Vector3(0.55, 0.45, 0.7).normalize();
      camera.position.copy(center).addScaledVector(dir, dist);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.near = Math.max(diag / 500, 0.01);
        camera.far = Math.max(diag * 20, 1000);
        camera.updateProjectionMatrix();
      }
      if (controls) {
        controls.target?.copy(center);
        if ("minDistance" in controls) controls.minDistance = diag * 0.05;
        if ("maxDistance" in controls) controls.maxDistance = diag * 8;
        controls.update?.();
      }
      invalidate();
    };
    fit();
    return () => {
      if (raf) cancelAnimationFrame(raf);
    };
  }, [camera, controls, content, invalidate, fitKey]);
  return null;
}

/** The guide's canonical 3D chrome — ONE canvas setup shared by the
 *  readonly guide (GuideTab/GuidePreviewCard) AND the editor, so the
 *  editor's viewport is WYSIWYG-identical to the published guide: same
 *  background, lights, adaptive grid, world-frame wrappers, camera fit
 *  and orbit controls. Editing affordances (gizmos, hit proxies,
 *  context menus) layer in via `children`/`overlays` — they are
 *  interaction, never scene elements.
 *
 *  Content contract: `children` renders INSIDE the display-frame wrapper
 *  (Z-up solver → Y-up display). It receives `contentRef` — the caller
 *  wraps its placed-parts group in it so AdaptiveGrid/CameraFit measure
 *  real geometry only (annotations and pivots stay out of the fit). */
export function GuideSceneShell({
  worldFrame = "z_up",
  fitKey,
  canvasKey = "",
  frameloop = "demand",
  onPointerMissed,
  gl,
  onCreated,
  children,
  overlays,
  controlsRef,
}: {
  worldFrame?: "z_up" | "y_up";
  /** re-fit trigger — typically the active step number */
  fitKey?: unknown;
  /** extra remount key segment (e.g. mesh url set) */
  canvasKey?: string;
  frameloop?: "demand" | "always";
  onPointerMissed?: (e: MouseEvent) => void;
  /** gl props passthrough — the editor needs preserveDrawingBuffer for
      viewport snapshots */
  gl?: Record<string, unknown>;
  onCreated?: (gl: THREE.WebGLRenderer) => void;
  /** wrapper-level scene content: render prop receiving the contentRef
      the grid + camera fit measure (caller wraps its parts in it) */
  children?: ReactNode | ((contentRef: Ref<THREE.Group>) => ReactNode);
  /** canvas-level extras AFTER the display wrappers — TransformControls
      and other gizmos that must live outside the rotated content */
  overlays?: ReactNode;
  controlsRef?: Ref<OrbitControlsImpl>;
}) {
  const [ctxLost, setCtxLost] = useState(0);
  const contentRef = useRef<THREE.Group>(null);
  return (
    <div className="relative h-full w-full">
      <WebGLGate>
        <Canvas
          key={`${canvasKey}:${ctxLost}`}
          frameloop={frameloop}
          dpr={[1, 2]}
          camera={{ position: [220, 180, 260], fov: 40 }}
          onPointerMissed={onPointerMissed}
          onCreated={({ gl: g }) => {
            onCreated?.(g);
            g.domElement.addEventListener("webglcontextlost", (e) => {
              e.preventDefault();
              setCtxLost((n) => n + 1);
            });
          }}
          gl={gl}
        >
          <color attach="background" args={["#0b0d12"]} />
          <ambientLight intensity={0.6} />
          <directionalLight position={[140, 220, 160]} intensity={1.1} />
          <directionalLight position={[-120, 80, -140]} intensity={0.35} />
          <AdaptiveGrid content={contentRef} fitKey={fitKey} />
          {/* Z-up solver world -> Y-up display + front-yaw: rotate the whole
              world (parts + annotations + pivots) once, never each
              transform. The outer yaw puts the +Y working face toward the
              default camera — operator-left lands screen-left like the
              manual figure. */}
          <group rotation={worldFrame === "y_up" ? [0, 0, 0] : FRONT_YAW_ROT}>
            <group
              rotation={worldFrame === "y_up" ? [0, 0, 0] : ZUP_DISPLAY_ROT}
            >
              {typeof children === "function" ? children(contentRef) : children}
            </group>
          </group>
          <CameraFit content={contentRef} fitKey={fitKey} />
          {overlays}
          <OrbitControls
            makeDefault
            ref={controlsRef as never}
            enableDamping
            dampingFactor={0.1}
            zoomToCursor
          />
        </Canvas>
      </WebGLGate>
    </div>
  );
}
