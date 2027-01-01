import { useEffect, useRef, type RefObject } from "react";
import type { Status } from "../state/session";

const SIZE = 88;
/** Rings of dots around a centre dot: [count, radius]. */
const RINGS = [[1, 0], [6, 11], [12, 22], [18, 33]] as const;
const DOTS = RINGS.flatMap(([count, radius], ring) =>
  Array.from({ length: count }, (_, i) => ({ ring, radius, angle: (i / count) * Math.PI * 2 })),
);
const ANIMATED: Status[] = ["loading", "listening", "transcribing", "thinking", "speaking"];

/**
 * The face of Dots. Listening follows the real microphone level; the other
 * motions show which stage is running. Still states draw once and stop.
 */
export function DotField({ status, level }: { status: Status; level: RefObject<number> }) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext("2d");
    if (!element || !context) return;

    const scale = window.devicePixelRatio || 1;
    element.width = element.height = SIZE * scale;
    context.setTransform(scale, 0, 0, scale, 0, 0);
    const colour = getComputedStyle(element).color;
    const still =
      !ANIMATED.includes(status) || window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let frame = 0;
    let previous = 0;
    let loudness = 0;

    const draw = (time: number) => {
      // 30 fps is smooth enough and halves the work.
      if (!still) frame = requestAnimationFrame(draw);
      if (!still && time - previous < 32) return;
      previous = time;
      const t = still ? 0 : time / 1000;
      loudness += ((level.current ?? 0) - loudness) * 0.35;

      context.clearRect(0, 0, SIZE, SIZE);
      context.fillStyle = colour;

      for (const { ring, radius, angle } of DOTS) {
        let size = 2.1 - ring * 0.2;
        let reach = radius;
        let alpha = 0.75 - ring * 0.15;
        const x0 = Math.cos(angle) * radius;

        if (status === "listening") {
          const push = loudness * (ring / 3);
          reach += push * 7 + Math.sin(t * 2 - ring) * 0.7;
          size += loudness * 1.6 * (1 - ring / 5);
          alpha += loudness * 0.5;
        } else if (status === "thinking" || status === "transcribing") {
          const sweep = Math.max(0, Math.cos(angle - t * 4 + ring * 0.7)) ** 3;
          alpha = 0.18 + sweep * 0.8;
          size += sweep;
        } else if (status === "speaking") {
          const wave = Math.sin(t * 7 - x0 / 8);
          size += Math.max(0, wave) * 1.4;
          alpha = 0.3 + (wave + 1) * 0.3;
        } else if (status === "loading") {
          alpha = 0.2 + 0.6 * Math.max(0, Math.sin(t * 3 - ring * 0.9));
        } else if (status === "error" || status === "stopped") {
          alpha = ring === 3 ? 0.45 : 0.12;
        }

        context.globalAlpha = Math.min(1, alpha);
        context.beginPath();
        context.arc(
          SIZE / 2 + Math.cos(angle) * reach,
          SIZE / 2 + Math.sin(angle) * reach,
          size,
          0,
          Math.PI * 2,
        );
        context.fill();
      }
    };

    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [status, level]);

  return <canvas ref={canvas} className="dot-field" aria-hidden="true" />;
}
