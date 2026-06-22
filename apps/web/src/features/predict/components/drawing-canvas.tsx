import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

import { cn } from "@/shared/lib/cn";

export interface DrawingCanvasHandle {
  clear: () => void;
  toDataURL: () => string;
}

interface DrawingCanvasProps {
  className?: string;
}

export const DrawingCanvas = forwardRef<DrawingCanvasHandle, DrawingCanvasProps>(
  ({ className }, ref) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const drawingRef = useRef(false);
    const lastPointRef = useRef<{ x: number; y: number } | null>(null);

    const paintBackground = () => {
      const canvas = canvasRef.current;
      if (!canvas) {
        return;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        return;
      }
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    };

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) {
        return;
      }
      const size = 320;
      canvas.width = size;
      canvas.height = size;
      paintBackground();
    }, []);

    useImperativeHandle(ref, () => ({
      clear: paintBackground,
      toDataURL: () => {
        const canvas = canvasRef.current;
        return canvas ? canvas.toDataURL("image/png") : "";
      },
    }));

    const getPoint = (event: ReactPointerEvent<HTMLCanvasElement>) => {
      const rect = event.currentTarget.getBoundingClientRect();
      return {
        x: ((event.clientX - rect.left) / rect.width) * event.currentTarget.width,
        y: ((event.clientY - rect.top) / rect.height) * event.currentTarget.height,
      };
    };

    const draw = (from: { x: number; y: number }, to: { x: number; y: number }) => {
      const canvas = canvasRef.current;
      if (!canvas) {
        return;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        return;
      }
      ctx.strokeStyle = "#111827";
      ctx.lineWidth = 18;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    };

    const onPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
      event.currentTarget.setPointerCapture(event.pointerId);
      drawingRef.current = true;
      lastPointRef.current = getPoint(event);
    };

    const onPointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
      if (!drawingRef.current || !lastPointRef.current) {
        return;
      }
      const next = getPoint(event);
      draw(lastPointRef.current, next);
      lastPointRef.current = next;
    };

    const onPointerUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
      drawingRef.current = false;
      lastPointRef.current = null;
    };

    return (
      <canvas
        ref={canvasRef}
        className={cn("aspect-square w-full rounded-lg border border-border bg-white touch-none", className)}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      />
    );
  },
);

DrawingCanvas.displayName = "DrawingCanvas";
