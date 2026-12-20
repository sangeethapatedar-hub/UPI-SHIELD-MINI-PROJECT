import { useEffect, useRef } from "react";

/**
 * HexGlassBackground
 * GPU-composited HTML5 Canvas rendering a Hexwall Lite inspired
 * translucent hexagonal glass matrix over flowing blue/emerald light,
 * cursor-reactive specular highlights, and travelling grid particles.
 */
export default function HexGlassBackground({ intensity = 1 }) {
  const canvasRef = useRef(null);
  const intensityRef = useRef(intensity);

  useEffect(() => {
    intensityRef.current = intensity;
  }, [intensity]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return undefined;

    const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let prefersReduced = reducedMotionQuery.matches;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = null;
    let isPaused = document.hidden;

    const pointer = {
      x: window.innerWidth * 0.65,
      y: window.innerHeight * 0.35,
      targetX: window.innerWidth * 0.65,
      targetY: window.innerHeight * 0.35,
      active: false,
    };

    // Grid & particle state
    let hexCells = [];
    let particles = [];
    const hexRadius = 56;

    function buildGrid() {
      hexCells = [];
      const horizStep = hexRadius * 1.5;
      const vertStep = Math.sqrt(3) * hexRadius;
      const cols = Math.ceil(width / horizStep) + 3;
      const rows = Math.ceil(height / vertStep) + 3;

      for (let col = -1; col < cols; col += 1) {
        for (let row = -1; row < rows; row += 1) {
          const cx = col * horizStep;
          const cy = row * vertStep + (col % 2 !== 0 ? vertStep / 2 : 0);
          hexCells.push({
            cx,
            cy,
            phase: (col * 0.55 + row * 0.85) % (Math.PI * 2),
            depth: ((col * 17 + row * 31) % 10) / 10,
          });
        }
      }

      // Travelling particles along grid lines
      const particleCount = Math.min(34, Math.max(14, Math.floor((width * height) / 55000)));
      particles = Array.from({ length: particleCount }, (_, idx) => {
        const horizontal = idx % 2 === 0;
        return {
          horizontal,
          x: Math.random() * width,
          y: Math.random() * height,
          speed: (0.35 + Math.random() * 0.75) * (Math.random() > 0.5 ? 1 : -1),
          length: 48 + Math.random() * 90,
          emerald: idx % 3 === 0,
        };
      });
    }

    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      buildGrid();
      if (prefersReduced) {
        renderFrame(0);
      }
    }

    function traceHex(cx, cy, r) {
      ctx.beginPath();
      for (let i = 0; i < 6; i += 1) {
        const angle = (Math.PI / 3) * i;
        const px = cx + r * Math.cos(angle);
        const py = cy + r * Math.sin(angle);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
    }

    function renderFrame(timeMs) {
      const t = timeMs * 0.00045;
      const scrollRatio = Math.min(
        1,
        window.scrollY / Math.max(1, document.documentElement.scrollHeight - window.innerHeight),
      );
      const energy = Math.max(0.45, Math.min(1.25, intensityRef.current * (1 - scrollRatio * 0.18)));

      // Smooth cursor interpolation
      pointer.x += (pointer.targetX - pointer.x) * 0.06;
      pointer.y += (pointer.targetY - pointer.y) * 0.06;

      // 1. Deep navy base
      ctx.fillStyle = "#050B14";
      ctx.fillRect(0, 0, width, height);

      // 2. Flowing bioluminescent light orbs behind glass
      const orb1X = width * (0.25 + 0.16 * Math.sin(t * 0.8));
      const orb1Y = height * (0.28 + 0.14 * Math.cos(t * 0.65));
      const orb1 = ctx.createRadialGradient(orb1X, orb1Y, 20, orb1X, orb1Y, Math.max(width, height) * 0.55);
      orb1.addColorStop(0, `rgba(33, 184, 243, ${0.2 * energy})`);
      orb1.addColorStop(0.5, `rgba(13, 27, 42, ${0.12 * energy})`);
      orb1.addColorStop(1, "rgba(5, 11, 20, 0)");
      ctx.fillStyle = orb1;
      ctx.fillRect(0, 0, width, height);

      const orb2X = width * (0.76 + 0.14 * Math.cos(t * 0.7));
      const orb2Y = height * (0.65 + 0.16 * Math.sin(t * 0.55));
      const orb2 = ctx.createRadialGradient(orb2X, orb2Y, 20, orb2X, orb2Y, Math.max(width, height) * 0.52);
      orb2.addColorStop(0, `rgba(37, 214, 160, ${0.15 * energy})`);
      orb2.addColorStop(0.45, `rgba(57, 213, 232, ${0.07 * energy})`);
      orb2.addColorStop(1, "rgba(5, 11, 20, 0)");
      ctx.fillStyle = orb2;
      ctx.fillRect(0, 0, width, height);

      // 3. Cursor-reactive light
      const cursorRadius = Math.min(420, Math.max(240, width * 0.28));
      const cursorGlow = ctx.createRadialGradient(
        pointer.x,
        pointer.y,
        8,
        pointer.x,
        pointer.y,
        cursorRadius,
      );
      cursorGlow.addColorStop(0, `rgba(57, 213, 232, ${0.18 * energy})`);
      cursorGlow.addColorStop(0.5, `rgba(33, 184, 243, ${0.07 * energy})`);
      cursorGlow.addColorStop(1, "rgba(5, 11, 20, 0)");
      ctx.fillStyle = cursorGlow;
      ctx.fillRect(0, 0, width, height);

      // 4. Subtle orthogonal grid lines + moving light particles
      const gridStep = 120;
      ctx.strokeStyle = "rgba(150, 190, 220, 0.035)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0; x < width; x += gridStep) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let y = 0; y < height; y += gridStep) {
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();

      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i];
        if (!prefersReduced) {
          if (p.horizontal) {
            p.x += p.speed;
            if (p.x > width + p.length) p.x = -p.length;
            if (p.x < -p.length) p.x = width + p.length;
          } else {
            p.y += p.speed;
            if (p.y > height + p.length) p.y = -p.length;
            if (p.y < -p.length) p.y = height + p.length;
          }
        }

        const snappedX = p.horizontal ? p.x : Math.round(p.x / gridStep) * gridStep;
        const snappedY = p.horizontal ? Math.round(p.y / gridStep) * gridStep : p.y;
        const grad = p.horizontal
          ? ctx.createLinearGradient(snappedX, snappedY, snappedX + p.length, snappedY)
          : ctx.createLinearGradient(snappedX, snappedY, snappedX, snappedY + p.length);

        const color = p.emerald ? "37, 214, 160" : "33, 184, 243";
        grad.addColorStop(0, `rgba(${color}, 0)`);
        grad.addColorStop(0.5, `rgba(${color}, ${0.42 * energy})`);
        grad.addColorStop(1, `rgba(${color}, 0)`);

        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(snappedX, snappedY);
        if (p.horizontal) ctx.lineTo(snappedX + p.length, snappedY);
        else ctx.lineTo(snappedX, snappedY + p.length);
        ctx.stroke();
      }

      // 5. Translucent hexagonal glass panels with refraction & specular edges
      const innerRadius = hexRadius - 3;
      for (let i = 0; i < hexCells.length; i += 1) {
        const cell = hexCells[i];
        const dx = cell.cx - pointer.x;
        const dy = cell.cy - pointer.y;
        const dist = Math.hypot(dx, dy);
        const proximity = Math.max(0, 1 - dist / cursorRadius);
        const wave = 0.5 + 0.5 * Math.sin(t * 1.4 + cell.phase);

        const fillAlpha = (0.015 + wave * 0.02 + proximity * 0.06) * energy;
        const edgeAlpha = (0.055 + wave * 0.045 + proximity * 0.24) * energy;

        traceHex(cell.cx, cell.cy, innerRadius);
        ctx.fillStyle =
          proximity > 0.25
            ? `rgba(17, 40, 66, ${fillAlpha + 0.04})`
            : `rgba(10, 22, 38, ${fillAlpha})`;
        ctx.fill();

        ctx.lineWidth = proximity > 0.3 ? 1.25 : 0.9;
        ctx.strokeStyle =
          proximity > 0.35
            ? `rgba(57, 213, 232, ${edgeAlpha})`
            : `rgba(150, 190, 220, ${edgeAlpha})`;
        ctx.stroke();

        // Subtle glass bevel highlight on top-left facets
        if (proximity > 0.15 || cell.depth > 0.6) {
          ctx.beginPath();
          const a0 = (Math.PI / 3) * 3;
          const a1 = (Math.PI / 3) * 4;
          const a2 = (Math.PI / 3) * 5;
          ctx.moveTo(cell.cx + innerRadius * Math.cos(a0), cell.cy + innerRadius * Math.sin(a0));
          ctx.lineTo(cell.cx + innerRadius * Math.cos(a1), cell.cy + innerRadius * Math.sin(a1));
          ctx.lineTo(cell.cx + innerRadius * Math.cos(a2), cell.cy + innerRadius * Math.sin(a2));
          ctx.strokeStyle = `rgba(245, 248, 252, ${(0.03 + proximity * 0.16) * energy})`;
          ctx.lineWidth = 0.85;
          ctx.stroke();
        }
      }

      // 6. Top/bottom radial vignette for text legibility
      const vignette = ctx.createRadialGradient(
        width * 0.5,
        height * 0.45,
        Math.min(width, height) * 0.2,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.78,
      );
      vignette.addColorStop(0, "rgba(5, 11, 20, 0)");
      vignette.addColorStop(1, "rgba(5, 11, 20, 0.55)");
      ctx.fillStyle = vignette;
      ctx.fillRect(0, 0, width, height);
    }

    function loop(now) {
      if (isPaused || prefersReduced) return;
      renderFrame(now);
      rafId = window.requestAnimationFrame(loop);
    }

    function handleMouseMove(e) {
      pointer.targetX = e.clientX;
      pointer.targetY = e.clientY;
      pointer.active = true;
    }

    function handleVisibility() {
      isPaused = document.hidden;
      if (!isPaused && !prefersReduced && rafId === null) {
        rafId = window.requestAnimationFrame(loop);
      } else if (isPaused && rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function handleReducedMotion(e) {
      prefersReduced = e.matches;
      if (prefersReduced && rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
        renderFrame(0);
      } else if (!prefersReduced && !isPaused && rafId === null) {
        rafId = window.requestAnimationFrame(loop);
      }
    }

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("mousemove", handleMouseMove, { passive: true });
    document.addEventListener("visibilitychange", handleVisibility);
    reducedMotionQuery.addEventListener("change", handleReducedMotion);

    if (!prefersReduced && !isPaused) {
      rafId = window.requestAnimationFrame(loop);
    } else {
      renderFrame(0);
    }

    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", handleMouseMove);
      document.removeEventListener("visibilitychange", handleVisibility);
      reducedMotionQuery.removeEventListener("change", handleReducedMotion);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 h-full w-full"
    />
  );
}
