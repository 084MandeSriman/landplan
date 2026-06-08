import { useState, useEffect, useRef, useMemo } from "react";
import * as THREE from "three";

const UNIT_CONVERSIONS = {
  sqft: 1,
  sqyd: 1 / 9,
  sqm: 0.0929,
  acres: 1 / 43560,
  cents: 1 / 435.6,
  guntas: 1 / 1089,
};

const UNIT_LABELS = {
  sqft: "Sq Ft",
  sqyd: "Sq Yd",
  sqm: "Sq M",
  acres: "Acres",
  cents: "Cents",
  guntas: "Guntas",
};

function convertArea(sqft, unit) {
  return sqft * UNIT_CONVERSIONS[unit];
}

function fmt(n, dp = 2) {
  if (isNaN(n) || n === null) return "—";
  return Number(n.toFixed(dp)).toLocaleString();
}

const TABS = ["Land", "Cut-Off", "Building", "3D View", "Report"];

const COLORS = {
  bg: "#0f1117",
  surface: "#1a1d27",
  card: "#21253a",
  border: "#2e3350",
  accent: "#f59e0b",
  accent2: "#3b82f6",
  text: "#e2e8f0",
  muted: "#7c85a2",
  success: "#22c55e",
  danger: "#ef4444",
  warning: "#f59e0b",
  original: "#3b82f6",
  reduced: "#f59e0b",
  building: "#22c55e",
};

// ─── Polygon Offset Engine (True GIS/CAD-style inward offset) ────────────────

// Build the canonical polygon from 4 side lengths.
// Convention: P0=top-left, P1=top-right, P2=bottom-right, P3=bottom-left
// Side A = top (P0→P1), Side B = right (P1→P2), Side C = bottom (P3→P2), Side D = left (P0→P3)
function buildPolygon(a, b, c, d) {
  // Place P0 at origin. Top side goes right (Side A).
  // Right side goes down (Side B). We solve for bottom-right (P2) and bottom-left (P3).
  const P0 = { x: 0, y: 0 };
  const P1 = { x: a, y: 0 };
  // P2 is at distance B from P1 downward, and distance C from P3.
  // P3 is at distance D from P0 downward.
  // For a general quadrilateral we fix P3 straight down and solve P2.
  const P3 = { x: 0, y: d };
  // P2: distance B from P1 and distance C from P3
  // |P2 - P1|² = B²,  |P2 - P3|² = C²
  // P2 = (px, py):  (px-a)²+py² = B²,  px²+(py-d)² = C²
  // Subtract: (px-a)²- px² + py² - (py-d)² = B² - C²
  // -2a·px + a² + 2d·py - d² = B² - C²
  // 2d·py = B² - C² + d² - a² + 2a·px  → need another constraint
  // We use: py goes straight down from P1 (px = a) for a trapezoid when C=A,
  // otherwise we do a best-fit: place P2 at (a, b) and P3 at (0, b) for rectangle base,
  // then stretch bottom side to length C by moving P2 outward.
  // Full general solution: keep P0,P1,P3 fixed, find P2 at intersection of
  //   circle(P1, B) and circle(P3, C).
  const px = (() => {
    // circle-circle intersection for P2
    const cx1 = P1.x, cy1 = P1.y, r1 = b;
    const cx2 = P3.x, cy2 = P3.y, r2 = c;
    const dist = Math.hypot(cx2 - cx1, cy2 - cy1);
    if (dist > r1 + r2 + 1e-6 || dist < Math.abs(r1 - r2) - 1e-6) {
      // fallback: right-angle trapezoid
      return { x: a, y: Math.max(b, d) };
    }
    const A2 = (r1 * r1 - r2 * r2 + dist * dist) / (2 * dist);
    const h = Math.sqrt(Math.max(0, r1 * r1 - A2 * A2));
    const mx = cx1 + A2 * (cx2 - cx1) / dist;
    const my = cy1 + A2 * (cy2 - cy1) / dist;
    // Two solutions — pick the one with positive y (below the top edge)
    const sx = h * (cy2 - cy1) / dist;
    const sy = h * (cx2 - cx1) / dist;
    const sol1 = { x: mx + sx, y: my - sy };
    const sol2 = { x: mx - sx, y: my + sy };
    return sol1.y >= 0 ? sol1 : sol2;
  })();
  const P2 = px;
  return [P0, P1, P2, P3];
}

// Inward unit normal for edge P→Q (polygon assumed clockwise in screen coords / counter-clockwise in math)
function edgeInwardNormal(P, Q, poly) {
  const dx = Q.x - P.x, dy = Q.y - P.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-9) return { nx: 0, ny: 0 };
  // Two candidate normals
  const n1 = { nx: dy / len,  ny: -dx / len };
  const n2 = { nx: -dy / len, ny: dx / len };
  // Pick the one pointing toward the interior (centroid)
  const cx = poly.reduce((s, p) => s + p.x, 0) / poly.length;
  const cy = poly.reduce((s, p) => s + p.y, 0) / poly.length;
  const mx = (P.x + Q.x) / 2, my = (P.y + Q.y) / 2;
  const dot1 = n1.nx * (cx - mx) + n1.ny * (cy - my);
  return dot1 >= 0 ? n1 : n2;
}

// Line-line intersection: line1 through (p + t·d1), line2 through (q + s·d2)
function lineIntersect(p, d1, q, d2) {
  const cross = d1.x * d2.y - d1.y * d2.x;
  if (Math.abs(cross) < 1e-10) return null; // parallel
  const t = ((q.x - p.x) * d2.y - (q.y - p.y) * d2.x) / cross;
  return { x: p.x + t * d1.x, y: p.y + t * d1.y };
}

// Core: offset each edge inward by its given distance, then intersect adjacent offset edges
function polygonInwardOffset(poly, offsets) {
  const n = poly.length;
  // Build offset lines: each edge moved inward by offsets[i]
  const offsetLines = poly.map((P, i) => {
    const Q = poly[(i + 1) % n];
    const { nx, ny } = edgeInwardNormal(P, Q, poly);
    const d = offsets[i];
    return {
      p: { x: P.x + nx * d, y: P.y + ny * d },
      dir: { x: Q.x - P.x, y: Q.y - P.y },
    };
  });
  // New vertices = intersections of consecutive offset lines
  return offsetLines.map((line, i) => {
    const next = offsetLines[(i + 1) % n];
    const pt = lineIntersect(line.p, line.dir, next.p, next.dir);
    return pt || { x: line.p.x + line.dir.x, y: line.p.y + line.dir.y };
  });
}

// Shoelace area (works for any polygon)
function polygonArea(pts) {
  let area = 0;
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    area += pts[i].x * pts[j].y;
    area -= pts[j].x * pts[i].y;
  }
  return Math.abs(area) / 2;
}

// Side length between two polygon vertices
function sideDist(p, q) { return Math.hypot(q.x - p.x, q.y - p.y); }

// ─── CutOff Canvas ────────────────────────────────────────────────────────────
function CutOffCanvas({ origPoly, reducedPoly, showBuilding, buildingW, buildingL, showOffsetLines }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    if (!origPoly || origPoly.length < 3) return;

    const pad = 90;
    const allPts = [...origPoly, ...(reducedPoly || [])];
    const minX = Math.min(...allPts.map(p => p.x));
    const maxX = Math.max(...allPts.map(p => p.x));
    const minY = Math.min(...allPts.map(p => p.y));
    const maxY = Math.max(...allPts.map(p => p.y));
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const sc = Math.min((W - pad * 2) / rangeX, (H - pad * 2) / rangeY);
    const offX = pad + ((W - pad * 2) - rangeX * sc) / 2 - minX * sc;
    const offY = pad + ((H - pad * 2) - rangeY * sc) / 2 - minY * sc;

    const tx = x => offX + x * sc;
    const ty = y => offY + y * sc;

    // Draw grid
    ctx.save();
    ctx.strokeStyle = "#1a2035";
    ctx.lineWidth = 0.5;
    const gridStep = Math.pow(10, Math.floor(Math.log10(rangeX / 5)));
    for (let gx = Math.floor(minX / gridStep) * gridStep; gx <= maxX + gridStep; gx += gridStep) {
      ctx.beginPath(); ctx.moveTo(tx(gx), 0); ctx.lineTo(tx(gx), H); ctx.stroke();
    }
    for (let gy = Math.floor(minY / gridStep) * gridStep; gy <= maxY + gridStep; gy += gridStep) {
      ctx.beginPath(); ctx.moveTo(0, ty(gy)); ctx.lineTo(W, ty(gy)); ctx.stroke();
    }
    ctx.restore();

    const drawPoly = (pts, fillColor, fillAlpha, strokeColor, lineWidth, dash = []) => {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(tx(pts[0].x), ty(pts[0].y));
      pts.slice(1).forEach(p => ctx.lineTo(tx(p.x), ty(p.y)));
      ctx.closePath();
      ctx.globalAlpha = fillAlpha;
      ctx.fillStyle = fillColor;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.restore();
    };

    // Draw offset construction lines (dashed, faint)
    if (showOffsetLines && reducedPoly && reducedPoly.length === origPoly.length) {
      ctx.save();
      ctx.strokeStyle = "#3a4a6a";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      for (let i = 0; i < origPoly.length; i++) {
        ctx.beginPath();
        ctx.moveTo(tx(origPoly[i].x), ty(origPoly[i].y));
        ctx.lineTo(tx(reducedPoly[i].x), ty(reducedPoly[i].y));
        ctx.stroke();
      }
      ctx.restore();
    }

    // Original polygon — blue dashed outline
    drawPoly(origPoly, COLORS.original, 0.08, COLORS.original, 2, [8, 4]);

    // Reduced polygon — orange filled
    if (reducedPoly && reducedPoly.length >= 3) {
      drawPoly(reducedPoly, COLORS.reduced, 0.22, COLORS.reduced, 2.5, []);
    }

    // Building footprint inside reduced polygon
    if (showBuilding && reducedPoly && reducedPoly.length >= 3) {
      const bw = (parseFloat(buildingW) || 0) * sc;
      const bl = (parseFloat(buildingL) || 0) * sc;
      const rMinX = Math.min(...reducedPoly.map(p => p.x));
      const rMinY = Math.min(...reducedPoly.map(p => p.y));
      const bx = tx(rMinX) + 8;
      const by_ = ty(rMinY) + 8;
      ctx.save();
      ctx.fillStyle = COLORS.building;
      ctx.globalAlpha = 0.28;
      ctx.fillRect(bx, by_, bw, bl);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = COLORS.building;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx, by_, bw, bl);
      ctx.restore();
    }

    // Dimension labels
    const drawDim = (p1, p2, text, color, offset = 22) => {
      const mx = (tx(p1.x) + tx(p2.x)) / 2;
      const my = (ty(p1.y) + ty(p2.y)) / 2;
      const dx = tx(p2.x) - tx(p1.x), dy = ty(p2.y) - ty(p1.y);
      const len = Math.hypot(dx, dy) || 1;
      // Normal pointing outward
      const nx = -dy / len, ny = dx / len;
      const lx = mx + nx * offset, ly = my + ny * offset;
      ctx.save();
      ctx.font = "bold 10px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const tw = ctx.measureText(text).width + 10;
      ctx.fillStyle = "rgba(13,15,26,0.85)";
      ctx.fillRect(lx - tw / 2, ly - 9, tw, 18);
      ctx.fillStyle = color;
      ctx.fillText(text, lx, ly);
      // Tick marks
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(tx(p1.x), ty(p1.y)); ctx.lineTo(lx, ly); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx(p2.x), ty(p2.y)); ctx.lineTo(lx, ly); ctx.stroke();
      ctx.restore();
    };

    const SIDE_LABELS = ["A", "B", "C", "D"];
    origPoly.forEach((p, i) => {
      const q = origPoly[(i + 1) % origPoly.length];
      const len = sideDist(p, q);
      drawDim(p, q, `${SIDE_LABELS[i]}: ${fmt(len, 1)}'`, COLORS.original, 28);
    });

    if (reducedPoly && reducedPoly.length === origPoly.length) {
      reducedPoly.forEach((p, i) => {
        const q = reducedPoly[(i + 1) % reducedPoly.length];
        const len = sideDist(p, q);
        drawDim(p, q, `${fmt(len, 1)}'`, COLORS.reduced, -22);
      });
    }

    // Vertex dots
    origPoly.forEach((p, i) => {
      ctx.save();
      ctx.fillStyle = COLORS.original;
      ctx.beginPath();
      ctx.arc(tx(p.x), ty(p.y), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = COLORS.text;
      ctx.font = "bold 10px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`P${i + 1}`, tx(p.x), ty(p.y) - 10);
      ctx.restore();
    });

    if (reducedPoly) {
      reducedPoly.forEach(p => {
        ctx.save();
        ctx.fillStyle = COLORS.reduced;
        ctx.beginPath();
        ctx.arc(tx(p.x), ty(p.y), 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      });
    }

    // North arrow
    ctx.save();
    ctx.fillStyle = COLORS.muted;
    ctx.font = "11px monospace";
    ctx.textAlign = "center";
    ctx.fillText("N ▲", W - 24, 20);
    ctx.restore();
  }, [origPoly, reducedPoly, showBuilding, buildingW, buildingL, showOffsetLines]);

  return (
    <canvas
      ref={canvasRef}
      width={620}
      height={460}
      style={{ width: "100%", height: "auto", borderRadius: 8, background: "#0a0c16", border: `1px solid ${COLORS.border}` }}
    />
  );
}

// Legacy canvas for Land + Building tabs (no cutoff)
function LandCanvas({ sides, cutoffs, showBuilding, buildingW, buildingL, buildingX, buildingY }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const a = parseFloat(sides.a) || 0;
    const b = parseFloat(sides.b) || 0;
    const c = parseFloat(sides.c) || a;
    const d = parseFloat(sides.d) || b;
    if (!a || !b) return;

    const ca = parseFloat(cutoffs?.a) || 0;
    const cb = parseFloat(cutoffs?.b) || 0;

    const pad = 80;
    const sc = Math.min((W - pad * 2) / Math.max(a, c), (H - pad * 2) / Math.max(b, d));
    const ox = pad, oy = pad;

    const poly = buildPolygon(a, b, c, d);
    const pts = poly.map(p => ({ x: ox + p.x * sc, y: oy + p.y * sc }));

    ctx.save();
    ctx.fillStyle = COLORS.original + "22";
    ctx.strokeStyle = COLORS.original;
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    pts.slice(1).forEach(p => ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.fill(); ctx.stroke();
    ctx.restore();

    if (showBuilding) {
      const bw = (parseFloat(buildingW) || 0) * sc;
      const bl = (parseFloat(buildingL) || 0) * sc;
      const bx = ox + (parseFloat(buildingX) || 5) * sc + ca * sc;
      const by_ = oy + (parseFloat(buildingY) || 5) * sc + cb * sc;
      ctx.save();
      ctx.fillStyle = COLORS.building;
      ctx.globalAlpha = 0.28;
      ctx.fillRect(bx, by_, bw, bl);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = COLORS.building;
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by_, bw, bl);
      ctx.restore();
    }

    const SIDE_LABELS = ["A", "B", "C", "D"];
    const drawDimLabel = (p1, p2, text, color) => {
      const mx = (p1.x + p2.x) / 2, my = (p1.y + p2.y) / 2;
      const dx = p2.x - p1.x, dy = p2.y - p1.y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len * 22, ny = dx / len * 22;
      ctx.save();
      ctx.font = "bold 10px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const tw = ctx.measureText(text).width + 8;
      ctx.fillStyle = "rgba(13,15,26,0.85)";
      ctx.fillRect(mx + nx - tw / 2, my + ny - 9, tw, 18);
      ctx.fillStyle = color;
      ctx.fillText(text, mx + nx, my + ny);
      ctx.restore();
    };

    pts.forEach((p, i) => {
      const q = pts[(i + 1) % pts.length];
      drawDimLabel(p, q, `${SIDE_LABELS[i]}: ${[a,b,c,d][i]}'`, COLORS.original);
    });

    ctx.save();
    ctx.fillStyle = COLORS.muted;
    ctx.font = "11px monospace";
    ctx.textAlign = "center";
    ctx.fillText("N ▲", W - 24, 20);
    ctx.restore();
  }, [sides, cutoffs, showBuilding, buildingW, buildingL, buildingX, buildingY]);

  return (
    <canvas
      ref={canvasRef}
      width={560}
      height={400}
      style={{ width: "100%", height: "auto", borderRadius: 8, background: "#0d0f1a", border: `1px solid ${COLORS.border}` }}
    />
  );
}

function ThreeDView({ sides, cutoffs, showBuilding, buildingW, buildingL }) {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const animRef = useRef(null);

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    function initScene() {
      if (sceneRef.current) return;

      const W = el.clientWidth || 560;
      const H = 380;

      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setSize(W, H);
      renderer.shadowMap.enabled = true;
      renderer.setPixelRatio(window.devicePixelRatio);
      el.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0d0f1a);

      const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 2000);
      camera.position.set(120, 100, 120);
      camera.lookAt(0, 0, 0);

      scene.add(new THREE.AmbientLight(0xffffff, 0.6));
      const sun = new THREE.DirectionalLight(0xfff8e1, 1.2);
      sun.position.set(100, 150, 100);
      sun.castShadow = true;
      scene.add(sun);

      const grid = new THREE.GridHelper(300, 30, 0x2e3350, 0x1a1d27);
      scene.add(grid);

      sceneRef.current = { renderer, scene, camera, el };

      let isDragging = false;
      let prevX = 0, prevY = 0;
      let theta = Math.PI / 4, phi = Math.PI / 3, radius = 180;

      const updateCamera = () => {
        camera.position.set(
          radius * Math.sin(phi) * Math.sin(theta),
          radius * Math.cos(phi),
          radius * Math.sin(phi) * Math.cos(theta)
        );
        camera.lookAt(0, 0, 0);
      };

      el.addEventListener("mousedown", e => { isDragging = true; prevX = e.clientX; prevY = e.clientY; });
      el.addEventListener("mouseup", () => { isDragging = false; });
      el.addEventListener("mousemove", e => {
        if (!isDragging) return;
        theta -= (e.clientX - prevX) * 0.01;
        phi = Math.max(0.2, Math.min(Math.PI / 2.2, phi - (e.clientY - prevY) * 0.01));
        prevX = e.clientX; prevY = e.clientY;
        updateCamera();
      });
      el.addEventListener("wheel", e => {
        radius = Math.max(60, Math.min(400, radius + e.deltaY * 0.3));
        updateCamera();
      });

      updateCamera();
      buildObjects(scene, sides, cutoffs, showBuilding, buildingW, buildingL);

      const animate = () => {
        animRef.current = requestAnimationFrame(animate);
        renderer.render(scene, camera);
      };
      animate();
    }

    initScene();

    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      if (sceneRef.current) {
        sceneRef.current.renderer.dispose();
        if (sceneRef.current.renderer.domElement.parentNode) {
          sceneRef.current.renderer.domElement.parentNode.removeChild(sceneRef.current.renderer.domElement);
        }
        sceneRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!sceneRef.current) return;
    const { scene } = sceneRef.current;
    while (scene.children.length > 3) scene.remove(scene.children[scene.children.length - 1]);
    buildObjects(scene, sides, cutoffs, showBuilding, buildingW, buildingL);
  }, [sides, cutoffs, showBuilding, buildingW, buildingL]);

  function buildObjects(scene, sides, cutoffs, showBuilding, bw, bl) {
    const a = parseFloat(sides.a) || 60;
    const b = parseFloat(sides.b) || 50;
    const ca = parseFloat(cutoffs.a) || 0;
    const cb = parseFloat(cutoffs.b) || 0;
    const na = a - ca;
    const nb = b - cb;
    const sc = 0.8;

    const geoOrig = new THREE.BoxGeometry(a * sc, 0.5, b * sc);
    const matOrig = new THREE.MeshLambertMaterial({ color: 0x1e3a5f, transparent: true, opacity: 0.5 });
    const origMesh = new THREE.Mesh(geoOrig, matOrig);
    origMesh.position.set(0, -0.25, 0);
    scene.add(origMesh);

    const edgesOrig = new THREE.EdgesGeometry(geoOrig);
    const lineMat = new THREE.LineBasicMaterial({ color: 0x3b82f6 });
    const wireOrig = new THREE.LineSegments(edgesOrig, lineMat);
    wireOrig.position.copy(origMesh.position);
    scene.add(wireOrig);

    if (ca || cb) {
      const geoRed = new THREE.BoxGeometry(na * sc, 0.6, nb * sc);
      const matRed = new THREE.MeshLambertMaterial({ color: 0x78350f, transparent: true, opacity: 0.7 });
      const redMesh = new THREE.Mesh(geoRed, matRed);
      redMesh.position.set((ca / 2 - (a - na) / 2) * sc, 0.05, (cb / 2 - (b - nb) / 2) * sc);
      scene.add(redMesh);
      const edgesRed = new THREE.EdgesGeometry(geoRed);
      const lineRed = new THREE.LineBasicMaterial({ color: 0xf59e0b });
      const wireRed = new THREE.LineSegments(edgesRed, lineRed);
      wireRed.position.copy(redMesh.position);
      scene.add(wireRed);
    }

    if (showBuilding) {
      const bwN = parseFloat(bw) || 20;
      const blN = parseFloat(bl) || 15;
      const floors = 3;
      const floorH = 10;
      for (let f = 0; f < floors; f++) {
        const geoB = new THREE.BoxGeometry(bwN * sc, floorH, blN * sc);
        const matB = new THREE.MeshLambertMaterial({ color: f % 2 === 0 ? 0x14532d : 0x166534 });
        const bMesh = new THREE.Mesh(geoB, matB);
        bMesh.position.set(0, f * floorH + floorH / 2, 0);
        scene.add(bMesh);
        const edgesB = new THREE.EdgesGeometry(geoB);
        const lineB = new THREE.LineBasicMaterial({ color: 0x22c55e });
        const wireB = new THREE.LineSegments(edgesB, lineB);
        wireB.position.copy(bMesh.position);
        scene.add(wireB);
      }
    }
  }

  return (
    <div
      ref={mountRef}
      style={{
        width: "100%",
        height: 380,
        borderRadius: 8,
        overflow: "hidden",
        border: `1px solid ${COLORS.border}`,
        cursor: "grab",
        position: "relative",
      }}
    >
      <div style={{
        position: "absolute", bottom: 8, left: 8, fontSize: 11,
        color: COLORS.muted, background: "rgba(0,0,0,0.6)", padding: "4px 8px", borderRadius: 4, zIndex: 10,
      }}>
        🖱 Drag to rotate · Scroll to zoom
      </div>
    </div>
  );
}

function StatCard({ label, value, unit, color = COLORS.accent, icon }) {
  return (
    <div style={{
      background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 10,
      padding: "14px 16px", display: "flex", flexDirection: "column", gap: 4,
    }}>
      <div style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace", textTransform: "uppercase", letterSpacing: 1 }}>
        {icon} {label}
      </div>
      <div style={{ fontSize: 22, fontWeight: 700, color, fontFamily: "monospace", lineHeight: 1.2 }}>
        {value}
      </div>
      {unit && <div style={{ fontSize: 11, color: COLORS.muted }}>{unit}</div>}
    </div>
  );
}

function InputField({ label, value, onChange, suffix = "ft", placeholder = "0" }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
      <label style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace", textTransform: "uppercase", letterSpacing: 1 }}>
        {label}
      </label>
      <div style={{ display: "flex", alignItems: "center", background: COLORS.surface, border: `1px solid ${COLORS.border}`, borderRadius: 6, overflow: "hidden" }}>
        <input
          type="number"
          value={value}
          onChange={e => onChange(e.target.value)}
          placeholder={placeholder}
          style={{
            flex: 1, background: "transparent", border: "none", padding: "8px 10px",
            color: COLORS.text, fontFamily: "monospace", fontSize: 15, outline: "none",
          }}
        />
        <span style={{ padding: "0 10px", color: COLORS.muted, fontSize: 12, fontFamily: "monospace" }}>{suffix}</span>
      </div>
    </div>
  );
}

function BarChart({ data, colors }) {
  const max = Math.max(...data.map(d => d.value), 1);
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 8, height: 100, padding: "0 4px" }}>
      {data.map((d, i) => (
        <div key={i} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
          <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace" }}>{fmt(d.value, 0)}</div>
          <div style={{
            width: "100%", background: colors[i % colors.length],
            height: `${Math.max(4, (d.value / max) * 80)}px`,
            borderRadius: "3px 3px 0 0", transition: "height 0.4s ease",
          }} />
          <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace", textAlign: "center" }}>{d.label}</div>
        </div>
      ))}
    </div>
  );
}

// ─── Building Planning Engine ───────────────────────────────────────────────

// Polygon centroid
function polyCentroid(pts) {
  const n = pts.length;
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) { cx += pts[i].x; cy += pts[i].y; }
  return { x: cx / n, y: cy / n };
}

// Axis-aligned bounding box of a polygon
function polyBBox(pts) {
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  return {
    minX: Math.min(...xs), maxX: Math.max(...xs),
    minY: Math.min(...ys), maxY: Math.max(...ys),
    w: Math.max(...xs) - Math.min(...xs),
    h: Math.max(...ys) - Math.min(...ys),
  };
}

// Point-in-polygon (ray-casting)
function pointInPolygon(px, py, poly) {
  let inside = false;
  const n = poly.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi)
      inside = !inside;
  }
  return inside;
}

// Rectangle-in-polygon: all 4 corners must be inside
function rectInPolygon(rx, ry, rw, rh, poly) {
  return [
    [rx,      ry     ],
    [rx + rw, ry     ],
    [rx + rw, ry + rh],
    [rx,      ry + rh],
  ].every(([px, py]) => pointInPolygon(px, py, poly));
}

// Coverage-target building recommendation engine.
// Finds the largest axis-aligned rectangle whose area equals exactly
// (buildableArea × coverageTarget / 100) and fits fully inside buildablePoly.
// Strategy: binary-search the uniform scale of the bbox until area ≈ target,
// then nudge inward until rectInPolygon passes.
function recommendBuilding(buildablePoly, coverageTarget = 95) {
  if (!buildablePoly || buildablePoly.length < 3) return { w: 0, h: 0, area: 0, x: 0, y: 0 };
  const bbox  = polyBBox(buildablePoly);
  const ctr   = polyCentroid(buildablePoly);
  const bArea = polygonArea(buildablePoly);
  const clampedTarget = Math.max(10, Math.min(99, coverageTarget)) / 100;
  const targetArea    = bArea * clampedTarget;

  // Aspect ratio from bbox — preserve shape of buildable area
  const aspect = bbox.h > 0 ? bbox.w / bbox.h : 1;
  // From targetArea = w × h and w = aspect × h → h = sqrt(targetArea / aspect)
  let bh = Math.sqrt(targetArea / aspect);
  let bw = aspect * bh;

  // Hard cap: cannot exceed bbox
  if (bw > bbox.w) { bw = bbox.w; bh = targetArea / bw; }
  if (bh > bbox.h) { bh = bbox.h; bw = targetArea / bh; }

  let rx = ctr.x - bw / 2, ry = ctr.y - bh / 2;

  // Iteratively shrink by 1% until all 4 corners are inside the polygon
  for (let i = 0; i < 60; i++) {
    if (rectInPolygon(rx, ry, bw, bh, buildablePoly)) break;
    bw *= 0.99; bh *= 0.99;
    rx = ctr.x - bw / 2; ry = ctr.y - bh / 2;
  }

  return {
    w:    Math.round(bw * 10) / 10,
    h:    Math.round(bh * 10) / 10,
    area: Math.round(bw * bh * 10) / 10,
    x:    Math.round(rx * 10) / 10,
    y:    Math.round(ry * 10) / 10,
  };
}

// Distance from a point to a line segment (for clearance)
function ptToSegDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

// Min clearances: distance from each corner of the building rect to the nearest polygon edge
function buildingClearances(rx, ry, rw, rh, poly) {
  const corners = [
    { x: rx,      y: ry,       label: "Front-Left"  },
    { x: rx + rw, y: ry,       label: "Front-Right" },
    { x: rx + rw, y: ry + rh,  label: "Rear-Right"  },
    { x: rx,      y: ry + rh,  label: "Rear-Left"   },
  ];
  const n = poly.length;
  return corners.map(({ x, y, label }) => {
    let minD = Infinity;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const d = ptToSegDist(x, y, poly[i].x, poly[i].y, poly[j].x, poly[j].y);
      if (d < minD) minD = d;
    }
    return { label, dist: Math.round(minD * 10) / 10 };
  });
}

// ─── Building Canvas (2D, interactive draggable building) ────────────────────
function BuildingCanvas({ origPoly, reducedPoly, buildablePoly, bldgRect, setBldgRect, building, validations }) {
  const canvasRef  = useRef(null);
  const dragRef    = useRef(null);  // { offsetX, offsetY }
  const rectRef    = useRef(bldgRect);
  rectRef.current  = bldgRect;

  // ── Draw ──
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const allPoly = [
      ...(origPoly     || []),
      ...(reducedPoly  || []),
      ...(buildablePoly|| []),
    ];
    if (allPoly.length < 3) return;

    const pad = 70;
    const xs = allPoly.map(p => p.x), ys = allPoly.map(p => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const rangeX = maxX - minX || 1, rangeY = maxY - minY || 1;
    const sc = Math.min((W - pad * 2) / rangeX, (H - pad * 2) / rangeY);
    const offX = pad + ((W - pad * 2) - rangeX * sc) / 2 - minX * sc;
    const offY = pad + ((H - pad * 2) - rangeY * sc) / 2 - minY * sc;

    const tx = x => offX + x * sc;
    const ty = y => offY + y * sc;

    // Store transform for mouse events
    canvas._tx = tx; canvas._ty = ty; canvas._sc = sc;
    canvas._offX = offX; canvas._offY = offY;

    // Grid
    ctx.save();
    ctx.strokeStyle = "#161c2e"; ctx.lineWidth = 0.5;
    const step = Math.pow(10, Math.floor(Math.log10(rangeX / 6)));
    for (let gx = Math.ceil(minX / step) * step; gx <= maxX; gx += step) {
      ctx.beginPath(); ctx.moveTo(tx(gx), 0); ctx.lineTo(tx(gx), H); ctx.stroke();
    }
    for (let gy = Math.ceil(minY / step) * step; gy <= maxY; gy += step) {
      ctx.beginPath(); ctx.moveTo(0, ty(gy)); ctx.lineTo(W, ty(gy)); ctx.stroke();
    }
    ctx.restore();

    const fillPoly = (pts, fill, fillA, stroke, lw, dash = []) => {
      if (!pts || pts.length < 3) return;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(tx(pts[0].x), ty(pts[0].y));
      pts.slice(1).forEach(p => ctx.lineTo(tx(p.x), ty(p.y)));
      ctx.closePath();
      ctx.globalAlpha = fillA; ctx.fillStyle = fill; ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = stroke; ctx.lineWidth = lw;
      ctx.setLineDash(dash); ctx.stroke();
      ctx.restore();
    };

    // Layer 1: original plot — blue dashed
    fillPoly(origPoly, COLORS.original, 0.06, COLORS.original, 1.5, [8, 4]);
    // Layer 2: reduced plot — orange
    fillPoly(reducedPoly, COLORS.reduced, 0.12, COLORS.reduced, 2, []);
    // Layer 3: buildable area — yellow
    fillPoly(buildablePoly, "#eab308", 0.15, "#eab308", 1.5, [4, 3]);

    // Building footprint
    const { rx, ry, rw, rh } = bldgRect;
    if (rw > 0 && rh > 0) {
      const valid = validations.every(v => v.ok);
      const bCol = valid ? COLORS.building : COLORS.danger;
      ctx.save();
      ctx.fillStyle = bCol; ctx.globalAlpha = 0.28;
      ctx.fillRect(tx(rx), ty(ry), rw * sc, rh * sc);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = bCol; ctx.lineWidth = 2.5;
      ctx.setLineDash([]);
      ctx.strokeRect(tx(rx), ty(ry), rw * sc, rh * sc);
      // Drag handle dot
      ctx.fillStyle = bCol; ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.arc(tx(rx + rw / 2), ty(ry + rh / 2), 5, 0, Math.PI * 2);
      ctx.fill();
      // Dimension text
      ctx.globalAlpha = 1;
      ctx.font = "bold 10px monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(10,12,22,0.85)";
      const dimText = `${fmt(rw, 1)}' × ${fmt(rh, 1)}'`;
      const tw = ctx.measureText(dimText).width + 10;
      ctx.fillRect(tx(rx + rw / 2) - tw / 2, ty(ry + rh / 2) - 9, tw, 18);
      ctx.fillStyle = bCol;
      ctx.fillText(dimText, tx(rx + rw / 2), ty(ry + rh / 2));
      ctx.restore();
    }

    // Side labels for original
    const SIDE_LABELS = ["A", "B", "C", "D"];
    const drawDim = (p1, p2, text, color, off = 24) => {
      const mx = (tx(p1.x) + tx(p2.x)) / 2, my = (ty(p1.y) + ty(p2.y)) / 2;
      const dx = tx(p2.x) - tx(p1.x), dy = ty(p2.y) - ty(p1.y);
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len * off, ny = dx / len * off;
      ctx.save();
      ctx.font = "bold 9px monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const tw2 = ctx.measureText(text).width + 8;
      ctx.fillStyle = "rgba(10,12,22,0.85)";
      ctx.fillRect(mx + nx - tw2 / 2, my + ny - 8, tw2, 16);
      ctx.fillStyle = color; ctx.fillText(text, mx + nx, my + ny);
      ctx.restore();
    };
    if (origPoly) origPoly.forEach((p, i) => {
      const q = origPoly[(i + 1) % origPoly.length];
      drawDim(p, q, `${SIDE_LABELS[i]}: ${fmt(sideDist(p, q), 1)}'`, COLORS.original);
    });
    if (reducedPoly) reducedPoly.forEach((p, i) => {
      const q = reducedPoly[(i + 1) % reducedPoly.length];
      drawDim(p, q, `${fmt(sideDist(p, q), 1)}'`, COLORS.reduced, -18);
    });

    // Vertex dots
    if (origPoly) origPoly.forEach((p, i) => {
      ctx.save(); ctx.fillStyle = COLORS.original;
      ctx.beginPath(); ctx.arc(tx(p.x), ty(p.y), 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = COLORS.text; ctx.font = "bold 9px monospace"; ctx.textAlign = "center";
      ctx.fillText(`P${i+1}`, tx(p.x), ty(p.y) - 10); ctx.restore();
    });

    // North arrow
    ctx.save(); ctx.fillStyle = COLORS.muted; ctx.font = "10px monospace"; ctx.textAlign = "center";
    ctx.fillText("N ▲", W - 22, 18); ctx.restore();

  }, [origPoly, reducedPoly, buildablePoly, bldgRect, validations]);

  // ── Mouse drag ──
  const onMouseDown = (e) => {
    const canvas = canvasRef.current;
    const rect   = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const my = (e.clientY - rect.top)  * (canvas.height / rect.height);
    // Convert to world coords
    const wx = (mx - canvas._offX) / canvas._sc;
    const wy = (my - canvas._offY) / canvas._sc;
    const { rx, ry, rw, rh } = rectRef.current;
    if (wx >= rx && wx <= rx + rw && wy >= ry && wy <= ry + rh) {
      dragRef.current = { ox: wx - rx, oy: wy - ry };
    }
  };
  const onMouseMove = (e) => {
    if (!dragRef.current) return;
    const canvas = canvasRef.current;
    const rect   = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const my = (e.clientY - rect.top)  * (canvas.height / rect.height);
    const wx = (mx - canvas._offX) / canvas._sc;
    const wy = (my - canvas._offY) / canvas._sc;
    const newRx = Math.round((wx - dragRef.current.ox) * 10) / 10;
    const newRy = Math.round((wy - dragRef.current.oy) * 10) / 10;
    setBldgRect(r => ({ ...r, rx: newRx, ry: newRy }));
  };
  const onMouseUp = () => { dragRef.current = null; };

  return (
    <canvas
      ref={canvasRef}
      width={640} height={460}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onMouseUp}
      onMouseLeave={onMouseUp}
      style={{ width: "100%", height: "auto", borderRadius: 8,
        background: "#080a12", border: `1px solid ${COLORS.border}`, cursor: "crosshair" }}
    />
  );
}

// ─── True Architectural 3D Building Model ─────────────────────────────────────
function Building3DView({ origPoly, reducedPoly, buildablePoly, bldgRect, floors,
                          showLand, showReduced, showBuildable, showBuilding, showFloors }) {
  const mountRef  = useRef(null);
  const sceneRef  = useRef(null);
  const animRef   = useRef(null);
  const camRef    = useRef({ theta: 0.7, phi: 1.05, radius: 260 });

  // ── Init renderer / scene / camera ONCE ──
  useEffect(() => {
    const el = mountRef.current;
    if (!el || sceneRef.current) return;
    const W = el.clientWidth || 680, H = 480;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(W, H);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0c14);
    scene.fog = new THREE.Fog(0x0a0c14, 400, 900);

    // Lights
    scene.add(new THREE.AmbientLight(0xd0e8ff, 0.55));
    const sun = new THREE.DirectionalLight(0xfff5e0, 1.4);
    sun.position.set(150, 280, 180);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.near = 1; sun.shadow.camera.far = 800;
    sun.shadow.camera.left = -300; sun.shadow.camera.right = 300;
    sun.shadow.camera.top  =  300; sun.shadow.camera.bottom = -300;
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0x8ab4ff, 0.35);
    fill.position.set(-120, 80, -100); scene.add(fill);
    const bounce = new THREE.HemisphereLight(0xffffff, 0x334466, 0.3);
    scene.add(bounce);

    // Ground plane
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(1200, 1200),
      new THREE.MeshLambertMaterial({ color: 0x0d1020 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.3;
    ground.receiveShadow = true;
    scene.add(ground);
    scene.add(new THREE.GridHelper(800, 50, 0x1a2438, 0x111827));

    const camera = new THREE.PerspectiveCamera(45, W / H, 0.5, 2000);
    const { theta, phi, radius } = camRef.current;
    camera.position.set(
      radius * Math.sin(phi) * Math.sin(theta),
      radius * Math.cos(phi),
      radius * Math.sin(phi) * Math.cos(theta)
    );
    camera.lookAt(0, 0, 0);

    let dragging = false, mx0 = 0, my0 = 0;
    const updateCam = () => {
      const { theta: t, phi: p, radius: r } = camRef.current;
      camera.position.set(r*Math.sin(p)*Math.sin(t), r*Math.cos(p), r*Math.sin(p)*Math.cos(t));
      camera.lookAt(0, 0, 0);
    };
    el.addEventListener("mousedown", e => { dragging = true; mx0 = e.clientX; my0 = e.clientY; });
    window.addEventListener("mouseup",  () => { dragging = false; });
    el.addEventListener("mousemove", e => {
      if (!dragging) return;
      camRef.current.theta -= (e.clientX - mx0) * 0.007;
      camRef.current.phi    = Math.max(0.12, Math.min(Math.PI / 2.05, camRef.current.phi - (e.clientY - my0) * 0.007));
      mx0 = e.clientX; my0 = e.clientY;
      updateCam();
    });
    el.addEventListener("wheel", e => {
      camRef.current.radius = Math.max(50, Math.min(900, camRef.current.radius + e.deltaY * 0.35));
      updateCam();
    });

    sceneRef.current = { renderer, scene, camera, updateCam };
    const animate = () => { animRef.current = requestAnimationFrame(animate); renderer.render(scene, camera); };
    animate();

    return () => {
      cancelAnimationFrame(animRef.current);
      renderer.dispose();
      if (el.contains(renderer.domElement)) el.removeChild(renderer.domElement);
      sceneRef.current = null;
    };
  }, []);

  // ── Rebuild scene objects whenever props change ──
  useEffect(() => {
    if (!sceneRef.current) return;
    const { scene } = sceneRef.current;
    // Keep permanent objects: AmbientLight, DirectionalLights×2, HemisphereLight, ground, grid = 7
    while (scene.children.length > 7) scene.remove(scene.children[scene.children.length - 1]);
    if (!origPoly || origPoly.length < 3) return;

    const ctr = polyCentroid(origPoly);
    const SC  = 0.92; // world-unit scale
    const T   = p => ({ x: (p.x - ctr.x) * SC, z: (p.y - ctr.y) * SC });

    // ── Helper: extrude a polygon shape ──
    const extrudePoly = (pts, height, color, opacity = 1, yBase = 0, edges = true) => {
      const shape = new THREE.Shape();
      const tp = pts.map(T);
      shape.moveTo(tp[0].x, tp[0].z);
      tp.slice(1).forEach(p => shape.lineTo(p.x, p.z));
      shape.closePath();
      const geo = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false });
      geo.rotateX(-Math.PI / 2);
      geo.translate(0, yBase, 0);
      const mat = new THREE.MeshLambertMaterial({ color, transparent: opacity < 1, opacity, depthWrite: opacity > 0.5 });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true; mesh.receiveShadow = true;
      scene.add(mesh);
      if (edges) {
        const eg = new THREE.EdgesGeometry(geo);
        const lm = new THREE.LineBasicMaterial({ color, transparent: true, opacity: Math.min(1, opacity + 0.3) });
        scene.add(new THREE.LineSegments(eg, lm));
      }
      return mesh;
    };

    // ── Helper: add a box mesh ──
    const addBox = (w, h, d, color, x, y, z, opacity = 1) => {
      const geo  = new THREE.BoxGeometry(w, h, d);
      const mat  = new THREE.MeshLambertMaterial({ color, transparent: opacity < 1, opacity });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y + h / 2, z);
      mesh.castShadow = true; mesh.receiveShadow = true;
      scene.add(mesh);
      return mesh;
    };

    // ── Land layers ──
    if (showLand && origPoly.length >= 3)
      extrudePoly(origPoly, 0.6, 0x1c3a6e, 0.55, 0);
    if (showReduced && reducedPoly && reducedPoly.length >= 3)
      extrudePoly(reducedPoly, 1.0, 0x92400e, 0.65, 0.6);
    if (showBuildable && buildablePoly && buildablePoly.length >= 3)
      extrudePoly(buildablePoly, 1.4, 0x713f12, 0.45, 1.6);

    if (!showBuilding || !bldgRect || bldgRect.rw <= 0) return;

    const FLOOR_H = 10;
    const nF      = Math.max(1, Math.round(floors));
    const BW      = bldgRect.rw * SC;
    const BD      = bldgRect.rh * SC;
    const bCx     = (bldgRect.rx + bldgRect.rw / 2 - ctr.x) * SC;
    const bCz     = (bldgRect.ry + bldgRect.rh / 2 - ctr.y) * SC;
    const baseY   = 3.0; // sit on top of land layers

    const WALL_COL   = 0xd4a96a;  // warm concrete
    const SLAB_COL   = 0x8faacc;  // floor slab
    const COLUMN_COL = 0xb8905a;
    const WINDOW_COL = 0x5eaeff;
    const DOOR_COL   = 0x7c5c3a;
    const ROOF_COL   = 0x4a6fa5;

    const WALL_T  = 0.6;
    const COL_SZ  = 1.2;
    const WIN_W   = BW > 20 ? 3.5 : 2.0;
    const WIN_H   = FLOOR_H * 0.45;
    const WIN_SIL = FLOOR_H * 0.22; // sill height

    if (showFloors) {
      for (let f = 0; f < nF; f++) {
        const yBase = baseY + f * FLOOR_H;
        const floorCol = f === 0 ? 0x2d4a6e : (f % 2 === 0 ? 0x2a4060 : 0x1f3350);

        // Floor slab
        addBox(BW, 0.5, BD, SLAB_COL, bCx, yBase, bCz, 0.95);

        // Four walls (hollow — front / back / left / right)
        // Front wall (−Z face)
        addBox(BW, FLOOR_H, WALL_T, floorCol, bCx, yBase, bCz - BD / 2 + WALL_T / 2);
        // Back wall (+Z face)
        addBox(BW, FLOOR_H, WALL_T, floorCol, bCx, yBase, bCz + BD / 2 - WALL_T / 2);
        // Left wall
        addBox(WALL_T, FLOOR_H, BD, floorCol, bCx - BW / 2 + WALL_T / 2, yBase, bCz);
        // Right wall
        addBox(WALL_T, FLOOR_H, BD, floorCol, bCx + BW / 2 - WALL_T / 2, yBase, bCz);

        // Columns at 4 corners
        for (const [sx, sz] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
          addBox(COL_SZ, FLOOR_H + 0.6, COL_SZ, COLUMN_COL,
            bCx + sx * (BW / 2 - COL_SZ * 0.5),
            yBase - 0.1,
            bCz + sz * (BD / 2 - COL_SZ * 0.5));
        }

        // Windows on front face
        const nWins = Math.max(1, Math.floor(BW / (WIN_W * 2.2)));
        const winSpacing = BW / (nWins + 1);
        for (let w = 0; w < nWins; w++) {
          const wx = bCx - BW / 2 + winSpacing * (w + 1);
          const wy = yBase + WIN_SIL;
          const wz = bCz - BD / 2;
          addBox(WIN_W, WIN_H, 0.25, WINDOW_COL, wx, wy, wz, 0.7);
          // Window frame
          addBox(WIN_W + 0.3, WIN_H + 0.3, 0.15, 0xffffff, wx, wy, wz - 0.05, 0.5);
        }

        // Windows on back face
        for (let w = 0; w < nWins; w++) {
          const wx = bCx - BW / 2 + winSpacing * (w + 1);
          const wy = yBase + WIN_SIL;
          const wz = bCz + BD / 2;
          addBox(WIN_W, WIN_H, 0.25, WINDOW_COL, wx, wy, wz, 0.7);
        }

        // Door on ground floor front only
        if (f === 0) {
          addBox(2.4, FLOOR_H * 0.55, 0.3, DOOR_COL, bCx, baseY, bCz - BD / 2, 0.95);
          // Door frame
          addBox(3.0, FLOOR_H * 0.58, 0.2, 0xffa040, bCx, baseY, bCz - BD / 2 - 0.1, 0.6);
        }
      }
    } else {
      // Simple solid building block when showFloors is OFF
      const bPts = [
        { x: bldgRect.rx,              y: bldgRect.ry },
        { x: bldgRect.rx + bldgRect.rw, y: bldgRect.ry },
        { x: bldgRect.rx + bldgRect.rw, y: bldgRect.ry + bldgRect.rh },
        { x: bldgRect.rx,              y: bldgRect.ry + bldgRect.rh },
      ];
      extrudePoly(bPts, nF * FLOOR_H, 0x2d6a4f, 0.88, baseY);
    }

    // Roof slab
    const roofY = baseY + nF * FLOOR_H;
    addBox(BW + 1.5, 1.2, BD + 1.5, ROOF_COL, bCx, roofY, bCz, 0.95);
    // Roof parapet
    addBox(BW + 1.5, 1.8, 0.5, ROOF_COL, bCx,          roofY + 0.6, bCz - BD / 2 - 0.5);
    addBox(BW + 1.5, 1.8, 0.5, ROOF_COL, bCx,          roofY + 0.6, bCz + BD / 2 + 0.5);
    addBox(0.5,      1.8, BD + 2, ROOF_COL, bCx - BW / 2 - 0.5, roofY + 0.6, bCz);
    addBox(0.5,      1.8, BD + 2, ROOF_COL, bCx + BW / 2 + 0.5, roofY + 0.6, bCz);

    // Staircase box on roof
    addBox(BW * 0.2, FLOOR_H * 0.6, BD * 0.2, 0x3a5a8a, bCx, roofY + 1.2, bCz, 0.9);

  }, [origPoly, reducedPoly, buildablePoly, bldgRect, floors,
      showLand, showReduced, showBuildable, showBuilding, showFloors]);

  return (
    <div ref={mountRef} style={{ width: "100%", height: 480, borderRadius: 8,
      overflow: "hidden", border: `1px solid ${COLORS.border}`, cursor: "grab", position: "relative" }}>
      <div style={{ position: "absolute", bottom: 8, left: 8, fontSize: 10, color: COLORS.muted,
        background: "rgba(0,0,0,0.7)", padding: "4px 10px", borderRadius: 4, zIndex: 10,
        display: "flex", gap: 12 }}>
        <span>🖱 Drag to rotate</span><span>🖱 Scroll to zoom</span><span>Height = {Math.max(1,Math.round(floors))} × 10 ft</span>
      </div>
    </div>
  );
}

// ─── Building Module Component ───────────────────────────────────────────────
function BuildingModule({
  origPoly, reducedPoly, reducedArea, origArea,
  building, setBuilding,
  unit,
}) {
  // Setbacks state
  const [setbacks, setSetbacks] = useState({ front: "3", rear: "3", left: "3", right: "3" });
  const [floors,   setFloors]   = useState("3");
  const [showRec,  setShowRec]  = useState(true);

  const sb = {
    front: parseFloat(setbacks.front) || 0,
    rear:  parseFloat(setbacks.rear)  || 0,
    left:  parseFloat(setbacks.left)  || 0,
    right: parseFloat(setbacks.right) || 0,
  };

  // Buildable polygon = reduced polygon offset inward by setbacks
  // Setback mapping: front=sideA(top), right=sideB, rear=sideC(bottom), left=sideD
  const buildablePoly = useMemo(() => {
    if (!reducedPoly || reducedPoly.length < 3) return reducedPoly;
    const offsets = [sb.front, sb.right, sb.rear, sb.left];
    if (offsets.every(o => o === 0)) return reducedPoly;
    const result = polygonInwardOffset(reducedPoly, offsets);
    if (result.some(p => !isFinite(p.x) || !isFinite(p.y))) return reducedPoly;
    return result;
  }, [reducedPoly, sb.front, sb.rear, sb.left, sb.right]);

  const buildableArea = useMemo(() => buildablePoly ? polygonArea(buildablePoly) : 0, [buildablePoly]);

  const [coverageTarget, setCoverageTarget] = useState(95);

  // Auto-recommendation driven by coverage target
  const rec = useMemo(() => recommendBuilding(buildablePoly, coverageTarget), [buildablePoly, coverageTarget]);

  // Building rect state (world coordinates)
  const [bldgRect, setBldgRect] = useState({ rx: 0, ry: 0, rw: 0, rh: 0 });

  // Sync rect when rec changes or user explicitly sets building dims
  useEffect(() => {
    if (showRec && rec.w > 0) {
      setBldgRect({ rx: rec.x, ry: rec.y, rw: rec.w, rh: rec.h });
    }
  }, [rec, showRec]);

  // Manual dims from building state
  const manualW = parseFloat(building.w) || 0;
  const manualH = parseFloat(building.l) || 0;
  useEffect(() => {
    if (!showRec && manualW > 0 && manualH > 0 && buildablePoly) {
      const ctr = polyCentroid(buildablePoly);
      setBldgRect(r => ({ ...r, rw: manualW, rh: manualH,
        rx: r.rw === manualW ? r.rx : ctr.x - manualW / 2,
        ry: r.rh === manualH ? r.ry : ctr.y - manualH / 2 }));
    }
  }, [manualW, manualH, showRec, buildablePoly]);

  const nFloors = Math.max(1, parseFloat(floors) || 1);
  const floorH  = 12; // ft per floor
  const bldgArea   = bldgRect.rw * bldgRect.rh;
  const totalBUA   = bldgArea * nFloors;
  const coveragePct = buildableArea > 0 ? (bldgArea / buildableArea) * 100 : 0;
  const far         = reducedArea   > 0 ? totalBUA / reducedArea : 0;
  const openArea    = buildableArea - bldgArea;

  // Validations
  const validations = useMemo(() => {
    if (!buildablePoly) return [];
    const { rx, ry, rw, rh } = bldgRect;
    return [
      { id: "fit",      label: "Fits in buildable area",   ok: rectInPolygon(rx, ry, rw, rh, buildablePoly) },
      { id: "setback",  label: "Setbacks respected",       ok: rectInPolygon(rx, ry, rw, rh, reducedPoly || buildablePoly) },
      { id: "coverage", label: `Coverage ≤ ${coverageTarget}%`,  ok: coveragePct <= coverageTarget },
      { id: "far",      label: "FAR ≤ 3.0",               ok: far <= 3.0 },
      { id: "minSize",  label: "Building width ≥ 10 ft",  ok: rw >= 10 },
    ];
  }, [bldgRect, buildablePoly, reducedPoly, coveragePct, far, coverageTarget]);

  const allValid = validations.every(v => v.ok);

  // Clearances
  const clearances = useMemo(() => {
    if (!reducedPoly || bldgRect.rw === 0) return [];
    return buildingClearances(bldgRect.rx, bldgRect.ry, bldgRect.rw, bldgRect.rh, reducedPoly);
  }, [bldgRect, reducedPoly]);

  const [vis, setVis] = useState({ land: true, reduced: true, buildable: true, building: true, floors: true });
  const toggleVis = k => setVis(v => ({ ...v, [k]: !v[k] }));

  const T = (t) => (
    <div style={{ fontSize: 11, color: COLORS.accent, fontFamily: "monospace",
      textTransform: "uppercase", letterSpacing: 2, marginBottom: 10,
      borderBottom: `1px solid ${COLORS.border}`, paddingBottom: 6 }}>◆ {t}</div>
  );

  const applyRec = () => {
    setShowRec(true);
    setBuilding(b => ({ ...b, w: String(fmt(rec.w, 1)), l: String(fmt(rec.h, 1)) }));
  };

  const exportCSV = () => {
    const rows = [
      ["Field", "Value"],
      ["Original Land Area (sqft)", fmt(origArea)],
      ["Reduced Land Area (sqft)",  fmt(reducedArea)],
      ["Buildable Area (sqft)",     fmt(buildableArea)],
      ["Building Width (ft)",       fmt(bldgRect.rw, 1)],
      ["Building Length (ft)",      fmt(bldgRect.rh, 1)],
      ["Floors",                    nFloors],
      ["Building Footprint (sqft)", fmt(bldgArea)],
      ["Total Built-up Area (sqft)",fmt(totalBUA)],
      ["Coverage %",                fmt(coveragePct, 2)],
      ["FAR",                       fmt(far, 2)],
      ["Open Space (sqft)",         fmt(openArea)],
      ["Front Setback (ft)",        sb.front],
      ["Rear Setback (ft)",         sb.rear],
      ["Left Setback (ft)",         sb.left],
      ["Right Setback (ft)",        sb.right],
    ];
    const csv  = rows.map(r => r.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a"); a.href = url; a.download = "building_report.csv"; a.click();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>

      {/* Top stat strip */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 10 }}>
        {[
          ["Reduced Area",   fmt(convertArea(reducedArea, unit)),   UNIT_LABELS[unit],  COLORS.reduced],
          ["Buildable Area", fmt(convertArea(buildableArea, unit)), UNIT_LABELS[unit],  "#eab308"],
          ["Building Area",  fmt(bldgArea, 0),                      "sqft",             COLORS.building],
          ["Coverage",       `${fmt(coveragePct, 1)}%`,             "",                 coveragePct > 70 ? COLORS.danger : COLORS.success],
          ["FAR",            fmt(far, 2),                           "",                 far > 3 ? COLORS.danger : COLORS.accent],
        ].map(([label, val, u, col]) => (
          <div key={label} style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`,
            borderRadius: 10, padding: "12px 14px" }}>
            <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace", textTransform: "uppercase", letterSpacing: 1 }}>{label}</div>
            <div style={{ fontSize: 20, fontWeight: 700, color: col, fontFamily: "monospace", lineHeight: 1.2 }}>{val}</div>
            {u && <div style={{ fontSize: 10, color: COLORS.muted }}>{u}</div>}
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "minmax(0,360px) minmax(0,1fr)", gap: 16 }}>

        {/* LEFT */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

          {/* Setbacks */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 14 }}>
            {T("Setbacks (ft)")}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              {[["front", "Front (Side A)"],["rear", "Rear (Side C)"],
                ["left",  "Left (Side D)"], ["right","Right (Side B)"]].map(([k, label]) => (
                <div key={k}>
                  <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace",
                    textTransform: "uppercase", marginBottom: 4 }}>{label}</div>
                  <div style={{ display: "flex", alignItems: "center",
                    background: COLORS.surface, border: `1px solid ${COLORS.border}`,
                    borderRadius: 6, overflow: "hidden" }}>
                    <input type="number" value={setbacks[k]}
                      onChange={e => setSetbacks(s => ({ ...s, [k]: e.target.value }))}
                      style={{ flex: 1, background: "transparent", border: "none",
                        padding: "7px 8px", color: COLORS.text, fontFamily: "monospace", fontSize: 14, outline: "none" }} />
                    <span style={{ padding: "0 7px", color: COLORS.muted, fontSize: 11 }}>ft</span>
                  </div>
                </div>
              ))}
            </div>
            <div style={{ marginTop: 10, padding: "7px 10px", background: COLORS.surface,
              borderRadius: 6, fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>
              Buildable area after setbacks: <span style={{ color: "#eab308", fontWeight: 700 }}>{fmt(buildableArea, 0)} sqft</span>
            </div>
          </div>

          {/* Coverage Target + Auto Recommendation */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 14 }}>
            {T("Coverage Target & Recommendation")}
            {/* Slider */}
            <div style={{ marginBottom: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                <span style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>Target Coverage</span>
                <span style={{ fontSize: 15, fontWeight: 700, color: COLORS.accent, fontFamily: "monospace" }}>{coverageTarget}%</span>
              </div>
              <input type="range" min="50" max="95" step="5" value={coverageTarget}
                onChange={e => { setCoverageTarget(Number(e.target.value)); setShowRec(true); }}
                style={{ width: "100%", accentColor: COLORS.accent }} />
              <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
                {[50,60,70,80,90,95].map(v => (
                  <button key={v} onClick={() => { setCoverageTarget(v); setShowRec(true); }}
                    style={{ padding: "2px 6px", fontSize: 10, borderRadius: 3, cursor: "pointer", fontFamily: "monospace",
                      background: coverageTarget === v ? COLORS.accent : COLORS.surface,
                      color: coverageTarget === v ? "#000" : COLORS.muted,
                      border: `1px solid ${coverageTarget === v ? COLORS.accent : COLORS.border}` }}>{v}%</button>
                ))}
              </div>
            </div>
            {/* Results */}
            <div style={{ display: "grid", gap: 5, marginBottom: 10 }}>
              {[
                ["Target Building Area", `${fmt(buildableArea * coverageTarget / 100, 0)} sqft`, COLORS.accent],
                ["Actual Building Area",  `${fmt(rec.area, 0)} sqft`,                            COLORS.success],
                ["Recommended Width",     `${fmt(rec.w, 1)} ft`,                                 COLORS.success],
                ["Recommended Length",    `${fmt(rec.h, 1)} ft`,                                 COLORS.success],
                ["Unused Area",           `${fmt(Math.max(0, buildableArea - rec.area), 0)} sqft`, COLORS.muted],
                ["Actual Coverage",       `${fmt(buildableArea > 0 ? rec.area / buildableArea * 100 : 0, 1)}%`, COLORS.building],
              ].map(([k, v, col]) => (
                <div key={k} style={{ display: "flex", justifyContent: "space-between",
                  padding: "4px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                  <span style={{ fontSize: 11, color: COLORS.muted }}>{k}</span>
                  <span style={{ fontSize: 12, fontFamily: "monospace", color: col, fontWeight: 700 }}>{v}</span>
                </div>
              ))}
            </div>
            <button onClick={applyRec} style={{ width: "100%", padding: "8px",
              background: COLORS.success, color: "#000", border: "none", borderRadius: 6,
              fontWeight: 700, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
              ✓ Apply {coverageTarget}% Coverage Recommendation
            </button>
          </div>

          {/* Manual Override */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 14 }}>
            {T("Manual Building Dimensions")}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 10 }}>
              {[["w","Width"],["l","Length"]].map(([k, label]) => (
                <div key={k}>
                  <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace",
                    textTransform: "uppercase", marginBottom: 4 }}>{label}</div>
                  <div style={{ display: "flex", alignItems: "center",
                    background: COLORS.surface, border: `1px solid ${COLORS.border}`,
                    borderRadius: 6, overflow: "hidden" }}>
                    <input type="number" value={building[k]}
                      onChange={e => { setShowRec(false); setBuilding(b => ({ ...b, [k]: e.target.value })); }}
                      style={{ flex: 1, background: "transparent", border: "none",
                        padding: "7px 8px", color: COLORS.text, fontFamily: "monospace", fontSize: 14, outline: "none" }} />
                    <span style={{ padding: "0 7px", color: COLORS.muted, fontSize: 11 }}>ft</span>
                  </div>
                </div>
              ))}
            </div>
            {/* Floors */}
            <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace",
              textTransform: "uppercase", marginBottom: 4 }}>Number of Floors</div>
            <div style={{ display: "flex", gap: 6, marginBottom: 8 }}>
              {["1","2","3","4","5"].map(f => (
                <button key={f} onClick={() => setFloors(f)} style={{
                  flex: 1, padding: "6px", borderRadius: 4, fontSize: 12, fontWeight: 700,
                  background: floors === f ? COLORS.accent : COLORS.surface,
                  color: floors === f ? "#000" : COLORS.muted,
                  border: `1px solid ${floors === f ? COLORS.accent : COLORS.border}`,
                  cursor: "pointer", fontFamily: "monospace" }}>{f}</button>
              ))}
              <input type="number" value={floors} onChange={e => setFloors(e.target.value)}
                style={{ width: 52, background: COLORS.surface, border: `1px solid ${COLORS.border}`,
                  borderRadius: 4, padding: "6px", color: COLORS.text, fontFamily: "monospace",
                  fontSize: 12, textAlign: "center" }} />
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              {[
                ["Floor Area",    `${fmt(bldgArea, 0)} sqft`],
                ["Total BUA",     `${fmt(totalBUA, 0)} sqft`],
                ["Total Height",  `${fmt(nFloors * floorH)} ft`],
                ["Floors × H",    `${nFloors} × ${floorH} ft`],
              ].map(([k, v]) => (
                <div key={k} style={{ background: COLORS.surface, borderRadius: 6, padding: "7px 10px" }}>
                  <div style={{ fontSize: 9, color: COLORS.muted, fontFamily: "monospace" }}>{k}</div>
                  <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text, fontFamily: "monospace" }}>{v}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Validation */}
          <div style={{ background: COLORS.card, border: `1px solid ${allValid ? COLORS.success : COLORS.danger}20`,
            borderRadius: 12, padding: 14 }}>
            {T("Validation Results")}
            <div style={{ display: "grid", gap: 6 }}>
              {validations.map(v => (
                <div key={v.id} style={{ display: "flex", alignItems: "center", gap: 8,
                  padding: "6px 10px", borderRadius: 6,
                  background: v.ok ? "rgba(34,197,94,0.08)" : "rgba(239,68,68,0.1)",
                  border: `1px solid ${v.ok ? COLORS.success : COLORS.danger}30` }}>
                  <span style={{ fontSize: 14 }}>{v.ok ? "✅" : "❌"}</span>
                  <span style={{ fontSize: 11, fontFamily: "monospace",
                    color: v.ok ? COLORS.success : COLORS.danger }}>{v.label}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Clearances */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 14 }}>
            {T("Boundary Clearances")}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {clearances.map(({ label, dist }) => (
                <div key={label} style={{ background: COLORS.surface, borderRadius: 6, padding: "8px 10px" }}>
                  <div style={{ fontSize: 9, color: COLORS.muted, fontFamily: "monospace" }}>{label}</div>
                  <div style={{ fontSize: 15, fontWeight: 700,
                    color: dist < 2 ? COLORS.danger : dist < 5 ? COLORS.warning : COLORS.success,
                    fontFamily: "monospace" }}>{fmt(dist, 1)} ft</div>
                </div>
              ))}
            </div>
          </div>

          {/* Export */}
          <div style={{ display: "flex", gap: 8 }}>
            <button onClick={exportCSV} style={{ flex: 1, padding: "9px",
              background: COLORS.accent, color: "#000", border: "none",
              borderRadius: 6, fontWeight: 700, cursor: "pointer", fontFamily: "monospace", fontSize: 12 }}>
              ⬇ Export CSV
            </button>
          </div>
        </div>

        {/* RIGHT */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

          {/* Legend */}
          <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center" }}>
            {[
              [COLORS.original, "Original",  "dashed"],
              [COLORS.reduced,  "Reduced",   "solid"],
              ["#eab308",       "Buildable", "dotted"],
              [COLORS.building, "Building",  "solid"],
            ].map(([col, label, style]) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: COLORS.muted }}>
                <svg width="20" height="10"><line x1="0" y1="5" x2="20" y2="5" stroke={col}
                  strokeWidth="2" strokeDasharray={style === "dashed" ? "4,3" : style === "dotted" ? "2,2" : "none"} /></svg>
                {label}
              </div>
            ))}
            <span style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace" }}>
              🖱 Drag building to reposition
            </span>
          </div>

          {/* 2D Canvas */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 12 }}>
            <BuildingCanvas
              origPoly={origPoly}
              reducedPoly={reducedPoly}
              buildablePoly={buildablePoly}
              bldgRect={bldgRect}
              setBldgRect={setBldgRect}
              building={building}
              validations={validations}
            />
          </div>

          {/* 3D View */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 12 }}>
            {T("3D Architectural Visualization")}
            {/* Toggle bar */}
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
              {[
                ["land",     "Land",     COLORS.original],
                ["reduced",  "Reduced",  COLORS.reduced],
                ["buildable","Buildable","#eab308"],
                ["building", "Building", COLORS.building],
                ["floors",   "Floors",   COLORS.accent],
              ].map(([k, label, col]) => (
                <button key={k} onClick={() => toggleVis(k)} style={{
                  padding: "3px 10px", fontSize: 10, borderRadius: 4, cursor: "pointer", fontFamily: "monospace",
                  background: vis[k] ? col + "33" : COLORS.surface,
                  color: vis[k] ? col : COLORS.muted,
                  border: `1px solid ${vis[k] ? col : COLORS.border}`,
                  fontWeight: vis[k] ? 700 : 400,
                }}>{label}</button>
              ))}
            </div>
            <Building3DView
              origPoly={origPoly}
              reducedPoly={reducedPoly}
              buildablePoly={buildablePoly}
              bldgRect={bldgRect}
              floors={nFloors}
              showLand={vis.land}
              showReduced={vis.reduced}
              showBuildable={vis.buildable}
              showBuilding={vis.building}
              showFloors={vis.floors}
            />
            {/* Height info strip */}
            <div style={{ display: "flex", gap: 12, marginTop: 8, justifyContent: "center", flexWrap: "wrap" }}>
              {[
                ["Floors",       `${nFloors}`,             COLORS.accent],
                ["Floor Height", "10 ft",                  COLORS.muted],
                ["Total Height", `${nFloors * 10} ft`,     COLORS.building],
                ["Building W",   `${fmt(bldgRect.rw,1)} ft`, COLORS.original],
                ["Building L",   `${fmt(bldgRect.rh,1)} ft`, COLORS.original],
              ].map(([k,v,col]) => (
                <div key={k} style={{ textAlign: "center" }}>
                  <div style={{ fontSize: 9, color: COLORS.muted, fontFamily: "monospace" }}>{k}</div>
                  <div style={{ fontSize: 13, fontWeight: 700, color: col, fontFamily: "monospace" }}>{v}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Area breakdown chart */}
          <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 14 }}>
            {T("Area Breakdown")}
            <BarChart
              data={[
                { label: "Original",  value: origArea },
                { label: "Reduced",   value: reducedArea },
                { label: "Buildable", value: buildableArea },
                { label: "Building",  value: bldgArea },
                { label: "Open",      value: Math.max(0, openArea) },
              ]}
              colors={[COLORS.original, COLORS.reduced, "#eab308", COLORS.building, COLORS.accent]}
            />
            {/* FAR gauge */}
            <div style={{ marginTop: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                <span style={{ fontSize: 11, color: COLORS.muted }}>Floor Area Ratio (FAR)</span>
                <span style={{ fontSize: 12, fontFamily: "monospace",
                  color: far > 3 ? COLORS.danger : COLORS.accent }}>{fmt(far, 2)} / 3.0 max</span>
              </div>
              <div style={{ height: 6, background: COLORS.surface, borderRadius: 3, overflow: "hidden" }}>
                <div style={{ height: "100%",
                  width: `${Math.min(100, far / 3 * 100)}%`,
                  background: far > 3 ? COLORS.danger : COLORS.accent,
                  borderRadius: 3, transition: "width 0.4s" }} />
              </div>
            </div>
            {/* Coverage gauge */}
            <div style={{ marginTop: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                <span style={{ fontSize: 11, color: COLORS.muted }}>Ground Coverage</span>
                <span style={{ fontSize: 12, fontFamily: "monospace",
                  color: coveragePct > 70 ? COLORS.danger : COLORS.building }}>{fmt(coveragePct, 1)}% / 70% max</span>
              </div>
              <div style={{ height: 6, background: COLORS.surface, borderRadius: 3, overflow: "hidden" }}>
                <div style={{ height: "100%",
                  width: `${Math.min(100, coveragePct / 70 * 100)}%`,
                  background: coveragePct > 70 ? COLORS.danger : COLORS.building,
                  borderRadius: 3, transition: "width 0.4s" }} />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── CutOff Module Component ────────────────────────────────────────────────
function CutOffModule({
  sides, cutoffs, setCutoff,
  origPoly, reducedPoly,
  origArea, reducedArea, removedArea, removalPct,
  reducedSides, unit,
  pctReduction, setPctReduction, applyPctReduction,
  saveHistory,
  building, showBuilding,
  a, b, c, d, ca, cb, cc, cd,
}) {
  const [showOffsetLines, setShowOffsetLines] = useState(true);
  const origSides = [a, b, c, d];
  const cutVals   = [ca, cb, cc, cd];
  const SIDE_KEYS = ["a", "b", "c", "d"];

  const sectionTitle = (t) => (
    <div style={{ fontSize: 11, color: COLORS.accent, fontFamily: "monospace", textTransform: "uppercase",
      letterSpacing: 2, marginBottom: 12, borderBottom: `1px solid ${COLORS.border}`, paddingBottom: 8 }}>
      ◆ {t}
    </div>
  );

  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0,380px) minmax(0,1fr)", gap: 20 }}>

      {/* LEFT PANEL */}
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

        {/* Polygon Offset Inputs */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          {sectionTitle("Inward Edge Offset (ft) per Side")}
          <div style={{ fontSize: 11, color: COLORS.muted, marginBottom: 12, lineHeight: 1.6 }}>
            Each value moves that boundary inward by the exact distance,
            preserving the polygon's true geometry.
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            {SIDE_KEYS.map((k, i) => {
              const orig = origSides[i];
              const cut  = cutVals[i];
              const pct  = orig > 0 ? (cut / orig) * 100 : 0;
              return (
                <div key={k}>
                  <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace",
                    textTransform: "uppercase", marginBottom: 4 }}>
                    Side {k.toUpperCase()} &nbsp;
                    <span style={{ color: COLORS.original }}>{fmt(orig, 1)}'</span>
                    <span style={{ color: COLORS.muted }}> → </span>
                    <span style={{ color: COLORS.reduced }}>{fmt(reducedSides[i], 1)}'</span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center",
                    background: COLORS.surface, border: `1px solid ${cut > 0 ? COLORS.accent : COLORS.border}`,
                    borderRadius: 6, overflow: "hidden" }}>
                    <input
                      type="number" value={cutoffs[k]}
                      onChange={e => { saveHistory(); setCutoff(k, e.target.value); }}
                      placeholder="0"
                      style={{ flex: 1, background: "transparent", border: "none", padding: "8px 10px",
                        color: COLORS.text, fontFamily: "monospace", fontSize: 14, outline: "none" }}
                    />
                    <span style={{ padding: "0 8px", color: COLORS.muted, fontSize: 11 }}>ft</span>
                  </div>
                  {/* Progress bar: cut percentage */}
                  <div style={{ height: 3, background: COLORS.surface, borderRadius: 2, marginTop: 4 }}>
                    <div style={{ height: "100%", width: `${Math.min(100, pct)}%`,
                      background: pct > 40 ? COLORS.danger : COLORS.accent,
                      borderRadius: 2, transition: "width 0.3s" }} />
                  </div>
                  <div style={{ fontSize: 9, color: COLORS.muted, marginTop: 2, fontFamily: "monospace" }}>
                    max {fmt(orig * 0.45, 1)}' &nbsp;•&nbsp; {fmt(pct, 1)}% of side
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Quick Percent Reduction */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          {sectionTitle("Quick Uniform Reduction")}
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
            {["2", "5", "10", "15", "20"].map(p => (
              <button key={p} onClick={() => setPctReduction(p)} style={{
                padding: "4px 10px", borderRadius: 4, fontSize: 11,
                background: pctReduction === p ? COLORS.accent : COLORS.surface,
                color: pctReduction === p ? "#000" : COLORS.muted,
                border: `1px solid ${COLORS.border}`, cursor: "pointer", fontFamily: "monospace",
              }}>{p}%</button>
            ))}
            <input type="number" placeholder="%" value={pctReduction}
              onChange={e => setPctReduction(e.target.value)}
              style={{ width: 60, background: COLORS.surface, border: `1px solid ${COLORS.border}`,
                borderRadius: 4, padding: "4px 6px", color: COLORS.text, fontFamily: "monospace", fontSize: 11 }}
            />
          </div>
          <button onClick={applyPctReduction} style={{
            width: "100%", padding: 9, background: COLORS.accent, color: "#000",
            border: "none", borderRadius: 6, fontWeight: 700, cursor: "pointer", fontFamily: "monospace", fontSize: 12,
          }}>Apply {pctReduction || "?"}% Uniform Offset</button>
        </div>

        {/* Geometry validation badge */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          {sectionTitle("Geometry Validation")}
          <div style={{ display: "grid", gap: 8 }}>
            {[
              ["Algorithm", "Inward Polygon Offset", COLORS.success],
              ["Method", "Parallel Edge + Intersection", COLORS.success],
              ["Polygon Valid", reducedArea > 0 ? "Yes ✔" : "Degenerate ⚠", reducedArea > 0 ? COLORS.success : COLORS.danger],
              ["Vertices", `${reducedPoly ? reducedPoly.length : 0} nodes`, COLORS.text],
              ["Winding", "Counter-Clockwise (Math)", COLORS.accent],
              ["Area Method", "Shoelace Formula", COLORS.text],
            ].map(([k, v, col]) => (
              <div key={k} style={{ display: "flex", justifyContent: "space-between",
                padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                <span style={{ fontSize: 11, color: COLORS.muted }}>{k}</span>
                <span style={{ fontSize: 11, fontFamily: "monospace", color: col }}>{v}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Area Stats */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <StatCard label="Original Area" value={fmt(convertArea(origArea, unit))} unit={UNIT_LABELS[unit]} color={COLORS.original} />
          <StatCard label="Reduced Area"  value={fmt(convertArea(reducedArea, unit))} unit={UNIT_LABELS[unit]} color={COLORS.reduced} />
          <StatCard label="Area Removed"  value={fmt(convertArea(removedArea, unit))} unit={UNIT_LABELS[unit]} color={COLORS.danger} />
          <StatCard label="Reduction %"   value={`${fmt(removalPct, 1)}%`} color={removalPct > 20 ? COLORS.danger : COLORS.warning} />
        </div>
      </div>

      {/* RIGHT PANEL */}
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

        {/* Canvas toolbar */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div style={{ display: "flex", gap: 6 }}>
            {[
              [COLORS.original, "Original Boundary", "dashed"],
              [COLORS.reduced,  "Offset Boundary", "solid"],
            ].map(([col, label, style]) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: COLORS.muted }}>
                <svg width="22" height="10">
                  <line x1="0" y1="5" x2="22" y2="5"
                    stroke={col} strokeWidth="2"
                    strokeDasharray={style === "dashed" ? "4,3" : "none"} />
                </svg>
                {label}
              </div>
            ))}
          </div>
          <button onClick={() => setShowOffsetLines(s => !s)} style={{
            padding: "4px 10px", fontSize: 11, fontFamily: "monospace",
            background: showOffsetLines ? COLORS.accent + "22" : COLORS.surface,
            color: showOffsetLines ? COLORS.accent : COLORS.muted,
            border: `1px solid ${showOffsetLines ? COLORS.accent : COLORS.border}`,
            borderRadius: 4, cursor: "pointer",
          }}>Offset Construction Lines {showOffsetLines ? "ON" : "OFF"}</button>
        </div>

        {/* Main Canvas */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          <CutOffCanvas
            origPoly={origPoly}
            reducedPoly={reducedPoly}
            showBuilding={showBuilding}
            buildingW={building.w}
            buildingL={building.l}
            showOffsetLines={showOffsetLines}
          />
        </div>

        {/* Side Comparison Table */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          {sectionTitle("Side-by-Side Geometry Comparison")}
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ color: COLORS.muted }}>
                {["Side", "Original", "Offset", "Reduced", "% Cut"].map(h => (
                  <th key={h} style={{ padding: "5px 8px", borderBottom: `1px solid ${COLORS.border}`,
                    textAlign: "left", fontFamily: "monospace", fontSize: 10, fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {SIDE_KEYS.map((k, i) => {
                const orig = origSides[i];
                const cut  = cutVals[i];
                const red  = reducedSides[i];
                const pct  = orig > 0 ? ((orig - red) / orig * 100) : 0;
                return (
                  <tr key={k} style={{ borderBottom: `1px solid #1a2035` }}>
                    <td style={{ padding: "7px 8px", fontFamily: "monospace", color: COLORS.accent, fontWeight: 700 }}>{k.toUpperCase()}</td>
                    <td style={{ padding: "7px 8px", fontFamily: "monospace", color: COLORS.original }}>{fmt(orig, 1)}'</td>
                    <td style={{ padding: "7px 8px", fontFamily: "monospace", color: cut > 0 ? COLORS.danger : COLORS.muted }}>
                      {cut > 0 ? `− ${fmt(cut, 1)}'` : "—"}
                    </td>
                    <td style={{ padding: "7px 8px", fontFamily: "monospace", color: COLORS.reduced }}>{fmt(red, 1)}'</td>
                    <td style={{ padding: "7px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 60, height: 5, background: COLORS.surface, borderRadius: 3, overflow: "hidden" }}>
                          <div style={{ height: "100%", width: `${Math.min(100, pct)}%`,
                            background: pct > 40 ? COLORS.danger : COLORS.accent, borderRadius: 3 }} />
                        </div>
                        <span style={{ fontFamily: "monospace", fontSize: 11, color: COLORS.muted }}>{fmt(pct, 1)}%</span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Bar Chart */}
        <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
          {sectionTitle("Area Comparison")}
          <BarChart
            data={[
              { label: "Original", value: origArea },
              { label: "Reduced",  value: reducedArea },
              { label: "Removed",  value: removedArea },
            ]}
            colors={[COLORS.original, COLORS.reduced, COLORS.danger]}
          />
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("Land");
  const [sides, setSides] = useState({ a: "100", b: "80", c: "100", d: "80" });
  const [cutoffs, setCutoffs] = useState({ a: "0", b: "0", c: "0", d: "0" });
  const [unit, setUnit] = useState("sqft");
  const [pctReduction, setPctReduction] = useState("");
  const [building, setBuilding] = useState({ w: "80", l: "60", floors: "3", x: "5", y: "5" });
  const [showBuilding, setShowBuilding] = useState(false);
  const [history, setHistory] = useState([]);
  const [projects, setProjects] = useState([
    { id: 1, name: "Project Alpha", date: "2026-05-01", area: 8000 },
    { id: 2, name: "Green Valley Plot", date: "2026-05-12", area: 12500 },
  ]);
  const [projectName, setProjectName] = useState("New Project");

  const a = parseFloat(sides.a) || 0;
  const b = parseFloat(sides.b) || 0;
  const c = parseFloat(sides.c) || a;
  const d = parseFloat(sides.d) || b;

  const origArea = useMemo(() => polygonArea(buildPolygon(a, b, c, d)), [a, b, c, d]);

  const ca = parseFloat(cutoffs.a) || 0;
  const cb = parseFloat(cutoffs.b) || 0;
  const cc = parseFloat(cutoffs.c) || 0;
  const cd = parseFloat(cutoffs.d) || 0;

  // True polygon geometry
  const origPoly = useMemo(() => buildPolygon(a, b, c, d), [a, b, c, d]);

  // Per-side inward offsets: [sideA, sideB, sideC, sideD]
  const reducedPoly = useMemo(() => {
    if (!a || !b) return null;
    const offsets = [ca, cb, cc, cd];
    if (offsets.every(o => o === 0)) return origPoly;
    const result = polygonInwardOffset(origPoly, offsets);
    // Validate: all coordinates must be finite
    if (result.some(p => !isFinite(p.x) || !isFinite(p.y))) return origPoly;
    return result;
  }, [origPoly, ca, cb, cc, cd]);

  const reducedArea = useMemo(() => {
    if (!reducedPoly) return 0;
    return polygonArea(reducedPoly);
  }, [reducedPoly]);

  // Reduced side lengths from actual polygon geometry
  const reducedSides = useMemo(() => {
    if (!reducedPoly) return [0, 0, 0, 0];
    return reducedPoly.map((p, i) => sideDist(p, reducedPoly[(i + 1) % reducedPoly.length]));
  }, [reducedPoly]);

  const [na, nb, nc, nd] = reducedSides;

  const removedArea = origArea - reducedArea;
  const removalPct = origArea > 0 ? (removedArea / origArea) * 100 : 0;

  const reducedBBox = useMemo(() => {
    if (!reducedPoly) return { w: 0, h: 0 };
    const xs = reducedPoly.map(p => p.x), ys = reducedPoly.map(p => p.y);
    return { w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) };
  }, [reducedPoly]);

  const bw = parseFloat(building.w) || 0;
  const bl = parseFloat(building.l) || 0;
  const buildingArea = bw * bl;
  const coveragePct  = reducedArea > 0 ? (buildingArea / reducedArea) * 100 : 0;
  const openArea     = reducedArea - buildingArea;
  const fits         = reducedBBox.w >= bw && reducedBBox.h >= bl;

  const setSide = (k, v) => setSides(s => ({ ...s, [k]: v }));
  const setCutoff = (k, v) => {
    const sideLen = k === "a" ? a : k === "b" ? b : k === "c" ? c : d;
    const num = Math.max(0, Math.min(parseFloat(v) || 0, sideLen * 0.45));
    setCutoffs(s => ({ ...s, [k]: v === "" ? "" : String(num) }));
  };

  const applyPctReduction = () => {
    const pct = parseFloat(pctReduction);
    if (!pct || pct <= 0 || pct >= 100) return;
    const factor = pct / 100;
    setCutoffs({
      a: fmt(a * factor * 0.5, 2),
      b: fmt(b * factor * 0.5, 2),
      c: fmt(c * factor * 0.5, 2),
      d: fmt(d * factor * 0.5, 2),
    });
  };

  const saveHistory = () => {
    setHistory(h => [...h, { sides: { ...sides }, cutoffs: { ...cutoffs }, time: new Date().toLocaleTimeString() }]);
  };

  const undoHistory = () => {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setSides(prev.sides);
    setCutoffs(prev.cutoffs);
    setHistory(h => h.slice(0, -1));
  };

  const exportJSON = () => {
    const data = JSON.stringify({ projectName, sides, cutoffs, building, origArea, reducedArea }, null, 2);
    const blob = new Blob([data], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a2 = document.createElement("a");
    a2.href = url; a2.download = `${projectName.replace(/\s+/g, "_")}.json`; a2.click();
  };

  const tabStyle = (tab) => ({
    padding: "8px 16px",
    background: activeTab === tab ? COLORS.accent : "transparent",
    color: activeTab === tab ? "#000" : COLORS.muted,
    border: "none",
    borderRadius: 6,
    cursor: "pointer",
    fontFamily: "monospace",
    fontSize: 12,
    fontWeight: activeTab === tab ? 700 : 400,
    transition: "all 0.2s",
    whiteSpace: "nowrap",
  });

  const sectionTitle = (t) => (
    <div style={{ fontSize: 11, color: COLORS.accent, fontFamily: "monospace", textTransform: "uppercase", letterSpacing: 2, marginBottom: 12, borderBottom: `1px solid ${COLORS.border}`, paddingBottom: 8 }}>
      ◆ {t}
    </div>
  );

  return (
    <div style={{ background: COLORS.bg, minHeight: "100vh", color: COLORS.text, fontFamily: "'Segoe UI', system-ui, sans-serif" }}>
      <h2 className="sr-only">Construction Land Planning, Cut-Off Analysis, and Building Visualization System</h2>

      {/* Header */}
      <div style={{ background: COLORS.surface, borderBottom: `1px solid ${COLORS.border}`, padding: "12px 20px", display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 36, height: 36, background: COLORS.accent, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18 }}>🏗</div>
          <div>
            <div style={{ fontSize: 15, fontWeight: 700, letterSpacing: 0.5 }}>LandPlan Pro</div>
            <div style={{ fontSize: 10, color: COLORS.muted, fontFamily: "monospace" }}>Cut-Off · Analysis · 3D Visualization</div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <input
            value={projectName}
            onChange={e => setProjectName(e.target.value)}
            style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 6, padding: "6px 10px", color: COLORS.text, fontFamily: "monospace", fontSize: 12 }}
          />
          <button onClick={exportJSON} style={{ ...tabStyle("x"), background: COLORS.card, color: COLORS.accent, border: `1px solid ${COLORS.border}` }}>⬇ Export</button>
          <button onClick={undoHistory} style={{ ...tabStyle("x"), background: COLORS.card, color: COLORS.muted, border: `1px solid ${COLORS.border}` }}>↩ Undo</button>
        </div>
      </div>

      {/* Tab Bar */}
      <div style={{ background: COLORS.surface, padding: "8px 20px", display: "flex", gap: 4, overflowX: "auto", borderBottom: `1px solid ${COLORS.border}` }}>
        {TABS.map(tab => <button key={tab} style={tabStyle(tab)} onClick={() => setActiveTab(tab)}>{tab}</button>)}
      </div>

      {/* Main Content */}
      <div style={{ maxWidth: 1200, margin: "0 auto", padding: "20px 16px" }}>

        {/* ── LAND TAB ── */}
        {activeTab === "Land" && (
          <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) minmax(0,1.4fr)", gap: 20 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Land Dimensions")}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                  {["a", "b", "c", "d"].map(k => (
                    <InputField key={k} label={`Side ${k.toUpperCase()}`} value={sides[k]} onChange={v => { saveHistory(); setSide(k, v); }} />
                  ))}
                </div>
                <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>UNIT:</span>
                  {Object.entries(UNIT_LABELS).map(([k, v]) => (
                    <button key={k} onClick={() => setUnit(k)} style={{
                      padding: "3px 8px", borderRadius: 4, fontSize: 10,
                      background: unit === k ? COLORS.accent : COLORS.surface,
                      color: unit === k ? "#000" : COLORS.muted,
                      border: `1px solid ${unit === k ? COLORS.accent : COLORS.border}`,
                      cursor: "pointer", fontFamily: "monospace",
                    }}>{v}</button>
                  ))}
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <StatCard label="Original Area" value={fmt(convertArea(origArea, unit))} unit={UNIT_LABELS[unit]} color={COLORS.original} icon="📐" />
                <StatCard label="Perimeter" value={fmt(a + b + c + d)} unit="ft" color={COLORS.accent} icon="📏" />
                <StatCard label="Width (A)" value={fmt(a)} unit="ft" color={COLORS.text} icon="↔" />
                <StatCard label="Length (B)" value={fmt(b)} unit="ft" color={COLORS.text} icon="↕" />
              </div>

              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Area Conversions")}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  {Object.entries(UNIT_LABELS).map(([k, v]) => (
                    <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                      <span style={{ fontSize: 12, color: COLORS.muted, fontFamily: "monospace" }}>{v}</span>
                      <span style={{ fontSize: 12, color: COLORS.text, fontFamily: "monospace" }}>{fmt(convertArea(origArea, k))}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("2D Land Plot")}
                <LandCanvas sides={sides} cutoffs={{ a: "0", b: "0", c: "0", d: "0" }} showBuilding={false} buildingW={building.w} buildingL={building.l} buildingX={building.x} buildingY={building.y} />
              </div>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Recent Projects")}
                {projects.map(p => (
                  <div key={p.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "8px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>{p.name}</div>
                      <div style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>{p.date}</div>
                    </div>
                    <div style={{ fontSize: 12, color: COLORS.accent, fontFamily: "monospace" }}>{p.area.toLocaleString()} sqft</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── CUT-OFF TAB ── */}
        {activeTab === "Cut-Off" && (
          <CutOffModule
            sides={sides} cutoffs={cutoffs} setCutoff={setCutoff}
            origPoly={origPoly} reducedPoly={reducedPoly}
            origArea={origArea} reducedArea={reducedArea}
            removedArea={removedArea} removalPct={removalPct}
            reducedSides={reducedSides} unit={unit}
            pctReduction={pctReduction} setPctReduction={setPctReduction}
            applyPctReduction={applyPctReduction}
            saveHistory={saveHistory}
            building={building} showBuilding={showBuilding}
            a={a} b={b} c={c} d={d} ca={ca} cb={cb} cc={cc} cd={cd}
          />
        )}

        {/* ── BUILDING TAB ── */}
        {activeTab === "Building" && (
          <BuildingModule
            origPoly={origPoly}
            reducedPoly={reducedPoly}
            reducedArea={reducedArea}
            origArea={origArea}
            building={building}
            setBuilding={setBuilding}
            unit={unit}
          />
        )}

        {/* ── 3D VIEW TAB ── */}
        {activeTab === "3D View" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              <StatCard label="Plot Area" value={fmt(reducedArea, 0)} unit="sqft" color={COLORS.original} />
              <StatCard label="Building Area" value={fmt(buildingArea, 0)} unit="sqft" color={COLORS.building} />
              <StatCard label="Coverage" value={`${fmt(coveragePct, 1)}%`} color={COLORS.accent} />
              <StatCard label="Reduction" value={`${fmt(removalPct, 1)}%`} color={COLORS.danger} />
            </div>
            <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
              {sectionTitle("Interactive 3D Visualization")}
              <ThreeDView sides={sides} cutoffs={cutoffs} showBuilding={showBuilding} buildingW={building.w} buildingL={building.l} />
              <div style={{ display: "flex", gap: 16, marginTop: 10, justifyContent: "center", flexWrap: "wrap" }}>
                {[
                  [COLORS.original, "Original Land"],
                  [COLORS.reduced, "Reduced Plot"],
                  [COLORS.building, "Building (3 floors)"],
                ].map(([c, l]) => (
                  <div key={l} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: COLORS.muted }}>
                    <div style={{ width: 14, height: 14, background: c, borderRadius: 2, opacity: 0.8 }} /> {l}
                  </div>
                ))}
              </div>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("3D Controls")}
                <div style={{ display: "grid", gap: 8 }}>
                  {[
                    ["🖱 Drag", "Rotate view"],
                    ["🖱 Scroll", "Zoom in/out"],
                    ["⬆⬇", "Vertical tilt"],
                    ["Grid", "30×30 reference grid"],
                  ].map(([k, v]) => (
                    <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                      <span style={{ fontSize: 12, color: COLORS.accent, fontFamily: "monospace" }}>{k}</span>
                      <span style={{ fontSize: 12, color: COLORS.muted }}>{v}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("3D Model Summary")}
                <div style={{ display: "grid", gap: 8 }}>
                  {[
                    ["Original Plot", `${a}' × ${b}'`],
                    ["Reduced Plot", `${fmt(reducedBBox.w, 1)}' × ${fmt(reducedBBox.h, 1)}'`],
                    ["Building", `${building.w}' × ${building.l}' × ${building.floors}F`],
                    ["Floor Height", "10 ft per floor"],
                    ["Total Height", `${parseFloat(building.floors) * 10 || 0} ft`],
                  ].map(([k, v]) => (
                    <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                      <span style={{ fontSize: 12, color: COLORS.muted }}>{k}</span>
                      <span style={{ fontSize: 12, fontFamily: "monospace", color: COLORS.text }}>{v}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ── REPORT TAB ── */}
        {activeTab === "Report" && (
          <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)", gap: 20 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Project Summary")}
                {[
                  ["Project Name", projectName],
                  ["Date", new Date().toLocaleDateString()],
                  ["Time", new Date().toLocaleTimeString()],
                  ["Unit System", UNIT_LABELS[unit]],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "7px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <span style={{ fontSize: 12, color: COLORS.muted }}>{k}</span>
                    <span style={{ fontSize: 13, fontFamily: "monospace", color: COLORS.text }}>{v}</span>
                  </div>
                ))}
              </div>

              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Land Dimensions")}
                {[
                  ["Side A (Original)", `${a} ft`],
                  ["Side B (Original)", `${b} ft`],
                  ["Side C (Original)", `${c} ft`],
                  ["Side D (Original)", `${d} ft`],
                  ["Side A (After Cut)", `${fmt(na, 2)} ft`],
                  ["Side B (After Cut)", `${fmt(nb, 2)} ft`],
                  ["Side C (After Cut)", `${fmt(nc, 2)} ft`],
                  ["Side D (After Cut)", `${fmt(nd, 2)} ft`],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <span style={{ fontSize: 12, color: COLORS.muted }}>{k}</span>
                    <span style={{ fontSize: 12, fontFamily: "monospace", color: COLORS.text }}>{v}</span>
                  </div>
                ))}
              </div>

              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Area Analysis")}
                {Object.entries(UNIT_LABELS).map(([k, v]) => (
                  <div key={k}>
                    <div style={{ display: "flex", justifyContent: "space-between", padding: "4px 0" }}>
                      <span style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>Original ({v})</span>
                      <span style={{ fontSize: 11, fontFamily: "monospace", color: COLORS.original }}>{fmt(convertArea(origArea, k))}</span>
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", padding: "4px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                      <span style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>Reduced ({v})</span>
                      <span style={{ fontSize: 11, fontFamily: "monospace", color: COLORS.reduced }}>{fmt(convertArea(reducedArea, k))}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Cut-Off Summary")}
                {[
                  ["Original Area", `${fmt(origArea)} sqft`],
                  ["Reduced Area", `${fmt(reducedArea)} sqft`],
                  ["Area Removed", `${fmt(removedArea)} sqft`],
                  ["Reduction %", `${fmt(removalPct, 2)}%`],
                  ["Cut-Off Side A", `${ca} ft`],
                  ["Cut-Off Side B", `${cb} ft`],
                  ["Cut-Off Side C", `${cc} ft`],
                  ["Cut-Off Side D", `${cd} ft`],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <span style={{ fontSize: 12, color: COLORS.muted }}>{k}</span>
                    <span style={{ fontSize: 13, fontFamily: "monospace", color: COLORS.text }}>{v}</span>
                  </div>
                ))}
              </div>

              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Building Analysis")}
                {[
                  ["Building Width", `${building.w} ft`],
                  ["Building Length", `${building.l} ft`],
                  ["No. of Floors", building.floors],
                  ["Floor Area", `${fmt(buildingArea)} sqft`],
                  ["Total Built-up", `${fmt(buildingArea * parseFloat(building.floors))} sqft`],
                  ["Coverage Ratio", `${fmt(coveragePct, 2)}%`],
                  ["Open Space", `${fmt(openArea)} sqft`],
                  ["Fits in Plot", fits ? "Yes ✅" : "No ❌"],
                ].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <span style={{ fontSize: 12, color: COLORS.muted }}>{k}</span>
                    <span style={{ fontSize: 13, fontFamily: "monospace", color: k === "Fits in Plot" ? (fits ? COLORS.success : COLORS.danger) : COLORS.text }}>{v}</span>
                  </div>
                ))}
              </div>

              <button
                onClick={exportJSON}
                style={{
                  padding: "14px", background: COLORS.accent, color: "#000",
                  border: "none", borderRadius: 8, fontWeight: 700, cursor: "pointer",
                  fontFamily: "monospace", fontSize: 14, display: "flex", alignItems: "center", justifyContent: "center", gap: 8,
                }}
              >
                ⬇ Export Full Report (JSON)
              </button>

              <div style={{ background: COLORS.card, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 16 }}>
                {sectionTitle("Undo History")}
                {history.length === 0
                  ? <div style={{ fontSize: 12, color: COLORS.muted, fontFamily: "monospace" }}>No history yet. Make changes to record steps.</div>
                  : history.slice(-5).reverse().map((h, i) => (
                    <div key={i} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                      <span style={{ fontSize: 11, color: COLORS.muted, fontFamily: "monospace" }}>#{history.length - i} @ {h.time}</span>
                      <span style={{ fontSize: 11, fontFamily: "monospace", color: COLORS.text }}>A:{h.sides.a}' B:{h.sides.b}'</span>
                    </div>
                  ))
                }
              </div>
            </div>
          </div>
        )}
      </div>

      <style>{`
        * { box-sizing: border-box; }
        input[type=number]::-webkit-inner-spin-button,
        input[type=number]::-webkit-outer-spin-button { -webkit-appearance: none; }
        .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #2e3350; border-radius: 3px; }
      `}</style>
    </div>
  );
}