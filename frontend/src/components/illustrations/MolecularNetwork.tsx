import React from 'react';

interface MolecularNetworkProps {
  className?: string;
  width?: number;
  height?: number;
}

/**
 * Pure SVG molecular node network illustration.
 * Animated connecting lines + pulsing nodes. No external assets.
 */
export const MolecularNetwork: React.FC<MolecularNetworkProps> = ({
  className = '',
  width = 240,
  height = 200,
}) => {
  const nodes: { cx: number; cy: number; r: number; color: string; delay: string }[] = [
    { cx: width * 0.5,  cy: height * 0.5,  r: 10, color: '#22d3ee', delay: '0s' },
    { cx: width * 0.18, cy: height * 0.22, r: 6,  color: '#a78bfa', delay: '0.4s' },
    { cx: width * 0.82, cy: height * 0.2,  r: 7,  color: '#22d3ee', delay: '0.8s' },
    { cx: width * 0.12, cy: height * 0.68, r: 5,  color: '#14b8a6', delay: '0.2s' },
    { cx: width * 0.88, cy: height * 0.72, r: 6,  color: '#a78bfa', delay: '0.6s' },
    { cx: width * 0.35, cy: height * 0.85, r: 5,  color: '#22d3ee', delay: '1.0s' },
    { cx: width * 0.68, cy: height * 0.88, r: 4,  color: '#14b8a6', delay: '1.2s' },
    { cx: width * 0.25, cy: height * 0.45, r: 4,  color: '#818cf8', delay: '0.3s' },
    { cx: width * 0.75, cy: height * 0.4,  r: 4,  color: '#818cf8', delay: '0.9s' },
  ];

  const edges: [number, number][] = [
    [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6],
    [1, 7], [2, 8], [3, 7], [4, 8], [5, 6],
    [1, 3], [2, 4], [7, 8],
  ];

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width={width}
      height={height}
      className={`animate-float-reverse ${className}`}
      aria-hidden="true"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <filter id="mol-glow">
          <feGaussianBlur stdDeviation="2" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <linearGradient id="edge-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.3" />
          <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.3" />
        </linearGradient>
      </defs>

      {/* Edges */}
      {edges.map(([a, b], i) => (
        <line
          key={`edge-${i}`}
          x1={nodes[a].cx}
          y1={nodes[a].cy}
          x2={nodes[b].cx}
          y2={nodes[b].cy}
          stroke="url(#edge-gradient)"
          strokeWidth="1.5"
          className="animate-dash-flow"
          strokeOpacity="0.6"
        />
      ))}

      {/* Node halos */}
      {nodes.map((n, i) => (
        <circle
          key={`halo-${i}`}
          cx={n.cx}
          cy={n.cy}
          r={n.r + 5}
          fill={n.color}
          opacity="0.08"
          className="animate-pulse-soft"
          style={{ animationDelay: n.delay }}
        />
      ))}

      {/* Node bodies */}
      {nodes.map((n, i) => (
        <circle
          key={`node-${i}`}
          cx={n.cx}
          cy={n.cy}
          r={n.r}
          fill={n.color}
          opacity="0.85"
          filter="url(#mol-glow)"
        />
      ))}
    </svg>
  );
};
