import React from 'react';

interface DNAHelixProps {
  className?: string;
  width?: number;
  height?: number;
}

/**
 * Pure SVG double-helix illustration. No external assets.
 * Uses two sine-wave paths offset 180°, connected by rungs.
 * Respects prefers-reduced-motion via CSS class (defined in index.css).
 */
export const DNAHelix: React.FC<DNAHelixProps> = ({
  className = '',
  width = 160,
  height = 320,
}) => {
  const cx = width / 2;
  const amplitude = cx * 0.72;
  const steps = 20;

  // Build sine-wave path strings
  const strand1Points: [number, number][] = [];
  const strand2Points: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const y = (i / steps) * height;
    const angle = (i / steps) * Math.PI * 4; // 2 full turns
    const x1 = cx + Math.sin(angle) * amplitude;
    const x2 = cx + Math.sin(angle + Math.PI) * amplitude;
    strand1Points.push([x1, y]);
    strand2Points.push([x2, y]);
  }

  const toPath = (pts: [number, number][]) => {
    return pts
      .map(([x, y], i) => (i === 0 ? `M ${x} ${y}` : `L ${x} ${y}`))
      .join(' ');
  };

  // Rung pairs (every other step)
  const rungs: [number, number, number, number, number][] = [];
  for (let i = 0; i <= steps; i += 2) {
    const [x1, y1] = strand1Points[i];
    const [x2] = strand2Points[i];
    // determine z-order: strand 1 is "in front" when sin > 0
    const angle = (i / steps) * Math.PI * 4;
    const inFront = Math.sin(angle) > 0;
    rungs.push([x1, x2, y1, i, inFront ? 1 : 0]);
  }

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width={width}
      height={height}
      className={`animate-float-slow ${className}`}
      aria-hidden="true"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <linearGradient id="dna-strand1" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.9" />
          <stop offset="50%" stopColor="#818cf8" stopOpacity="0.8" />
          <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.9" />
        </linearGradient>
        <linearGradient id="dna-strand2" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="#a78bfa" stopOpacity="0.9" />
          <stop offset="50%" stopColor="#22d3ee" stopOpacity="0.8" />
          <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.9" />
        </linearGradient>
        <filter id="dna-glow">
          <feGaussianBlur stdDeviation="2.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Behind rungs */}
      {rungs
        .filter(([, , , , inFront]) => !inFront)
        .map(([x1, x2, y, idx]) => (
          <line
            key={`rung-back-${idx}`}
            x1={x1}
            y1={y}
            x2={x2}
            y2={y}
            stroke="#818cf8"
            strokeWidth="2"
            strokeOpacity="0.35"
            strokeLinecap="round"
          />
        ))}

      {/* Strand 2 (back) */}
      <path
        d={toPath(strand2Points)}
        stroke="url(#dna-strand2)"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        opacity="0.6"
        filter="url(#dna-glow)"
      />

      {/* Strand 1 (front) */}
      <path
        d={toPath(strand1Points)}
        stroke="url(#dna-strand1)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
        filter="url(#dna-glow)"
      />

      {/* Front rungs */}
      {rungs
        .filter(([, , , , inFront]) => inFront)
        .map(([x1, x2, y, idx]) => (
          <g key={`rung-front-${idx}`}>
            <line
              x1={x1}
              y1={y}
              x2={x2}
              y2={y}
              stroke="#22d3ee"
              strokeWidth="2"
              strokeOpacity="0.55"
              strokeLinecap="round"
            />
            {/* Base pair nodes */}
            <circle cx={x1} cy={y} r="3" fill="#22d3ee" opacity="0.75" />
            <circle cx={x2} cy={y} r="3" fill="#a78bfa" opacity="0.75" />
          </g>
        ))}

      {/* Floating particle dots */}
      {[0.15, 0.4, 0.65, 0.88].map((t, i) => (
        <circle
          key={`dot-${i}`}
          cx={cx + (i % 2 === 0 ? amplitude * 1.3 : -amplitude * 1.3)}
          cy={t * height}
          r="2.5"
          fill={i % 2 === 0 ? '#22d3ee' : '#a78bfa'}
          className="animate-pulse-soft"
          opacity="0.5"
        />
      ))}
    </svg>
  );
};
