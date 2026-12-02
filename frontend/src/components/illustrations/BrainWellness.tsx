import React from 'react';

interface BrainWellnessProps {
  className?: string;
  width?: number;
  height?: number;
}

/**
 * Pure SVG anatomical & synaptic Brain illustration.
 * Features cerebral lobes, neural pathways, and synaptic nodes.
 */
export const BrainWellness: React.FC<BrainWellnessProps> = ({
  className = '',
  width = 240,
  height = 240,
}) => {
  return (
    <svg
      viewBox="0 0 240 240"
      width={width}
      height={height}
      className={`animate-float-slow ${className}`}
      aria-hidden="true"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <linearGradient id="brain-grad-main" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#818cf8" stopOpacity="0.9" />
          <stop offset="50%" stopColor="#6366f1" stopOpacity="0.8" />
          <stop offset="100%" stopColor="#a855f7" stopOpacity="0.9" />
        </linearGradient>

        <linearGradient id="synapse-grad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#38bdf8" />
          <stop offset="100%" stopColor="#c084fc" />
        </linearGradient>

        <filter id="brain-glow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Background glow halo */}
      <circle cx="120" cy="115" r="70" fill="#6366f1" opacity="0.1" filter="url(#brain-glow)" />

      {/* Left Hemisphere (Frontal & Temporal Lobe Contours) */}
      <path
        d="M 115 50
           C 95 48 70 58 55 78
           C 42 94 40 115 45 132
           C 48 145 60 155 72 158
           C 82 160 92 152 98 160
           C 104 168 108 178 115 180 Z"
        fill="url(#brain-grad-main)"
        opacity="0.88"
        filter="url(#brain-glow)"
      />

      {/* Right Hemisphere (Parietal & Occipital Lobe Contours) */}
      <path
        d="M 125 50
           C 145 48 170 58 185 78
           C 198 94 200 115 195 132
           C 192 145 180 155 168 158
           C 158 160 148 152 142 160
           C 136 168 132 178 125 180 Z"
        fill="url(#brain-grad-main)"
        opacity="0.92"
        filter="url(#brain-glow)"
      />

      {/* Longitudinal Cerebral Fissure (Center midline) */}
      <line x1="120" y1="46" x2="120" y2="182" stroke="#38bdf8" strokeWidth="2" strokeDasharray="3 3" opacity="0.8" />

      {/* Cerebral Sulci & Gyri (Brain folds & grooves) */}
      <path
        d="M 70 75 C 80 82 85 95 78 105 C 72 112 60 115 62 125"
        stroke="#e0e7ff"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.65"
      />
      <path
        d="M 90 65 C 100 78 98 98 88 110 C 82 118 84 130 92 138"
        stroke="#e0e7ff"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.65"
      />
      <path
        d="M 170 75 C 160 82 155 95 162 105 C 168 112 180 115 178 125"
        stroke="#e0e7ff"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.65"
      />
      <path
        d="M 150 65 C 140 78 142 98 152 110 C 158 118 156 130 148 138"
        stroke="#e0e7ff"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.65"
      />

      {/* Neural Synaptic Network & Axonal Paths */}
      <path
        d="M 55 95 L 85 105 L 120 85 L 155 105 L 185 95"
        stroke="url(#synapse-grad)"
        strokeWidth="1.5"
        className="animate-dash-flow"
        opacity="0.8"
      />
      <path
        d="M 72 135 L 100 125 L 120 145 L 140 125 L 168 135"
        stroke="url(#synapse-grad)"
        strokeWidth="1.5"
        className="animate-dash-flow"
        opacity="0.8"
      />

      {/* Synaptic nodes */}
      {[
        [85, 105], [120, 85], [155, 105],
        [100, 125], [120, 145], [140, 125],
        [70, 78], [170, 78]
      ].map(([x, y], idx) => (
        <circle
          key={idx}
          cx={x}
          cy={y}
          r="3"
          fill="#38bdf8"
          className="animate-pulse-soft"
          opacity="0.9"
        />
      ))}

      {/* Neurotransmitters pill badge */}
      <g transform="translate(70, 192)">
        <rect width="100" height="22" rx="11" fill="#0f172a" opacity="0.85" stroke="#818cf8" strokeWidth="1" />
        <circle cx="12" cy="11" r="3.5" fill="#38bdf8" />
        <text x="22" y="14" fill="#f8fafc" fontSize="9" fontWeight="bold" fontFamily="monospace">
          SYNAPTIC FOCUS
        </text>
      </g>
    </svg>
  );
};
