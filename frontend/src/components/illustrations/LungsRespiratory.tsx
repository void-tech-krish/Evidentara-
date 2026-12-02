import React from 'react';

interface LungsRespiratoryProps {
  className?: string;
  width?: number;
  height?: number;
}

/**
 * Pure SVG anatomical Lungs illustration with airway branching and oxygen diffusion markers.
 */
export const LungsRespiratory: React.FC<LungsRespiratoryProps> = ({
  className = '',
  width = 240,
  height = 240,
}) => {
  return (
    <svg
      viewBox="0 0 240 240"
      width={width}
      height={height}
      className={`animate-pulse-soft ${className}`}
      aria-hidden="true"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <linearGradient id="lungs-grad-main" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.85" />
          <stop offset="50%" stopColor="#0284c7" stopOpacity="0.75" />
          <stop offset="100%" stopColor="#0f766e" stopOpacity="0.85" />
        </linearGradient>

        <linearGradient id="trachea-grad" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="#cbd5e1" />
          <stop offset="100%" stopColor="#38bdf8" />
        </linearGradient>

        <filter id="lungs-glow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Background glow halo */}
      <circle cx="120" cy="130" r="70" fill="#0284c7" opacity="0.1" filter="url(#lungs-glow)" />

      {/* Trachea (Windpipe) */}
      <rect x="114" y="35" width="12" height="45" rx="6" fill="url(#trachea-grad)" />
      {/* Cartilage rings */}
      {[42, 49, 56, 63, 70].map((y, i) => (
        <line key={i} x1="114" y1={y} x2="126" y2={y} stroke="#64748b" strokeWidth="1.5" />
      ))}

      {/* Carina / Bronchial bifurcation */}
      <path
        d="M 120 78 L 95 98 M 120 78 L 145 98"
        stroke="url(#trachea-grad)"
        strokeWidth="6"
        strokeLinecap="round"
      />

      {/* Left Lung Silhouette (Anatomical Right) */}
      <path
        d="M 92 98
           C 75 98 52 110 45 130
           C 36 152 42 178 62 188
           C 78 195 95 190 102 175
           C 106 165 105 142 105 125
           C 105 108 100 98 92 98 Z"
        fill="url(#lungs-grad-main)"
        opacity="0.9"
        filter="url(#lungs-glow)"
      />

      {/* Right Lung Silhouette with cardiac notch */}
      <path
        d="M 148 98
           C 165 98 188 110 195 130
           C 204 152 198 178 178 188
           C 162 195 145 190 138 175
           C 134 165 135 142 135 125
           C 135 108 140 98 148 98 Z"
        fill="url(#lungs-grad-main)"
        opacity="0.9"
        filter="url(#lungs-glow)"
      />

      {/* Internal Bronchial Tree Branching */}
      <path
        d="M 95 98 L 78 125 M 78 125 L 65 145 M 78 125 L 85 150"
        stroke="#e0f2fe"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.75"
      />
      <path
        d="M 145 98 L 162 125 M 162 125 L 175 145 M 162 125 L 155 150"
        stroke="#e0f2fe"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.75"
      />

      {/* Oxygen / SpO2 Exchange particles */}
      {[
        [60, 138], [88, 165], [70, 172],
        [180, 138], [152, 165], [170, 172]
      ].map(([x, y], idx) => (
        <circle key={idx} cx={x} cy={y} r="3" fill="#38bdf8" className="animate-pulse-soft" opacity="0.85" />
      ))}

      {/* Oxygen SpO2 pill badge */}
      <g transform="translate(75, 198)">
        <rect width="90" height="22" rx="11" fill="#0f172a" opacity="0.85" stroke="#38bdf8" strokeWidth="1" />
        <circle cx="12" cy="11" r="3.5" fill="#38bdf8" />
        <text x="22" y="14" fill="#f8fafc" fontSize="9" fontWeight="bold" fontFamily="monospace">
          SpO2: 98%
        </text>
      </g>
    </svg>
  );
};
