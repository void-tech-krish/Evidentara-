import React from 'react';

interface HeartAnatomyProps {
  className?: string;
  width?: number;
  height?: number;
}

/**
 * Pure SVG anatomical & rhythmic Heart illustration with EKG wave.
 * High-fidelity, self-contained, theme-aware with cardiac pulse animation.
 */
export const HeartAnatomy: React.FC<HeartAnatomyProps> = ({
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
        {/* Heart gradient */}
        <linearGradient id="heart-grad-main" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#f43f5e" stopOpacity="0.95" />
          <stop offset="50%" stopColor="#e11d48" stopOpacity="0.85" />
          <stop offset="100%" stopColor="#9f1239" stopOpacity="0.9" />
        </linearGradient>

        {/* Aorta & Great Vessels Gradient */}
        <linearGradient id="aorta-grad" x1="0%" y1="100%" x2="0%" y2="0%">
          <stop offset="0%" stopColor="#e11d48" />
          <stop offset="100%" stopColor="#fb7185" />
        </linearGradient>

        {/* Pulmonary Artery Blue/Cyan Gradient */}
        <linearGradient id="pulmonary-grad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#0284c7" />
          <stop offset="100%" stopColor="#38bdf8" />
        </linearGradient>

        {/* Ambient Glow */}
        <filter id="heart-glow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="6" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>

        <linearGradient id="ekg-grad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.2" />
          <stop offset="50%" stopColor="#38bdf8" stopOpacity="1" />
          <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.2" />
        </linearGradient>
      </defs>

      {/* Subtle background cardiac halo */}
      <circle cx="120" cy="125" r="75" fill="#f43f5e" opacity="0.12" filter="url(#heart-glow)" />

      {/* Superior Vena Cava (Right upper blue vessel) */}
      <path
        d="M 85 45 L 85 85 C 85 92 90 98 95 100"
        stroke="url(#pulmonary-grad)"
        strokeWidth="10"
        strokeLinecap="round"
      />

      {/* Aortic Arch (Curving main red vessel) */}
      <path
        d="M 112 85 C 112 50 145 42 155 60 C 160 70 158 85 155 100"
        stroke="url(#aorta-grad)"
        strokeWidth="14"
        strokeLinecap="round"
        fill="none"
      />

      {/* Aortic branches (Brachiocephalic, Carotid, Subclavian) */}
      <line x1="125" y1="52" x2="120" y2="35" stroke="url(#aorta-grad)" strokeWidth="6" strokeLinecap="round" />
      <line x1="138" y1="50" x2="137" y2="32" stroke="url(#aorta-grad)" strokeWidth="5.5" strokeLinecap="round" />
      <line x1="150" y1="54" x2="153" y2="36" stroke="url(#aorta-grad)" strokeWidth="5" strokeLinecap="round" />

      {/* Pulmonary Trunk crossing in front of Aorta */}
      <path
        d="M 130 95 C 120 85 105 82 92 86 C 82 90 75 98 75 110"
        stroke="url(#pulmonary-grad)"
        strokeWidth="11"
        strokeLinecap="round"
        fill="none"
      />

      {/* Main Heart Silhouette (Ventricular & Atrial Mass) */}
      <path
        d="M 120 185
           C 95 168 62 135 62 108
           C 62 88 78 74 98 74
           C 110 74 120 82 120 90
           C 120 82 130 74 142 74
           C 162 74 178 88 178 108
           C 178 135 145 168 120 185 Z"
        fill="url(#heart-grad-main)"
        filter="url(#heart-glow)"
        opacity="0.95"
      />

      {/* Left Ventricle internal muscular depth contour */}
      <path
        d="M 120 96 C 120 120 128 150 120 178"
        stroke="#fda4af"
        strokeWidth="2.5"
        strokeLinecap="round"
        opacity="0.6"
      />

      {/* Coronary Artery Branch (Left anterior descending artery) */}
      <path
        d="M 115 102
           C 110 115 125 128 116 145
           C 112 152 114 162 118 172"
        stroke="#fecdd3"
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray="4 2"
      />
      <path
        d="M 116 120 C 104 125 98 132 94 140"
        stroke="#fecdd3"
        strokeWidth="1.5"
        strokeLinecap="round"
        opacity="0.75"
      />

      {/* Cardiac Electrocardiogram (EKG/ECG) rhythm wave overlay */}
      <path
        d="M 30 145
           L 65 145
           L 72 140
           L 78 145
           L 84 145
           L 90 120
           L 96 165
           L 102 135
           L 108 148
           L 114 145
           L 140 145
           L 148 138
           L 155 145
           L 210 145"
        stroke="url(#ekg-grad)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="animate-dash-flow"
      />

      {/* Vital Cardiac Rate Pulse Badge */}
      <g transform="translate(150, 160)">
        <rect width="66" height="24" rx="12" fill="#0f172a" opacity="0.85" stroke="#38bdf8" strokeWidth="1" />
        <circle cx="12" cy="12" r="4" fill="#f43f5e" className="animate-ping" opacity="0.75" />
        <circle cx="12" cy="12" r="3" fill="#f43f5e" />
        <text x="24" y="15" fill="#f8fafc" fontSize="10" fontWeight="bold" fontFamily="monospace">
          72 BPM
        </text>
      </g>
    </svg>
  );
};
