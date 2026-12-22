/** Processing timing badges */

import { Clock, Zap, Brain, Eye } from 'lucide-react';
import { formatTime } from '../utils/format';

interface TimingBadgesProps {
  total: number;
  enhancement: number;
  inference?: number;
  gradcam?: number;
}

export function TimingBadges({ total, enhancement, inference = 0, gradcam }: TimingBadgesProps) {
  const inferenceMs = inference ?? 0;
  return (
    <div className="flex flex-wrap items-center gap-2" role="list" aria-label="Processing times">
      <span className="badge badge-info flex items-center gap-1" role="listitem">
        <Clock className="w-3.5 h-3.5" aria-hidden="true" />
        Total: {formatTime(total)}
      </span>
      <span className="badge bg-blue-100 text-blue-800 dark:bg-blue-900/30 dark:text-blue-400 flex items-center gap-1" role="listitem">
        <Zap className="w-3.5 h-3.5" aria-hidden="true" />
        Enhance: {formatTime(enhancement)}
      </span>
      <span className="badge bg-purple-100 text-purple-800 dark:bg-purple-900/30 dark:text-purple-400 flex items-center gap-1" role="listitem">
        <Brain className="w-3.5 h-3.5" aria-hidden="true" />
        Inference: {formatTime(inferenceMs)}
      </span>
      {gradcam !== undefined && (
        <span className="badge bg-pink-100 text-pink-800 dark:bg-pink-900/30 dark:text-pink-400 flex items-center gap-1" role="listitem">
          <Eye className="w-3.5 h-3.5" aria-hidden="true" />
          Grad-CAM: {formatTime(gradcam)}
        </span>
      )}
    </div>
  );
}