/** API health status indicator */

import { useHealth } from '../hooks/useApi';
import { Circle, Wifi, WifiOff } from 'lucide-react';

export function HealthIndicator() {
  const { data, isLoading, error } = useHealth();

  if (isLoading) {
    return (
      <span className="flex items-center gap-1.5 text-gray-500 dark:text-gray-400" aria-label="Checking API status">
        <Circle className="w-3 h-3 text-gray-400 animate-pulse" aria-hidden="true" />
        <span className="text-xs">Connecting…</span>
      </span>
    );
  }

  if (error || !data || data.status !== 'healthy') {
    return (
      <span className="flex items-center gap-1.5 text-red-600 dark:text-red-400" aria-label="API unavailable">
        <WifiOff className="w-4 h-4" aria-hidden="true" />
        <span className="text-xs font-medium">API Offline</span>
      </span>
    );
  }

  const modelCount = Object.values(data.models_loaded).filter(Boolean).length;
  const totalModels = Object.keys(data.models_loaded).length;

  return (
    <span className="flex items-center gap-1.5 text-green-600 dark:text-green-400" aria-label="API healthy">
      <Wifi className="w-4 h-4" aria-hidden="true" />
      <span className="text-xs font-medium">API Online</span>
      {totalModels > 0 && (
        <span className="text-xs text-gray-500 dark:text-gray-400 px-2 py-0.5 rounded bg-gray-100 dark:bg-gray-800">
          {modelCount}/{totalModels} models
        </span>
      )}
    </span>
  );
}