/** History drawer/sidebar with thumbnails */

import { useState } from 'react';
import { Clock, Download, Trash2 } from 'lucide-react';
import { Modal } from './ui';
import { base64ToDataUrl } from '../utils/base64';
import { formatTimestamp } from '../utils/format';
import type { HistoryEntry } from '../types/api';

interface HistoryDrawerProps {
  history: HistoryEntry[];
  onLoad: (entry: HistoryEntry) => void;
  onDelete: (id: string) => void;
  onClear: () => void;
  isOpen: boolean;
  onClose: () => void;
}

export function HistoryDrawer({
  history,
  onLoad,
  onDelete,
  onClear,
  isOpen,
  onClose,
}: HistoryDrawerProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  return (
    <Modal isOpen={isOpen} onClose={onClose} title="Prediction History" size="lg">
      <div className="max-h-[70vh] overflow-y-auto">
        {history.length === 0 ? (
          <div className="text-center py-12">
            <Clock className="w-12 h-12 mx-auto text-gray-400 dark:text-gray-500 mb-3" />
            <p className="text-gray-500 dark:text-gray-400">No history yet</p>
            <p className="text-sm text-gray-400 dark:text-gray-500 mt-1">
              Predictions will appear here
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {history.map((entry) => (
              <div
                key={entry.id}
                className={`flex gap-3 p-3 rounded-lg transition-colors ${
                  hoveredId === entry.id ? 'bg-gray-100 dark:bg-gray-800' : 'hover:bg-gray-50 dark:hover:bg-gray-800/50'
                }`}
                onMouseEnter={() => setHoveredId(entry.id)}
                onMouseLeave={() => setHoveredId(null)}
              >
                <div className="relative w-20 h-20 flex-shrink-0 rounded-lg overflow-hidden bg-gray-100 dark:bg-gray-800">
                  <img
                    src={base64ToDataUrl(entry.enhancedImage)}
                    alt={`Enhanced image from ${formatTimestamp(entry.timestamp)}`}
                    className="w-full h-full object-cover"
                  />
                  {entry.gradcamImage && (
                    <div className="absolute inset-0 bg-red-500/30 mix-blend-multiply" />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="font-medium text-gray-900 dark:text-gray-100 truncate">
                        {entry.module?.replace('_', ' ').toUpperCase() || 'ENHANCE'}
                      </p>
                      <p className="text-xs text-gray-500 dark:text-gray-400">
                        {formatTimestamp(entry.timestamp)}
                      </p>
                    </div>
                    <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                      <button
                        onClick={() => onLoad(entry)}
                        className="p-1.5 rounded hover:bg-gray-200 dark:hover:bg-gray-700 transition-colors"
                        aria-label="Load this result"
                      >
                        <Download className="w-4 h-4" />
                      </button>
                      <button
                        onClick={() => onDelete(entry.id)}
                        className="p-1.5 rounded hover:bg-red-100 dark:hover:bg-red-900/30 transition-colors text-red-600"
                        aria-label="Delete from history"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                  {entry.topPrediction && (
                    <p className="mt-1 text-sm text-gray-600 dark:text-gray-400">
                      Top: <span className="font-medium">{entry.topPrediction.label || entry.topPrediction.name}</span>{' '}
                      ({((entry.topPrediction.probability) * 100).toFixed(1)}%)
                    </p>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}

        {history.length > 0 && (
          <div className="mt-4 pt-4 border-t border-gray-200 dark:border-gray-700">
            <button
              onClick={onClear}
              className="w-full btn-secondary text-sm"
            >
              <Trash2 className="w-4 h-4" />
              Clear History
            </button>
          </div>
        )}
      </div>
    </Modal>
  );
}