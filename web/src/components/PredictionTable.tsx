/** Sortable table of all pathology predictions */

import { useState } from 'react';
import { ChevronUp, ChevronDown, ArrowUpDown } from 'lucide-react';
import { formatProbability, getPredictionLabel, sortPredictions } from '../utils/format';
import type { PathologyPrediction } from '../types/api';

interface PredictionTableProps {
  predictions: PathologyPrediction[];
}

type SortKey = 'name' | 'probability' | 'prediction';

const SORT_KEYS: { key: SortKey; label: string }[] = [
  { key: 'name', label: 'Pathology' },
  { key: 'probability', label: 'Probability' },
  { key: 'prediction', label: 'Prediction' },
];

export function PredictionTable({ predictions }: PredictionTableProps) {
  const [sortBy, setSortBy] = useState<SortKey>('probability');
  const [ascending, setAscending] = useState(false);

  const sorted = sortPredictions(predictions, sortBy, ascending);

  const handleSort = (key: SortKey) => {
    if (sortBy === key) {
      setAscending(!ascending);
    } else {
      setSortBy(key);
      setAscending(key === 'name');
    }
  };

  const SortIcon = ({ key }: { key: SortKey }) => {
    if (sortBy !== key) return <ArrowUpDown className="w-4 h-4 text-gray-400" />;
    return ascending ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />;
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm" role="table">
        <thead>
          <tr className="border-b border-gray-200 dark:border-gray-700">
            {SORT_KEYS.map(({ key, label }) => (
              <th
                key={key}
                scope="col"
                className="px-4 py-3 text-left font-medium text-gray-500 dark:text-gray-400 cursor-pointer hover:text-gray-900 dark:hover:text-gray-100 select-none flex items-center gap-1"
                onClick={() => handleSort(key)}
              >
                {label}
                <SortIcon key={key} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-gray-200 dark:divide-gray-700">
          {sorted.map((pred, index) => {
            const { text, class: badgeClass } = getPredictionLabel(pred.prediction);
            return (
              <tr key={`${pred.name}-${index}`} className="hover:bg-gray-50 dark:hover:bg-gray-800/50">
                <td className="px-4 py-3 font-medium text-gray-900 dark:text-gray-100">{pred.name}</td>
                <td className="px-4 py-3 font-mono text-gray-700 dark:text-gray-300">
                  {formatProbability(pred.probability)}
                </td>
                <td className="px-4 py-3">
                  <span className={badgeClass}>{text}</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {predictions.length === 0 && (
        <p className="text-center text-gray-500 dark:text-gray-400 py-8">No predictions available</p>
      )}
    </div>
  );
}