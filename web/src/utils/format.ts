/** Formatting utilities */

export function formatProbability(prob: number): string {
  return `${(prob * 100).toFixed(1)}%`;
}

export function formatTime(ms: number): string {
  if (ms < 1000) return `${ms.toFixed(0)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatTimestamp(timestamp: string | number | Date): string {
  const date = new Date(timestamp);
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function getPredictionLabel(prediction: 0 | 1): { text: string; class: string } {
  return prediction === 1
    ? { text: 'Positive', class: 'badge-danger' }
    : { text: 'Negative', class: 'badge-success' };
}

export function sortPredictions(
  predictions: Array<{ name: string; probability: number; prediction: 0 | 1 }>,
  sortBy: 'probability' | 'name' | 'prediction' = 'probability',
  ascending = false
): Array<{ name: string; probability: number; prediction: 0 | 1 }> {
  return [...predictions].sort((a, b) => {
    let comparison = 0;
    if (sortBy === 'probability') {
      comparison = a.probability - b.probability;
    } else if (sortBy === 'name') {
      comparison = a.name.localeCompare(b.name);
    } else if (sortBy === 'prediction') {
      comparison = a.prediction - b.prediction;
    }
    return ascending ? comparison : -comparison;
  });
}