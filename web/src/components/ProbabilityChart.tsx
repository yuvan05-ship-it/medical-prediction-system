/** Horizontal bar chart of pathology probabilities */

import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import type { PathologyPrediction } from '../types/api';

interface ProbabilityChartProps {
  predictions: PathologyPrediction[];
  height?: number;
}

export function ProbabilityChart({ predictions, height = 300 }: ProbabilityChartProps) {
  if (!predictions.length) {
    return (
      <div className="h-[300px] flex items-center justify-center bg-gray-50 dark:bg-gray-800/50 rounded-lg">
        <p className="text-gray-500 dark:text-gray-400">No data to display</p>
      </div>
    );
  }

  // Sort by probability ascending for horizontal bar chart
  const data = [...predictions].sort((a, b) => a.probability - b.probability);

  const colors = data.map((d) =>
    d.prediction === 1 ? '#dc2626' : '#16a34a'
  );

  return (
    <div className="h-[300px]">
      <ResponsiveContainer width="100%" height={height}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 10, right: 30, left: 10, bottom: 10 }}
        >
          <YAxis
            type="category"
            dataKey="name"
            width={180}
            tick={{ fontSize: 11, fill: '#374151' }}
            tickFormatter={(name) => name.length > 25 ? name.slice(0, 25) + '…' : name}
          />
          <XAxis
            type="number"
            domain={[0, 1]}
            tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
            tick={{ fontSize: 11, fill: '#374151' }}
            tickCount={5}
          />
          <Tooltip
            formatter={(value: number) => [formatProbability(value), 'Probability']}
            contentStyle={{
              backgroundColor: '#fff',
              border: '1px solid #e5e7eb',
              borderRadius: '8px',
              boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
            }}
            labelFormatter={(name) => name}
          />
          <Bar
            dataKey="probability"
            radius={[0, 4, 4, 0]}
            maxBarSize={24}
          >
            {data.map((_, index) => (
              <Cell key={`cell-${index}`} fill={colors[index]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function formatProbability(prob: number): string {
  return `${(prob * 100).toFixed(1)}%`;
}