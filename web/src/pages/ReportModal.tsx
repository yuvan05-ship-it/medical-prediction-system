/** PDF report generation modal */

import { useState, useRef, useEffect } from 'react';
import { X, Download, Loader2, AlertTriangle } from 'lucide-react';
import { Modal } from '../components/ui';
import { base64ToDataUrl } from '../utils/base64';
import { formatTimestamp, formatProbability, getPredictionLabel } from '../utils/format';
import type { PathologyPrediction } from '../types/api';
import { jsPDF } from 'jspdf';
import html2canvas from 'html2canvas';

interface ReportData {
  module: string;
  timestamp: number;
  originalImage: string;
  enhancedImage: string;
  gradcamImage?: string;
  predictions: PathologyPrediction[];
  timings: { total: number; enhancement: number; inference: number; gradcam?: number };
  settings: Record<string, unknown> | {
    denoise_method: string;
    denoise_strength: number;
    clahe_clip_limit: number;
    clahe_tile_size: number;
    unsharp_amount: number;
    unsharp_radius: number;
  };
}

interface ReportModalProps {
  isOpen: boolean;
  onClose: () => void;
  data: ReportData;
}

export function ReportModal({ isOpen, onClose, data }: ReportModalProps) {
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const contentRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (isOpen) {
      setError(null);
      setProgress(0);
    }
  }, [isOpen]);

  const generatePDF = async () => {
    if (!contentRef.current) return;

    setGenerating(true);
    setError(null);
    setProgress(10);

    try {
      const canvas = await html2canvas(contentRef.current, {
        scale: 2,
        useCORS: true,
        logging: false,
        backgroundColor: '#ffffff',
      });
      setProgress(50);

      const imgData = canvas.toDataURL('image/png');
      const pdf = new jsPDF({
        orientation: 'portrait',
        unit: 'mm',
        format: 'a4',
      });

      const pageWidth = pdf.internal.pageSize.getWidth();
      const pageHeight = pdf.internal.pageSize.getHeight();
      const imgWidth = pageWidth - 20;
      const imgHeight = (canvas.height * imgWidth) / canvas.width;

      let heightLeft = imgHeight;
      let position = 10;

      pdf.addImage(imgData, 'PNG', 10, position, imgWidth, imgHeight);
      heightLeft -= pageHeight - 20;

      while (heightLeft > 0) {
        position = heightLeft - imgHeight;
        pdf.addPage();
        pdf.addImage(imgData, 'PNG', 10, position, imgWidth, imgHeight);
        heightLeft -= pageHeight - 20;
      }
      setProgress(90);

      const filename = `medical_report_${data.module}_${formatTimestamp(data.timestamp).replace(/[:\s]/g, '-')}.pdf`;
      pdf.save(filename);
      setProgress(100);

      setTimeout(() => {
        setGenerating(false);
        onClose();
      }, 500);
    } catch (err) {
      console.error('PDF generation failed:', err);
      setError('Failed to generate PDF. Please try again.');
      setGenerating(false);
    }
  };

  const moduleLabels: Record<string, string> = {
    chest_xray: 'Chest X-ray (CheXpert 14)',
    retinopathy: 'Diabetic Retinopathy',
    kidney: 'Kidney Disease',
    ecg: 'ECG Classification',
    enhance_only: 'Enhancement Only',
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title="Generate PDF Report"
      size="xl"
    >
      <div className="max-h-[80vh] overflow-y-auto">
        {error && (
          <div className="mb-4 p-3 rounded-lg bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 text-sm flex items-center gap-2" role="alert">
            <AlertTriangle className="w-5 h-5 flex-shrink-0" />
            {error}
          </div>
        )}

        <div
          ref={contentRef}
          className="p-6 bg-white dark:bg-gray-900 min-h-[600px]"
          style={{ width: '210mm', minHeight: '297mm' }}
        >
          {/* Header */}
          <div className="mb-8 pb-6 border-b-2 border-gray-300 dark:border-gray-600">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Medical Prediction Report</h1>
                <p className="text-gray-600 dark:text-gray-400 mt-1">
                  {moduleLabels[data.module] || data.module}
                </p>
              </div>
              <div className="text-right text-sm text-gray-500 dark:text-gray-400">
                <p>Generated: {formatTimestamp(Date.now())}</p>
                <p>Study: {formatTimestamp(data.timestamp)}</p>
              </div>
            </div>

            {/* Disclaimer */}
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm text-amber-900 dark:bg-amber-900/30 dark:border-amber-800 dark:text-amber-100">
              <p className="font-medium">⚠️ RESEARCH/EDUCATIONAL USE ONLY</p>
              <p className="mt-1">This report is generated by an AI research system and is NOT a medical diagnosis.
              Model predictions may be incorrect. Always consult qualified healthcare professionals for medical decisions.</p>
            </div>
          </div>

          {/* Images */}
          <div className="grid grid-cols-3 gap-4 mb-8">
            <div className="bg-gray-50 dark:bg-gray-800 rounded-lg p-2">
              <p className="text-xs font-medium text-gray-500 dark:text-gray-400 mb-2 text-center">Original Image</p>
              <img
                src={data.originalImage}
                alt="Original medical image"
                className="w-full aspect-square object-cover rounded"
              />
            </div>
            <div className="bg-gray-50 dark:bg-gray-800 rounded-lg p-2">
              <p className="text-xs font-medium text-gray-500 dark:text-gray-400 mb-2 text-center">Enhanced Image</p>
              <img
                src={base64ToDataUrl(data.enhancedImage)}
                alt="Enhanced medical image"
                className="w-full aspect-square object-cover rounded"
              />
            </div>
            <div className="bg-gray-50 dark:bg-gray-800 rounded-lg p-2">
              <p className="text-xs font-medium text-gray-500 dark:text-gray-400 mb-2 text-center">
                {data.gradcamImage ? 'Grad-CAM Overlay' : 'Grad-CAM'}
              </p>
              {data.gradcamImage ? (
                <img
                  src={base64ToDataUrl(data.gradcamImage)}
                  alt="Grad-CAM visualization"
                  className="w-full aspect-square object-cover rounded"
                />
              ) : (
                <div className="w-full aspect-square flex items-center justify-center text-gray-400 dark:text-gray-500">
                  <p className="text-xs">Not generated</p>
                </div>
              )}
            </div>
          </div>

          {/* Predictions */}
          {data.predictions.length > 0 && (
            <div className="mb-8">
              <h2 className="text-xl font-semibold text-gray-900 dark:text-white mb-4">Pathology Predictions</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm border-collapse">
                  <thead>
                    <tr className="border-b-2 border-gray-300 dark:border-gray-600">
                      <th className="px-3 py-2 text-left font-medium text-gray-500 dark:text-gray-400">Pathology</th>
                      <th className="px-3 py-2 text-right font-medium text-gray-500 dark:text-gray-400">Probability</th>
                      <th className="px-3 py-2 text-center font-medium text-gray-500 dark:text-gray-400">Prediction</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.predictions.map((pred, index) => {
                      const { text, class: badgeClass } = getPredictionLabel(pred.prediction);
                      return (
                        <tr key={`${pred.name}-${index}`} className="border-b border-gray-200 dark:border-gray-700">
                          <td className="px-3 py-2 font-medium text-gray-900 dark:text-gray-100">{pred.name}</td>
                          <td className="px-3 py-2 text-right font-mono text-gray-700 dark:text-gray-300">{formatProbability(pred.probability)}</td>
                          <td className="px-3 py-2 text-center">
                            <span className={badgeClass}>{text}</span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Timing & Settings */}
          <div className="grid grid-cols-2 gap-8">
            <div>
              <h3 className="font-semibold text-gray-900 dark:text-white mb-3">Processing Times</h3>
              <dl className="space-y-2 text-sm">
                <div className="flex justify-between">
                  <dt className="text-gray-600 dark:text-gray-400">Total</dt>
                  <dd className="font-mono text-gray-900 dark:text-gray-100">{data.timings.total.toFixed(2)}s</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600 dark:text-gray-400">Enhancement</dt>
                  <dd className="font-mono text-gray-900 dark:text-gray-100">{data.timings.enhancement.toFixed(2)}s</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600 dark:text-gray-400">Inference</dt>
                  <dd className="font-mono text-gray-900 dark:text-gray-100">{data.timings.inference.toFixed(2)}s</dd>
                </div>
                {data.timings.gradcam && (
                  <div className="flex justify-between">
                    <dt className="text-gray-600 dark:text-gray-400">Grad-CAM</dt>
                    <dd className="font-mono text-gray-900 dark:text-gray-100">{data.timings.gradcam.toFixed(2)}s</dd>
                  </div>
                )}
              </dl>
            </div>

            <div>
              <h3 className="font-semibold text-gray-900 dark:text-white mb-3">Enhancement Settings</h3>
              <dl className="space-y-2 text-sm">
                {Object.entries(data.settings).map(([key, value]) => (
                  <div key={key} className="flex justify-between">
                    <dt className="text-gray-600 dark:text-gray-400 capitalize">{key.replace(/_/g, ' ')}</dt>
                    <dd className="font-mono text-gray-900 dark:text-gray-100">{String(value)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>
        </div>

        {/* Footer actions */}
        <div className="mt-6 flex justify-end gap-3 pt-4 border-t border-gray-200 dark:border-gray-700">
          <button
            onClick={onClose}
            disabled={generating}
            className="btn-secondary"
          >
            <X className="w-4 h-4 mr-1" />
            Cancel
          </button>
          <button
            onClick={generatePDF}
            disabled={generating}
            className="btn-primary flex items-center gap-2"
          >
            {generating ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Generating… {progress}%
              </>
            ) : (
              <>
                <Download className="w-4 h-4" />
                Generate & Download PDF
              </>
            )}
          </button>
        </div>
      </div>
    </Modal>
  );
}