/** Persistent medical disclaimer banner */

import { useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import { Modal } from './ui';

const DISCLAIMER_TEXT = `
IMPORTANT MEDICAL DISCLAIMER

This system is for RESEARCH AND EDUCATIONAL PURPOSES ONLY.

• NOT a medical device
• NOT approved by FDA, CE, or any regulatory body
• NOT for clinical diagnosis or treatment decisions
• Model predictions may be incorrect
• Always consult qualified healthcare professionals for medical decisions

No liability is accepted for any medical decisions based on this system.

See MEDICAL_DISCLAIMER.md for the full disclaimer.
`.trim();

export function DisclaimerBanner() {
  const [showFull, setShowFull] = useState(false);

  return (
    <>
      <div
        className="bg-amber-50 border-b border-amber-200 dark:bg-amber-900/30 dark:border-amber-800"
        role="status"
        aria-live="polite"
      >
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 dark:text-amber-400 flex-shrink-0 mt-0.5" aria-hidden="true" />
          <div className="flex-1">
            <p className="text-sm font-medium text-amber-900 dark:text-amber-100">
              ⚠️ Research/Education Only — Not a Medical Device
            </p>
            <p className="text-xs text-amber-800 dark:text-amber-200 mt-1">
              Model outputs are not clinical diagnoses. Always consult qualified healthcare professionals.
            </p>
          </div>
          <button
            onClick={() => setShowFull(true)}
            className="text-sm text-amber-700 dark:text-amber-300 hover:underline flex-shrink-0"
          >
            Read full disclaimer
          </button>
        </div>
      </div>

      <Modal
        isOpen={showFull}
        onClose={() => setShowFull(false)}
        title="Medical Disclaimer"
        size="lg"
      >
        <div className="prose prose-sm dark:prose-invert max-w-none whitespace-pre-wrap text-gray-700 dark:text-gray-300">
          {DISCLAIMER_TEXT}
        </div>
        <div className="mt-6 flex justify-end gap-2">
          <button onClick={() => setShowFull(false)} className="btn-primary">
            Understood
          </button>
        </div>
      </Modal>
    </>
  );
}