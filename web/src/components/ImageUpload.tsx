/** Drag-and-drop image upload with preview and validation */

import { useState, useCallback, useRef } from 'react';
import { Upload, X, AlertCircle, CheckCircle } from 'lucide-react';
import { validateImageFile } from '../utils/base64';

interface ImageUploadProps {
  preview: string | null;
  onSelect: (file: File) => void;
  onClear: () => void;
  disabled?: boolean;
  accept?: string;
  maxSizeMB?: number;
}

export function ImageUpload({
  preview,
  onSelect,
  onClear,
  disabled,
  accept = 'image/*',
  maxSizeMB = 10,
}: ImageUploadProps) {
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback((file: File) => {
    const validation = validateImageFile(file, maxSizeMB);
    if (!validation.valid) {
      setError(validation.error || 'Invalid file');
      return;
    }

    setError(null);
    onSelect(file);
  }, [onSelect, maxSizeMB]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (disabled) return;
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) handleFile(droppedFile);
  }, [disabled, handleFile]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setDragActive(true);
  }, [disabled]);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
  }, []);

  const handleFileInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const droppedFile = e.target.files?.[0];
    if (droppedFile) handleFile(droppedFile);
    e.target.value = '';
  }, [handleFile]);

  const handleClear = useCallback(() => {
    setError(null);
    onClear();
  }, [onClear]);

  return (
    <div className="w-full">
      <div
        className={`relative border-2 rounded-xl p-6 text-center transition-colors ${
          dragActive
            ? 'border-primary-500 bg-primary-50 dark:bg-primary-900/20'
            : 'border-gray-200 dark:border-gray-700 hover:border-gray-300 dark:hover:border-gray-600'
        } ${disabled ? 'opacity-50 cursor-not-allowed' : ''}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => !disabled && fileInputRef.current?.click()}
        role="button"
        tabIndex={disabled ? undefined : 0}
        aria-label="Upload medical image"
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={accept}
          onChange={handleFileInputChange}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
          disabled={disabled}
          aria-label="Choose image file"
        />

        {preview ? (
          <div className="relative max-w-xs mx-auto">
            <img
              src={preview}
              alt="Uploaded medical image preview"
              className="max-h-64 w-auto rounded-lg shadow-sm object-contain"
            />
            <button
              type="button"
              onClick={(e) => { e.stopPropagation(); handleClear(); }}
              className="absolute top-2 right-2 p-1 rounded-full bg-red-500/90 text-white hover:bg-red-600 transition-colors"
              aria-label="Remove image"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <div className="space-y-3">
            <Upload className="w-12 h-12 mx-auto text-gray-400 dark:text-gray-500" aria-hidden="true" />
            <div>
              <p className="text-lg font-medium text-gray-900 dark:text-gray-100">
                Drag & drop a medical image here
              </p>
              <p className="text-sm text-gray-500 dark:text-gray-400">
                or click to browse
              </p>
              <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">
                PNG, JPG up to {maxSizeMB} MB
              </p>
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 flex items-center justify-center gap-2 text-red-600 dark:text-red-400" role="alert">
            <AlertCircle className="w-5 h-5 flex-shrink-0" />
            <span className="text-sm">{error}</span>
          </div>
        )}
      </div>

      {preview && (
        <p className="mt-2 text-xs text-green-600 dark:text-green-400 flex items-center justify-center gap-1">
          <CheckCircle className="w-3.5 h-3.5" />
          Image ready for processing
        </p>
      )}
    </div>
  );
}