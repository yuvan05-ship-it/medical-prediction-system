/** History management - localStorage persisted */

import { useState, useEffect, useCallback } from 'react';
import type { HistoryEntry } from '../types/api';

const STORAGE_KEY = 'medical-prediction-history';
const MAX_HISTORY = 10;

export function useHistory() {
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  useEffect(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (stored) {
        setHistory(JSON.parse(stored));
      }
    } catch {
      // ignore parse errors
    }
  }, []);

  const saveHistory = useCallback((newHistory: HistoryEntry[]) => {
    setHistory(newHistory);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(newHistory));
    } catch {
      // ignore quota errors
    }
  }, []);

  const addEntry = useCallback((entry: Omit<HistoryEntry, 'id' | 'timestamp'>) => {
    const newEntry: HistoryEntry = {
      ...entry,
      id: crypto.randomUUID(),
      timestamp: new Date().toISOString(),
    };
    saveHistory([newEntry, ...history.slice(0, MAX_HISTORY - 1)]);
  }, [history, saveHistory]);

  const removeEntry = useCallback((id: string) => {
    saveHistory(history.filter((e) => e.id !== id));
  }, [history, saveHistory]);

  const clearHistory = useCallback(() => {
    saveHistory([]);
  }, [saveHistory]);

  return { history, addEntry, removeEntry, clearHistory };
}