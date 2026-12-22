/** React Query hooks for API */

import { useQuery, useMutation } from '@tanstack/react-query';
import { api, ApiError, getFriendlyMessage } from '../api/client';
import type { EnhanceResponse, PredictResponse, ModuleName } from '../types/api';
import { toast } from 'sonner';

export function useHealth() {
  return useQuery({
    queryKey: ['health'],
    queryFn: api.health,
    refetchInterval: 30_000,
    retry: 3,
  });
}

export function useModules() {
  return useQuery({
    queryKey: ['modules'],
    queryFn: api.modules,
    staleTime: 5 * 60 * 1000,
  });
}

export function useEnhance() {
  return useMutation<EnhanceResponse, ApiError, FormData>({
    mutationFn: (data) => api.enhance(data),
    onSuccess: () => {
      toast.success('Image enhanced successfully');
    },
    onError: (error: ApiError) => {
      toast.error(getFriendlyMessage(error));
    },
  });
}

export function usePredict() {
  return useMutation<PredictResponse, ApiError, { module: ModuleName; data: FormData }>({
    mutationFn: ({ module, data }) => api.predict(module, data),
    onSuccess: () => {
      toast.success('Prediction complete');
    },
    onError: (error: ApiError) => {
      toast.error(getFriendlyMessage(error));
    },
  });
}

export function useEnhancementMethods() {
  return useQuery({
    queryKey: ['enhancementMethods'],
    queryFn: api.enhancementMethods,
    staleTime: 10 * 60 * 1000,
  });
}