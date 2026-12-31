/** API Client - fetch wrapper with error handling */

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public detail?: string,
    public code?: number
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

function getFriendlyMessage(error: ApiError): string {
  switch (error.status) {
    case 400:
      return 'Invalid request. Please check your image and settings.';
    case 413:
      return 'Image too large. Maximum size is 10 MB.';
    case 501:
      return 'This module is not yet implemented. Please select another module.';
    case 503:
      return 'No trained model available for this module. Please try again later.';
    case 500:
      return 'Server error. Please try again or contact support.';
    default:
      return error.message || 'An unexpected error occurred.';
  }
}

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = `${API_BASE}${endpoint}`;

  // Don't set Content-Type for FormData - let browser set it with boundary
  const isFormData = options.body instanceof FormData;
  const headers: Record<string, string> = {};
  if (!isFormData) {
    headers['Content-Type'] = 'application/json';
  }
  if (options.headers) {
    Object.assign(headers, options.headers);
  }

  const response = await fetch(url, {
    headers,
    ...options,
  });

  if (!response.ok) {
    let detail: string | undefined;
    let code: number | undefined;
    try {
      const errorData = await response.json();
      detail = errorData.detail || errorData.error;
      code = errorData.code;
    } catch {
      // ignore parse error
    }
    throw new ApiError(
      getFriendlyMessage({ status: response.status } as ApiError),
      response.status,
      detail,
      code
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json();
}

export const api = {
  health: () => request<import('../types/api').HealthResponse>('/health'),

  modules: () => request<import('../types/api').ModulesResponse>('/predict/modules'),

  enhance: (data: FormData) =>
    request<import('../types/api').EnhanceResponse>('/enhance', {
      method: 'POST',
      body: data,
    }),

  predict: (module: import('../types/api').ModuleName, data: FormData) =>
    request<import('../types/api').PredictResponse>(`/predict/${module}`, {
      method: 'POST',
      body: data,
    }),

  enhancementMethods: () =>
    request<import('../types/api').EnhancementMethodsResponse>('/enhance/methods'),
};

export { ApiError, getFriendlyMessage };