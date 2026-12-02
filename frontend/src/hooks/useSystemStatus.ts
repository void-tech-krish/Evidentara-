import { useApp } from '../context/AppContext';

export const useSystemStatus = () => {
  const { systemStatus, isLoadingStatus, statusError, refreshStatus } = useApp();

  const isBackendHealthy = systemStatus?.backend_status === 'healthy';
  const configuredProviders = systemStatus?.llm_generation?.configured_providers ?? [];
  const configuredProvidersCount = configuredProviders.length;
  const primaryProvider =
    systemStatus?.llm_generation?.primary_provider || systemStatus?.primary_provider || 'gemini';
  const isGenerationReady = configuredProvidersCount > 0;

  return {
    systemStatus,
    isLoadingStatus,
    statusError,
    refreshStatus,
    isBackendHealthy,
    primaryProvider,
    configuredProvidersCount,
    isGenerationReady,
  };
};
