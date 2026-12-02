import React, { createContext, useContext, useState, useEffect, useCallback, ReactNode } from 'react';
import { SystemStatusResponse } from '../types/system';
import { DomainType } from '../types/chat';
import { api } from '../services/api';

interface AppContextType {
  systemStatus: SystemStatusResponse | null;
  isLoadingStatus: boolean;
  statusError: string | null;
  activeDomain: DomainType;
  setActiveDomain: (domain: DomainType) => void;
  refreshStatus: () => Promise<void>;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [isLoadingStatus, setIsLoadingStatus] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [activeDomain, setActiveDomain] = useState<DomainType>('medical');

  const refreshStatus = useCallback(async () => {
    setIsLoadingStatus(true);
    setStatusError(null);
    try {
      const data = await api.getSystemStatus();
      setSystemStatus(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to connect to backend';
      setStatusError(msg);
      setSystemStatus({
        backend_status: 'offline',
        primary_provider: 'gemini',
        configured_model: '',
        python_version: 'Unknown',
        app_name: 'Evidentara',
        environment: 'development',
      });
    } finally {
      setIsLoadingStatus(false);
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  return (
    <AppContext.Provider
      value={{
        systemStatus,
        isLoadingStatus,
        statusError,
        activeDomain,
        setActiveDomain,
        refreshStatus,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = (): AppContextType => {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
};
