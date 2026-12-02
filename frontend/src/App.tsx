import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppProvider } from './context/AppContext';
import { ThemeProvider } from './context/ThemeContext';
import { MainLayout } from './components/layout/MainLayout';
import { Dashboard } from './pages/Dashboard';
import { AIChat } from './pages/AIChat';
import { MedicalAI } from './pages/MedicalAI';
import { BiomedicalAI } from './pages/BiomedicalAI';
import { EvidenceExplorer } from './pages/EvidenceExplorer';
import { ResearchAnalytics } from './pages/ResearchAnalytics';
import { SystemStatus } from './pages/SystemStatus';

export const App: React.FC = () => {
  return (
    <ThemeProvider>
      <AppProvider>
        <BrowserRouter>
          <MainLayout>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/chat" element={<AIChat />} />
              <Route path="/evidence" element={<EvidenceExplorer />} />
              <Route path="/medical" element={<MedicalAI />} />
              <Route path="/biomedical" element={<BiomedicalAI />} />
              <Route path="/analytics" element={<ResearchAnalytics />} />
              <Route path="/status" element={<SystemStatus />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </MainLayout>
        </BrowserRouter>
      </AppProvider>
    </ThemeProvider>
  );
};

export default App;
