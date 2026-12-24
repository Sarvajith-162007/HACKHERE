import { useCallback, useRef, useState } from 'react';
import { MotionConfig } from 'framer-motion';
import type { AnalysisSessionEntry } from './types/prediction';
import { useActiveSection } from './hooks/useActiveSection';
import { SplashScreen, hasSeenSplashThisSession } from './components/SplashScreen';
import { Navbar } from './components/Navbar';
import { HomeSection } from './components/HomeSection';
import { MissionSection } from './components/MissionSection';
import { PredictionsSection } from './components/PredictionsSection';
import { ResultReport } from './components/ResultReport';
import { CreatorSection } from './components/CreatorSection';

const SECTION_IDS = ['home', 'mission', 'predictions', 'creators'] as const;

export default function App() {
  const [showSplash, setShowSplash] = useState<boolean>(() => !hasSeenSplashThisSession());
  const [history, setHistory] = useState<AnalysisSessionEntry[]>([]);
  const [activeReportEntryId, setActiveReportEntryId] = useState<string | null>(null);
  const resetComposerRef = useRef<(() => void) | null>(null);

  const activeSection = useActiveSection(SECTION_IDS);

  const scrollToSection = useCallback((sectionId: string) => {
    const target = document.getElementById(sectionId);
    if (!target) return;
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, []);

  const handleAddSessionEntry = useCallback((entry: AnalysisSessionEntry) => {
    setHistory((prev) => [...prev, entry]);
  }, []);

  const handleUpdateSessionEntry = useCallback(
    (id: string, updater: (prev: AnalysisSessionEntry) => AnalysisSessionEntry) => {
      setHistory((prev) => prev.map((item) => (item.id === id ? updater(item) : item)));
    },
    []
  );

  const handleOpenReport = useCallback((entry: AnalysisSessionEntry) => {
    if (entry.result) {
      setActiveReportEntryId(entry.id);
    }
  }, []);

  const handleCloseReport = useCallback(() => {
    setActiveReportEntryId(null);
  }, []);

  const handleStartAnotherAnalysis = useCallback(() => {
    setActiveReportEntryId(null);
    scrollToSection('predictions');
    resetComposerRef.current?.();
  }, [scrollToSection]);

  const activeReportEntry = activeReportEntryId
    ? history.find((item) => item.id === activeReportEntryId) ?? null
    : null;

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-[#081713] text-[#F6F8F3]">
        {showSplash && <SplashScreen onComplete={() => setShowSplash(false)} />}

        <Navbar activeSection={activeSection} onNavigate={scrollToSection} />

        <main>
          <HomeSection
            onExploreMission={() => scrollToSection('mission')}
            onStartAnalysis={() => scrollToSection('predictions')}
          />

          <MissionSection onStartExploring={() => scrollToSection('predictions')} />

          <PredictionsSection
            history={history}
            onAddSessionEntry={handleAddSessionEntry}
            onUpdateSessionEntry={handleUpdateSessionEntry}
            onOpenReport={handleOpenReport}
            onResetComposerRef={resetComposerRef}
          />

          <CreatorSection />
        </main>

        <ResultReport
          result={activeReportEntry?.result ?? null}
          files={activeReportEntry?.files ?? []}
          onClose={handleCloseReport}
          onStartAnother={handleStartAnotherAnalysis}
        />
      </div>
    </MotionConfig>
  );
}
