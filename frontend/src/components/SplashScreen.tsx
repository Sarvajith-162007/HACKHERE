import React, { useEffect, useState } from 'react';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';

interface SplashScreenProps {
  onComplete: () => void;
}

const SESSION_KEY = 'zenvia_splash_seen';

export function hasSeenSplashThisSession(): boolean {
  try {
    return window.sessionStorage.getItem(SESSION_KEY) === 'true';
  } catch {
    return false;
  }
}

export function markSplashSeen(): void {
  try {
    window.sessionStorage.setItem(SESSION_KEY, 'true');
  } catch {
    // ignore storage errors in restricted contexts
  }
}

export const SplashScreen: React.FC<SplashScreenProps> = ({ onComplete }) => {
  const prefersReducedMotion = useReducedMotion();
  const [phase, setPhase] = useState<'visible' | 'fading'>('visible');

  useEffect(() => {
    const holdDuration = prefersReducedMotion ? 700 : 2100;
    const fadeDuration = prefersReducedMotion ? 250 : 650;

    const fadeTimer = window.setTimeout(() => {
      setPhase('fading');
    }, holdDuration);

    const doneTimer = window.setTimeout(() => {
      markSplashSeen();
      onComplete();
    }, holdDuration + fadeDuration);

    return () => {
      window.clearTimeout(fadeTimer);
      window.clearTimeout(doneTimer);
    };
  }, [onComplete, prefersReducedMotion]);

  const handleSkip = () => {
    setPhase('fading');
    window.setTimeout(() => {
      markSplashSeen();
      onComplete();
    }, 280);
  };

  return (
    <AnimatePresence>
      <motion.div
        key="zenvia-splash"
        initial={{ opacity: 1 }}
        animate={{ opacity: phase === 'fading' ? 0 : 1 }}
        transition={{ duration: prefersReducedMotion ? 0.25 : 0.65, ease: [0.22, 1, 0.36, 1] }}
        className={`fixed inset-0 z-50 flex flex-col items-center justify-center overflow-hidden bg-[#081713] ${
          phase === 'fading' ? 'pointer-events-none' : ''
        }`}
        aria-label="ZENVIA introduction"
        role="dialog"
      >
        {/* Full-screen cinematic forest background */}
        <motion.img
          src="/images/forest/canopy-hero.jpg"
          alt=""
          aria-hidden="true"
          initial={{ scale: prefersReducedMotion ? 1 : 1.08, opacity: 0.45 }}
          animate={{ scale: 1.0, opacity: 0.62 }}
          transition={{ duration: prefersReducedMotion ? 0.2 : 2.6, ease: [0.22, 1, 0.36, 1] }}
          className="absolute inset-0 h-full w-full object-cover object-center"
        />

        {/* Deep forest atmospheric vignette */}
        <div
          aria-hidden="true"
          className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(16,39,29,0.28)_0%,rgba(8,23,19,0.82)_72%,rgba(8,23,19,0.96)_100%)]"
        />

        {/* Gentle ambient soft leaf-green light glow */}
        <motion.div
          aria-hidden="true"
          initial={{ opacity: 0, scale: 0.75 }}
          animate={{ opacity: 0.28, scale: 1.1 }}
          transition={{ duration: prefersReducedMotion ? 0.2 : 2.2, ease: 'easeOut' }}
          className="absolute h-[360px] w-[360px] rounded-full bg-[#9FD66F] blur-[120px] sm:h-[460px] sm:w-[460px]"
        />

        {/* Centered title lockup */}
        <div className="relative z-10 flex flex-col items-center px-6 text-center">
          <motion.div
            initial={{ opacity: 0, scale: prefersReducedMotion ? 1 : 0.94, y: prefersReducedMotion ? 0 : 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: prefersReducedMotion ? 0.2 : 0.95, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-col items-center"
          >
            {/* Minimal botanical acoustic emblem */}
            <svg
              width="34"
              height="34"
              viewBox="0 0 36 36"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              className="mb-5 text-[#9FD66F]"
              aria-hidden="true"
            >
              <path
                d="M18 4C11.5 9.5 7 15.5 7 21.5C7 27.3 11.9 32 18 32C24.1 32 29 27.3 29 21.5C29 15.5 24.5 9.5 18 4Z"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeOpacity="0.85"
              />
              <path
                d="M18 9V28M12 20C14 18.2 16 17.5 18 17.5C20 17.5 22 18.2 24 20M13.5 24C15 22.8 16.5 22.2 18 22.2C19.5 22.2 21 22.8 22.5 24"
                stroke="currentColor"
                strokeWidth="1.2"
                strokeLinecap="round"
                strokeOpacity="0.7"
              />
            </svg>

            <h1 className="font-display text-5xl font-light tracking-[0.26em] text-[#F6F8F3] sm:text-6xl md:text-7xl">
              ZENVIA
            </h1>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: prefersReducedMotion ? 0 : 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{
              duration: prefersReducedMotion ? 0.2 : 0.75,
              delay: prefersReducedMotion ? 0.1 : 0.45,
              ease: [0.22, 1, 0.36, 1],
            }}
            className="mt-4 flex flex-col items-center gap-2"
          >
            <div className="flex items-center gap-3">
              <span className="h-px w-7 bg-[#9FD66F]/55" aria-hidden="true" />
              <p className="font-display text-xs font-medium tracking-[0.34em] text-[#9FD66F] sm:text-sm">
                BEYOND THE CANOPY
              </p>
              <span className="h-px w-7 bg-[#9FD66F]/55" aria-hidden="true" />
            </div>

            <p className="mt-1 text-xs font-light tracking-[0.06em] text-[#DCEBD4]/85 sm:text-sm">
              Multimodal Biodiversity Intelligence
            </p>
          </motion.div>

          {/* Quiet hairline progress rule */}
          <motion.div
            aria-hidden="true"
            initial={{ scaleX: 0, opacity: 0 }}
            animate={{ scaleX: 1, opacity: 1 }}
            transition={{
              duration: prefersReducedMotion ? 0.4 : 1.9,
              delay: prefersReducedMotion ? 0 : 0.2,
              ease: [0.22, 1, 0.36, 1],
            }}
            className="mt-9 h-px w-28 origin-left bg-gradient-to-r from-[#9FD66F]/25 via-[#9FD66F]/80 to-[#9FD66F]/25"
          />
        </div>

        {/* Unobtrusive skip control */}
        <button
          type="button"
          onClick={handleSkip}
          className="absolute bottom-7 right-7 z-20 text-[11px] font-medium tracking-[0.14em] text-[#DCEBD4]/60 uppercase transition-colors hover:text-[#F6F8F3]"
        >
          Skip intro
        </button>
      </motion.div>
    </AnimatePresence>
  );
};
