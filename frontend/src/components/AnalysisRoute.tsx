import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ArrowRight } from 'lucide-react';
import type { MissionRoute } from '../data/missionRoutes';

interface AnalysisRouteProps {
  route: MissionRoute;
  onStartExploring: () => void;
}

export const AnalysisRoute: React.FC<AnalysisRouteProps> = ({ route, onStartExploring }) => {
  return (
    <div
      role="tabpanel"
      id={`route-panel-${route.id}`}
      aria-labelledby={`route-tab-${route.id}`}
      className="flex h-full flex-col justify-between rounded-3xl border border-[#DCEBD4]/14 bg-[#10271D]/70 p-6 sm:p-8 lg:p-9"
    >
      <AnimatePresence mode="wait">
        <motion.div
          key={route.id}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
        >
          <p className="text-xs font-medium tracking-[0.18em] text-[#9FD66F] uppercase">
            Your Analysis Route
          </p>

          <h3 className="font-display mt-2.5 text-2xl font-normal tracking-[-0.015em] text-[#F6F8F3] sm:text-[26px]">
            {route.routeTitle}
          </h3>

          <p className="mt-2.5 max-w-2xl text-sm font-light leading-relaxed text-[#DCEBD4]/78 sm:text-[15px]">
            {route.routeIntro}
          </p>

          {/* Visually connected vertical investigation pathway */}
          <ol className="relative mt-8 space-y-6 before:absolute before:top-3 before:bottom-3 before:left-[9px] before:w-px before:bg-gradient-to-b before:from-[#9FD66F]/65 before:via-[#9FD66F]/30 before:to-[#DCEBD4]/15">
            {route.steps.map((step, index) => (
              <motion.li
                key={step.title}
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{
                  duration: 0.3,
                  delay: index * 0.055,
                  ease: [0.22, 1, 0.36, 1],
                }}
                className="relative flex items-start gap-5 pl-8"
              >
                {/* Node on the connected rail */}
                <span
                  aria-hidden="true"
                  className="absolute top-1.5 left-0 flex h-[19px] w-[19px] items-center justify-center rounded-full border border-[#9FD66F]/60 bg-[#081713]"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-[#9FD66F]" />
                </span>

                <div>
                  <h4 className="font-display text-[15px] font-medium text-[#F6F8F3]">
                    {step.title}
                  </h4>
                  <p className="mt-1 text-sm font-light leading-relaxed text-[#DCEBD4]/74">
                    {step.description}
                  </p>
                </div>
              </motion.li>
            ))}
          </ol>

          {/* Open-set note */}
          <div className="mt-8 border-t border-[#DCEBD4]/12 pt-5">
            <p className="text-xs font-light leading-relaxed text-[#DCEBD4]/72 sm:text-[13px]">
              <span className="font-medium text-[#9FD66F]">Open-set guarantee: </span>
              {route.outcomeNote}
            </p>
          </div>
        </motion.div>
      </AnimatePresence>

      <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-[#DCEBD4]/12 pt-6">
        <span className="text-xs font-light text-[#DCEBD4]/58">
          Ready with {route.optionLabel.toLowerCase()}?
        </span>
        <button
          type="button"
          onClick={onStartExploring}
          className="group inline-flex items-center gap-2 rounded-full bg-[#9FD66F] px-6 py-3 text-sm font-semibold text-[#081713] transition-all hover:bg-[#b1e089] active:scale-[0.98]"
        >
          <span>Start Exploring</span>
          <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
        </button>
      </div>
    </div>
  );
};
