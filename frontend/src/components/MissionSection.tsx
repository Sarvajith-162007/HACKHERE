import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Check } from 'lucide-react';
import { MISSION_ROUTES, WHAT_YOU_RECEIVE } from '../data/missionRoutes';
import type { ObservationRouteId } from '../types/prediction';
import { EvidenceSelector } from './EvidenceSelector';
import { AnalysisRoute } from './AnalysisRoute';

interface MissionSectionProps {
  onStartExploring: () => void;
}

export const MissionSection: React.FC<MissionSectionProps> = ({ onStartExploring }) => {
  const [selectedRouteId, setSelectedRouteId] = useState<ObservationRouteId>('audio');
  const activeRoute =
    MISSION_ROUTES.find((r) => r.id === selectedRouteId) ?? MISSION_ROUTES[0];

  return (
    <section
      id="mission"
      className="relative overflow-hidden border-t border-[#DCEBD4]/10 bg-[#0B1E17] py-24 sm:py-28 lg:py-32"
    >
      {/* Subtle misty forest photography accent */}
      <div className="pointer-events-none absolute inset-0" aria-hidden="true">
        <img
          src="/images/forest/forest-mist.jpg"
          alt=""
          className="h-full w-full object-cover object-center opacity-[0.16]"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#081713] via-[#0B1E17]/82 to-[#081713]" />
      </div>

      <div className="relative z-10 mx-auto max-w-7xl px-5 sm:px-8 lg:px-10">
        {/* Section Heading */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
          className="max-w-2xl"
        >
          <p className="font-display text-xs font-medium tracking-[0.24em] text-[#9FD66F] uppercase">
            Explore the Mission
          </p>
          <h2 className="font-display mt-3 text-3xl font-light tracking-[-0.02em] text-[#F6F8F3] sm:text-4xl lg:text-[42px]">
            Start with the evidence you have.
          </h2>
          <p className="mt-4 text-[15px] font-light leading-relaxed text-[#DCEBD4]/76 sm:text-base">
            Select an observation type below to see how ZENVIA inspects your evidence, separates
            meaningful biological signals from background noise, and decides whether to classify or
            flag an observation for discovery.
          </p>
        </motion.div>

        {/* Two connected interactive areas */}
        <div className="mt-12 grid grid-cols-1 items-start gap-8 lg:mt-14 lg:grid-cols-12 lg:gap-10">
          <div className="lg:col-span-5">
            <EvidenceSelector
              routes={MISSION_ROUTES}
              selectedId={selectedRouteId}
              onSelect={setSelectedRouteId}
            />
          </div>

          <div className="lg:col-span-7">
            <AnalysisRoute route={activeRoute} onStartExploring={onStartExploring} />
          </div>
        </div>

        {/* Clean "What will you receive?" summary band */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
          className="mt-16 border-t border-[#DCEBD4]/12 pt-10"
        >
          <div className="flex flex-col gap-6 lg:flex-row lg:items-start lg:justify-between">
            <div className="lg:max-w-xs">
              <h3 className="font-display text-lg font-medium text-[#F6F8F3]">
                What will you receive?
              </h3>
              <p className="mt-1.5 text-sm font-light leading-relaxed text-[#DCEBD4]/68">
                Every analysis returns a plain-language report anchored directly to the files you
                submitted.
              </p>
            </div>

            <ul className="grid flex-1 grid-cols-1 gap-x-8 gap-y-3.5 sm:grid-cols-2 lg:max-w-3xl lg:grid-cols-3">
              {WHAT_YOU_RECEIVE.map((item) => (
                <li
                  key={item}
                  className="flex items-center gap-2.5 text-sm font-light text-[#DCEBD4]/86"
                >
                  <Check className="h-4 w-4 shrink-0 text-[#9FD66F]" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
        </motion.div>
      </div>
    </section>
  );
};
