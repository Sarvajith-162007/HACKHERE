import React from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, ChevronDown } from 'lucide-react';

interface HomeSectionProps {
  onExploreMission: () => void;
  onStartAnalysis: () => void;
}

const CAPABILITIES = [
  {
    index: '01',
    title: 'RECOGNISE',
    description: 'Identify known wildlife using acoustic and visual evidence.',
  },
  {
    index: '02',
    title: 'DISCOVER',
    description:
      'Surface potentially unfamiliar biological patterns instead of forcing incorrect classifications.',
  },
  {
    index: '03',
    title: 'UNDERSTAND',
    description:
      'Explore evidence, confidence, ecological context and investigation priorities.',
  },
] as const;

export const HomeSection: React.FC<HomeSectionProps> = ({
  onExploreMission,
  onStartAnalysis,
}) => {
  return (
    <section
      id="home"
      className="relative flex min-h-screen flex-col justify-between overflow-hidden bg-[#081713]"
    >
      {/* Full-bleed cinematic Nilgiri cloud forest backdrop */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
        <img
          src="/images/forest/canopy-hero.jpg"
          alt=""
          className="animate-canopy-drift h-full w-full object-cover object-center opacity-78"
        />
        {/* Layered atmospheric gradients preserving photography while keeping crisp contrast */}
        <div className="absolute inset-0 bg-gradient-to-r from-[#081713]/92 via-[#081713]/58 to-[#081713]/28" />
        <div className="absolute inset-0 bg-gradient-to-t from-[#081713] via-[#081713]/20 to-[#081713]/55" />
      </div>

      {/* Main Hero Copy */}
      <div className="relative z-10 mx-auto flex w-full max-w-7xl flex-1 flex-col justify-center px-5 pt-32 pb-16 sm:px-8 lg:px-10">
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
          className="max-w-2xl"
        >
          <p className="font-display mb-5 text-xs font-medium tracking-[0.26em] text-[#9FD66F] uppercase">
            Beyond the Canopy · Open-Set Biodiversity AI
          </p>

          <h1 className="font-display text-4xl font-light leading-[1.12] tracking-[-0.02em] text-[#F6F8F3] sm:text-5xl md:text-6xl">
            Discover what the forest hasn&apos;t told us yet.
          </h1>

          <p className="mt-6 max-w-xl text-base font-light leading-relaxed text-[#DCEBD4]/86 sm:text-[17px]">
            ZENVIA brings together wildlife sounds, camera-trap imagery and ecological intelligence
            to recognise known species and uncover potentially unfamiliar biological patterns.
          </p>

          <div className="mt-9 flex flex-wrap items-center gap-3.5">
            <button
              type="button"
              onClick={onStartAnalysis}
              className="group inline-flex items-center gap-2.5 rounded-full bg-[#9FD66F] px-6 py-3.5 text-sm font-semibold text-[#081713] transition-all hover:bg-[#b1e089] active:scale-[0.98]"
            >
              <span>Start an Analysis</span>
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            </button>

            <button
              type="button"
              onClick={onExploreMission}
              className="inline-flex items-center gap-2 rounded-full border border-[#DCEBD4]/30 bg-[#081713]/35 px-6 py-3.5 text-sm font-medium text-[#F6F8F3] backdrop-blur-sm transition-colors hover:border-[#9FD66F]/60 hover:bg-[#10271D]/65"
            >
              <span>Explore the Mission</span>
              <ChevronDown className="h-4 w-4 text-[#9FD66F]" />
            </button>
          </div>
        </motion.div>
      </div>

      {/* Three concise capabilities anchored cleanly at the lower edge of the hero */}
      <div className="relative z-10 border-t border-[#DCEBD4]/12 bg-[#081713]/72 backdrop-blur-sm">
        <div className="mx-auto grid max-w-7xl grid-cols-1 divide-y divide-[#DCEBD4]/10 px-5 sm:px-8 md:grid-cols-3 md:divide-x md:divide-y-0 lg:px-10">
          {CAPABILITIES.map((cap, i) => (
            <motion.div
              key={cap.title}
              initial={{ opacity: 0, y: 14 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.4 }}
              transition={{ duration: 0.55, delay: i * 0.08, ease: [0.22, 1, 0.36, 1] }}
              className="py-7 md:px-7 md:first:pl-0 md:last:pr-0"
            >
              <div className="flex items-baseline gap-3">
                <span className="font-display text-xs font-medium tracking-[0.18em] text-[#9FD66F]/75">
                  {cap.index}
                </span>
                <h2 className="font-display text-sm font-semibold tracking-[0.2em] text-[#F6F8F3]">
                  {cap.title}
                </h2>
              </div>
              <p className="mt-2.5 text-sm font-light leading-relaxed text-[#DCEBD4]/76">
                {cap.description}
              </p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
};
