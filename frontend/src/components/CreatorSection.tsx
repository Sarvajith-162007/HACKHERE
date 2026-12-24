import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { CREATORS, type CreatorProfile } from '../data/creators';

const CreatorPhoto: React.FC<{ creator: CreatorProfile }> = ({ creator }) => {
  const [imgFailed, setImgFailed] = useState(false);

  return (
    <div className="relative aspect-[4/4.3] w-full overflow-hidden rounded-2xl border border-[#E4E9E3] bg-[#F6F8F3]">
      {!imgFailed ? (
        <img
          src={creator.photoPath}
          alt={creator.name}
          onError={() => setImgFailed(true)}
          className="h-full w-full object-cover object-top transition-transform duration-500 group-hover:scale-[1.03]"
        />
      ) : (
        /* Clean, neutral replaceable placeholder — no artificial faces generated */
        <div className="flex h-full w-full flex-col items-center justify-center bg-[#F4F6F3] px-4 text-center">
          <div className="flex h-16 w-16 items-center justify-center rounded-full border border-[#D4DFD1] bg-white font-display text-lg font-medium tracking-[0.06em] text-[#1B3B2A]">
            {creator.initials}
          </div>
          <span className="mt-3 text-[10px] font-medium tracking-[0.12em] text-[#7A8A82] uppercase">
            Photo placeholder
          </span>
        </div>
      )}
    </div>
  );
};

export const CreatorSection: React.FC = () => {
  return (
    <section id="creators" className="bg-white text-[#0E1F18]">
      <div className="mx-auto max-w-7xl px-5 py-24 sm:px-8 sm:py-28 lg:px-10 lg:py-32">
        {/* Heading */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
          className="mx-auto max-w-2xl text-center"
        >
          <p className="font-display text-xs font-medium tracking-[0.24em] text-[#1B3B2A]/75 uppercase">
            Creators
          </p>
          <h2 className="font-display mt-3 text-3xl font-light tracking-[-0.02em] text-[#0E1F18] sm:text-4xl lg:text-[42px]">
            The People Behind ZENVIA
          </h2>
          <p className="mt-3 text-[15px] font-light text-[#4A5F55] sm:text-base">
            Built with curiosity. Guided by science.
          </p>
        </motion.div>

        {/* Four distinct creator profiles (Naveenya and Naveena kept strictly separate) */}
        <div className="mt-14 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:mt-16 lg:grid-cols-4 lg:gap-7">
          {CREATORS.map((creator, idx) => (
            <motion.article
              key={creator.id}
              initial={{ opacity: 0, y: 18 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{
                duration: 0.55,
                delay: idx * 0.08,
                ease: [0.22, 1, 0.36, 1],
              }}
              className="group flex flex-col"
            >
              <CreatorPhoto creator={creator} />

              <div className="mt-4 px-0.5">
                <h3 className="font-display text-lg font-medium tracking-[-0.01em] text-[#0E1F18]">
                  {creator.name}
                </h3>
                <p className="mt-1 text-[13px] font-normal leading-snug text-[#1B3B2A]">
                  {creator.degree}
                </p>
                <p className="mt-1 text-xs font-light leading-relaxed text-[#5A6C63]">
                  {creator.institution}
                </p>
              </div>
            </motion.article>
          ))}
        </div>
      </div>

      {/* Minimal grounded footer inside the white closing section */}
      <footer className="border-t border-[#E6ECE5] bg-white">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-5 py-8 text-xs text-[#5A6C63] sm:flex-row sm:px-8 lg:px-10">
          <div className="flex items-center gap-2">
            <span className="font-display font-semibold tracking-[0.18em] text-[#0E1F18]">
              ZENVIA
            </span>
            <span aria-hidden="true" className="text-[#C4CFC2]">
              ·
            </span>
            <span>Beyond the Canopy</span>
          </div>
          <p className="text-center font-light sm:text-right">
            Ooty Hacks 2026 — Mission 02 · Multimodal Biodiversity Intelligence
          </p>
        </div>
      </footer>
    </section>
  );
};
