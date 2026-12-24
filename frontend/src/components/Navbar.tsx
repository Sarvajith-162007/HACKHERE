import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Menu, X } from 'lucide-react';

export interface NavItem {
  id: string;
  label: string;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'home', label: 'Home' },
  { id: 'mission', label: 'Explore the Mission' },
  { id: 'predictions', label: 'Predictions' },
  { id: 'creators', label: 'Creators' },
];

interface NavbarProps {
  activeSection: string;
  onNavigate: (sectionId: string) => void;
}

export const Navbar: React.FC<NavbarProps> = ({ activeSection, onNavigate }) => {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const isOnLightSection = activeSection === 'creators';

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 36);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const handleLinkClick = (sectionId: string) => {
    setMobileOpen(false);
    onNavigate(sectionId);
  };

  return (
    <header
      className={`fixed top-0 right-0 left-0 z-40 transition-all duration-300 ${
        isOnLightSection
          ? 'border-b border-[#0E1F18]/10 bg-white/95 text-[#0E1F18] backdrop-blur-md'
          : scrolled
            ? 'border-b border-[#DCEBD4]/12 bg-[#081713]/88 text-[#F6F8F3] backdrop-blur-md'
            : 'border-b border-transparent bg-gradient-to-b from-[#081713]/80 via-[#081713]/35 to-transparent text-[#F6F8F3]'
      }`}
    >
      <div className="mx-auto flex h-[72px] max-w-7xl items-center justify-between px-5 sm:px-8 lg:px-10">
        {/* Brand mark */}
        <button
          type="button"
          onClick={() => handleLinkClick('home')}
          className="group flex items-center gap-2.5 text-left transition-opacity hover:opacity-90"
          aria-label="ZENVIA home"
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 36 36"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            className={`transition-colors ${
              isOnLightSection ? 'text-[#1B3B2A]' : 'text-[#9FD66F]'
            }`}
            aria-hidden="true"
          >
            <path
              d="M18 4C11.5 9.5 7 15.5 7 21.5C7 27.3 11.9 32 18 32C24.1 32 29 27.3 29 21.5C29 15.5 24.5 9.5 18 4Z"
              stroke="currentColor"
              strokeWidth="1.8"
            />
            <path
              d="M18 10V27M13 20C14.8 18.6 16.4 18 18 18C19.6 18 21.2 18.6 23 20"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <span className="font-display text-lg font-medium tracking-[0.18em]">ZENVIA</span>
        </button>

        {/* Desktop Navigation */}
        <nav aria-label="Primary navigation" className="hidden items-center gap-1 md:flex">
          {NAV_ITEMS.map((item) => {
            const isActive = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleLinkClick(item.id)}
                className={`relative rounded-full px-4 py-2 text-[13px] font-medium tracking-[0.01em] transition-colors ${
                  isOnLightSection
                    ? isActive
                      ? 'text-[#0E1F18]'
                      : 'text-[#4A5F55] hover:text-[#0E1F18]'
                    : isActive
                      ? 'text-[#F6F8F3]'
                      : 'text-[#DCEBD4]/72 hover:text-[#F6F8F3]'
                }`}
              >
                {item.label}
                {isActive && (
                  <motion.span
                    layoutId="zenvia-nav-underline"
                    transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    className={`absolute right-4 bottom-0.5 left-4 h-[1.5px] rounded-full ${
                      isOnLightSection ? 'bg-[#1B3B2A]' : 'bg-[#9FD66F]'
                    }`}
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Mobile menu button */}
        <button
          type="button"
          onClick={() => setMobileOpen((prev) => !prev)}
          className={`flex h-10 w-10 items-center justify-center rounded-full border transition-colors md:hidden ${
            isOnLightSection
              ? 'border-[#0E1F18]/15 text-[#0E1F18] hover:bg-[#F6F8F3]'
              : 'border-[#DCEBD4]/20 text-[#F6F8F3] hover:bg-[#1B3B2A]/60'
          }`}
          aria-expanded={mobileOpen}
          aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {/* Mobile Navigation Panel */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.nav
            key="mobile-nav"
            aria-label="Mobile navigation"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
            className={`overflow-hidden border-b md:hidden ${
              isOnLightSection
                ? 'border-[#0E1F18]/10 bg-white text-[#0E1F18]'
                : 'border-[#DCEBD4]/12 bg-[#081713]/98 text-[#F6F8F3]'
            }`}
          >
            <div className="flex flex-col px-5 py-3">
              {NAV_ITEMS.map((item) => {
                const isActive = activeSection === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleLinkClick(item.id)}
                    className={`flex items-center justify-between rounded-xl px-4 py-3 text-left text-sm font-medium transition-colors ${
                      isOnLightSection
                        ? isActive
                          ? 'bg-[#EAF3E4] text-[#0E1F18]'
                          : 'text-[#4A5F55] hover:bg-[#F6F8F3]'
                        : isActive
                          ? 'bg-[#1B3B2A]/75 text-[#9FD66F]'
                          : 'text-[#DCEBD4]/85 hover:bg-[#10271D]'
                    }`}
                  >
                    <span>{item.label}</span>
                    {isActive && (
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          isOnLightSection ? 'bg-[#1B3B2A]' : 'bg-[#9FD66F]'
                        }`}
                      />
                    )}
                  </button>
                );
              })}
            </div>
          </motion.nav>
        )}
      </AnimatePresence>
    </header>
  );
};
