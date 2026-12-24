import React from 'react';
import { AudioWaveform, Camera, Layers, ChevronRight } from 'lucide-react';
import type { MissionRoute } from '../data/missionRoutes';
import type { ObservationRouteId } from '../types/prediction';

interface EvidenceSelectorProps {
  routes: MissionRoute[];
  selectedId: ObservationRouteId;
  onSelect: (id: ObservationRouteId) => void;
}

const ROUTE_ICONS: Record<ObservationRouteId, React.ComponentType<{ className?: string }>> = {
  audio: AudioWaveform,
  image: Camera,
  mixed: Layers,
};

export const EvidenceSelector: React.FC<EvidenceSelectorProps> = ({
  routes,
  selectedId,
  onSelect,
}) => {
  return (
    <div className="flex flex-col">
      <p className="mb-4 text-xs font-medium tracking-[0.18em] text-[#9FD66F]/85 uppercase">
        Choose your observation type
      </p>

      <div
        role="tablist"
        aria-label="Observation evidence types"
        className="flex flex-col gap-3"
      >
        {routes.map((route) => {
          const isSelected = route.id === selectedId;
          const Icon = ROUTE_ICONS[route.id];

          return (
            <button
              key={route.id}
              type="button"
              role="tab"
              aria-selected={isSelected}
              aria-controls={`route-panel-${route.id}`}
              id={`route-tab-${route.id}`}
              onClick={() => onSelect(route.id)}
              className={`group relative flex w-full items-start gap-4 rounded-2xl border p-5 text-left transition-all duration-250 ${
                isSelected
                  ? 'border-[#9FD66F]/55 bg-[#1B3B2A]/70 text-[#F6F8F3]'
                  : 'border-[#DCEBD4]/12 bg-[#10271D]/45 text-[#DCEBD4]/80 hover:border-[#DCEBD4]/28 hover:bg-[#10271D]/80'
              }`}
            >
              {/* Left active accent indicator */}
              <span
                aria-hidden="true"
                className={`absolute top-5 bottom-5 left-0 w-[3px] rounded-r-full transition-opacity ${
                  isSelected ? 'bg-[#9FD66F] opacity-100' : 'opacity-0'
                }`}
              />

              <div
                className={`mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border transition-colors ${
                  isSelected
                    ? 'border-[#9FD66F]/40 bg-[#9FD66F]/15 text-[#9FD66F]'
                    : 'border-[#DCEBD4]/14 bg-[#081713]/50 text-[#DCEBD4]/65 group-hover:text-[#9FD66F]'
                }`}
              >
                <Icon className="h-[18px] w-[18px]" />
              </div>

              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-display text-xs font-medium tracking-[0.14em] text-[#9FD66F]/80">
                      {route.optionCode}.
                    </span>
                    <span className="font-display text-[17px] font-medium tracking-[-0.01em] text-[#F6F8F3]">
                      {route.optionLabel}
                    </span>
                  </div>
                  <ChevronRight
                    className={`h-4 w-4 shrink-0 transition-transform ${
                      isSelected
                        ? 'translate-x-0.5 text-[#9FD66F]'
                        : 'text-[#DCEBD4]/35 group-hover:translate-x-0.5 group-hover:text-[#DCEBD4]/70'
                    }`}
                  />
                </div>

                <p className="mt-1.5 text-sm font-light leading-relaxed text-[#DCEBD4]/76">
                  {route.shortDescription}
                </p>

                <p className="mt-3 text-[11px] font-medium tracking-[0.06em] text-[#DCEBD4]/48">
                  {route.acceptedFormats}
                </p>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
