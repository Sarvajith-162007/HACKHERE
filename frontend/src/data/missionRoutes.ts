import type { ObservationRouteId } from '../types/prediction';

export interface RouteStep {
  title: string;
  description: string;
}

export interface MissionRoute {
  id: ObservationRouteId;
  optionLabel: string;
  optionCode: string;
  shortDescription: string;
  acceptedFormats: string;
  routeTitle: string;
  routeIntro: string;
  steps: RouteStep[];
  outcomeNote: string;
}

export const MISSION_ROUTES: MissionRoute[] = [
  {
    id: 'audio',
    optionLabel: 'Wildlife Audio',
    optionCode: 'A',
    shortDescription: 'Wildlife calls, songs, recordings and environmental sounds.',
    acceptedFormats: 'WAV · MP3 · M4A · FLAC · OGG',
    routeTitle: 'Acoustic Investigation Route',
    routeIntro:
      'Sound travels where cameras cannot see. Here is how ZENVIA moves from a raw forest recording to a clear ecological finding.',
    steps: [
      {
        title: 'Audio quality assessment',
        description:
          'Checks signal clarity, clipping, duration and recording dropouts before any biological interpretation begins.',
      },
      {
        title: 'Environmental noise separation',
        description:
          'Distinguishes rain, wind, distant traffic and canopy rustle from meaningful biological vocalisations.',
      },
      {
        title: 'Acoustic feature extraction',
        description:
          'Captures time–frequency structure, harmonic contours and call cadence as interpretable acoustic evidence.',
      },
      {
        title: 'Wildlife vocalisation recognition',
        description:
          'Compares detected calls against reference species signatures without forcing weak matches into known labels.',
      },
      {
        title: 'Unfamiliar acoustic pattern detection',
        description:
          'Flags coherent biological signals that fall outside the reference set as open-set discovery leads.',
      },
    ],
    outcomeNote:
      'If a call sounds genuinely biological yet does not match known species, ZENVIA preserves it as an unclassified observation for review.',
  },
  {
    id: 'image',
    optionLabel: 'Camera-Trap Images',
    optionCode: 'B',
    shortDescription: 'Animal photographs, camera-trap images and image collections.',
    acceptedFormats: 'JPG · JPEG · PNG · WEBP',
    routeTitle: 'Visual Investigation Route',
    routeIntro:
      'Camera traps capture fleeting glimpses across varied light and foliage. Here is how ZENVIA evaluates each frame.',
    steps: [
      {
        title: 'Image quality assessment',
        description:
          'Evaluates exposure, motion blur, night-vision infrared clarity and occlusion caused by vegetation.',
      },
      {
        title: 'Animal presence detection',
        description:
          'Separates empty wind-triggered frames from frames containing wildlife or subtle movement cues.',
      },
      {
        title: 'Known species recognition',
        description:
          'Matches clearly visible anatomical traits against known species references and quantifies visual certainty.',
      },
      {
        title: 'Unfamiliar visual pattern identification',
        description:
          'Highlights unusual morphology, markings or low-similarity organisms as candidates for scientific follow-up.',
      },
    ],
    outcomeNote:
      'Low-clarity frames are marked as insufficient evidence rather than guessed, preventing misleading species records.',
  },
  {
    id: 'mixed',
    optionLabel: 'Mixed Observations',
    optionCode: 'C',
    shortDescription: 'Audio, images, field notes and ecological metadata.',
    acceptedFormats: 'Audio · Images · CSV · XLS · XLSX · JSON',
    routeTitle: 'Cross-Modal Investigation Route',
    routeIntro:
      'Combining sound, imagery and field context produces the strongest scientific picture. Here is how ZENVIA connects them.',
    steps: [
      {
        title: 'Individual modality analysis',
        description:
          'Processes each uploaded recording, photograph and dataset independently using its suited analytical checks.',
      },
      {
        title: 'Evidence correlation',
        description:
          'Aligns findings across files to check whether acoustic, visual and tabular records reinforce the same observation.',
      },
      {
        title: 'Conflicting prediction assessment',
        description:
          'Surfaces disagreements between modalities transparently instead of hiding them behind a single forced label.',
      },
      {
        title: 'Ecological plausibility evaluation',
        description:
          'Weighs available habitat, timing, weather and location notes to judge whether an observation warrants closer study.',
      },
    ],
    outcomeNote:
      'When two sources disagree—for instance, a familiar call paired with an unfamiliar silhouette—ZENVIA explains the conflict clearly.',
  },
];

export const WHAT_YOU_RECEIVE = [
  'Species identification',
  'Potentially unfamiliar observations',
  'Confidence and uncertainty',
  'Acoustic or visual evidence',
  'Ecological context',
  'Investigation recommendations',
] as const;
